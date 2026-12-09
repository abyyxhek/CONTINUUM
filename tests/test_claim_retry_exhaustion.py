"""Claim retry and exhaustion when a concurrent write moves the log head (#2220).

``ActionLedger.claim`` retries a compare-and-set loss up to five times. An
unrelated concurrent event must be absorbed by a retry; a head that keeps
moving must exhaust the budget and raise ``ConcurrentWriteError`` instead of
looping forever.

The interleaving is forced deterministically: B's ``resolve_claim`` is hooked
so an unrelated ``PERCEPTION_OBSERVED`` event lands (via the other worker's
connection) after each fold, which makes B's next record stale. ``atomic_claim``
is neutralised to the ``Storage`` base-class no-op, exactly as in
``tests/test_claim_cas_concurrency.py``, so the only thing standing between the
two workers is the compare-and-set itself.

Two lines named in the issue are deliberately *not* forced here: the
``authority_history is None`` re-read and the raise after the retry loop are
unreachable by construction -- the history is always set when a grant is
present, and every branch raises on its final attempt -- so no test pretends
to cover them.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from continuum.actions.ledger import ActionLedger
from continuum.events import EventType
from continuum.models import ActionStatus, Run
from continuum.storage import SQLiteStorage
from continuum.storage.base import ConcurrentWriteError


@contextmanager
def _noop_atomic_claim(run_id: str | None = None, key: str | None = None) -> Iterator[None]:
    """The ``Storage`` base-class default: resolve and append with no transaction."""
    yield


@pytest.fixture
def two_workers(tmp_path: Any) -> tuple[SQLiteStorage, ActionLedger, ActionLedger]:
    """Two ledgers over one store, each with its own connection, no lease held."""
    db = tmp_path / "claim_retry.db"
    store_a = SQLiteStorage(db)
    store_a.create_run(Run(run_id="run_cas", goal="issue 2220"))
    store_a.append_event("run_cas", EventType.RUN_STARTED, {"goal": "issue 2220"})
    store_b = SQLiteStorage(db)
    store_b.atomic_claim = _noop_atomic_claim  # type: ignore[method-assign]
    ledger_a = ActionLedger(store_a, "run_cas", holder_id="A")
    ledger_b = ActionLedger(store_b, "run_cas", holder_id="B")
    yield store_a, ledger_a, ledger_b
    store_a.close()
    store_b.close()


def _interfere(store_a: SQLiteStorage, ledger_b: ActionLedger, *, every_time: bool) -> None:
    """Land an unrelated event after B's fold, so B's next record is stale.

    With ``every_time`` the head moves after every fold and the claim can
    never land; otherwise it moves once and the retry succeeds.
    """
    real_resolve_claim = ledger_b.resolve_claim
    calls = {"n": 0}

    def b_resolve_claim(action_type: str, arguments: Any = None, **kwargs: Any) -> Any:
        resolution = real_resolve_claim(action_type, arguments, **kwargs)
        calls["n"] += 1
        if every_time or calls["n"] == 1:
            store_a.append_event(
                "run_cas",
                EventType.PERCEPTION_OBSERVED,
                {"content_hash": f"interference-{calls['n']}"},
            )
        return resolution

    ledger_b.resolve_claim = b_resolve_claim  # type: ignore[method-assign]


def _interference_events(store: SQLiteStorage) -> list[Any]:
    return [
        event
        for event in store.read_events("run_cas")
        if event.type is EventType.PERCEPTION_OBSERVED
    ]


def test_fresh_claim_exhausts_retries_when_the_head_keeps_moving(
    two_workers: tuple[Any, ...],
) -> None:
    """Five attempts, five stale heads: the claim gives up instead of looping."""
    store, _ledger_a, ledger_b = two_workers
    _interfere(store, ledger_b, every_time=True)

    with pytest.raises(ConcurrentWriteError, match=r"is at sequence \d+, caller expected \d+"):
        ledger_b.claim("charge_card", {"amount": 10})

    # One interference per fold: five attempts, two folds each.
    assert len(_interference_events(store)) == 10
    assert ledger_b.all() == []
    assert store.verify_events("run_cas").ok


def test_compensated_claim_retries_once_and_succeeds(
    two_workers: tuple[Any, ...],
) -> None:
    """A compensated effect may be performed again once the head settles."""
    store, ledger_a, ledger_b = two_workers
    first = ledger_a.claim("charge_card", {"amount": 10})
    ledger_a.complete(first.key, external_id="tx-a")
    ledger_a.compensate(first.key, note="wrong amount")
    _interfere(store, ledger_b, every_time=False)

    outcome = ledger_b.claim("charge_card", {"amount": 10})

    assert outcome.fresh
    assert outcome.action.status is ActionStatus.STARTED
    assert len(_interference_events(store)) == 1
    actions = ledger_a.all()
    assert len(actions) == 1 and actions[0].status is ActionStatus.STARTED
    assert store.verify_events("run_cas").ok


def test_compensated_claim_exhausts_retries_when_the_head_keeps_moving(
    two_workers: tuple[Any, ...],
) -> None:
    store, ledger_a, ledger_b = two_workers
    first = ledger_a.claim("charge_card", {"amount": 10})
    ledger_a.complete(first.key, external_id="tx-a")
    ledger_a.compensate(first.key, note="wrong amount")
    _interfere(store, ledger_b, every_time=True)

    with pytest.raises(ConcurrentWriteError, match=r"is at sequence \d+, caller expected \d+"):
        ledger_b.claim("charge_card", {"amount": 10})

    assert len(_interference_events(store)) == 10
    actions = ledger_a.all()
    assert len(actions) == 1 and actions[0].status is ActionStatus.COMPENSATED
    assert store.verify_events("run_cas").ok


def test_failed_claim_retries_once_and_succeeds(
    two_workers: tuple[Any, ...],
) -> None:
    """A failed effect may be attempted again once the head settles."""
    store, ledger_a, ledger_b = two_workers
    first = ledger_a.claim("charge_card", {"amount": 10})
    ledger_a.fail(first.key, "card declined")
    _interfere(store, ledger_b, every_time=False)

    outcome = ledger_b.claim("charge_card", {"amount": 10})

    assert outcome.fresh
    assert outcome.action.status is ActionStatus.STARTED
    assert len(_interference_events(store)) == 1
    actions = ledger_a.all()
    assert len(actions) == 1 and actions[0].status is ActionStatus.STARTED
    assert store.verify_events("run_cas").ok


def test_failed_claim_exhausts_retries_when_the_head_keeps_moving(
    two_workers: tuple[Any, ...],
) -> None:
    store, ledger_a, ledger_b = two_workers
    first = ledger_a.claim("charge_card", {"amount": 10})
    ledger_a.fail(first.key, "card declined")
    _interfere(store, ledger_b, every_time=True)

    with pytest.raises(ConcurrentWriteError, match=r"is at sequence \d+, caller expected \d+"):
        ledger_b.claim("charge_card", {"amount": 10})

    assert len(_interference_events(store)) == 10
    actions = ledger_a.all()
    assert len(actions) == 1 and actions[0].status is ActionStatus.FAILED
    assert store.verify_events("run_cas").ok
