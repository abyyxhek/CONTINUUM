"""Claim-conflict handling when the re-fold finds a winner (#2226).

When a claim's compare-and-set loses, ``_handle_claim_conflict`` re-folds
against the new head instead of failing outright: a foreign or local winner
that already completed answers the claim with ``fresh=False``, a winner still
in flight raises ``UnknownSideEffect``, and an ``on_unknown`` resolver can
settle the winner and return its outcome.

The interleaving is forced deterministically with events, exactly as in
``tests/test_claim_cas_concurrency.py``: B folds first, worker A lands the
winning claim, and only then does B's record meet the moved head.
``atomic_claim`` is neutralised to the ``Storage`` base-class no-op, so the
only thing standing between the two workers is the compare-and-set itself.

Note: this file is created independently by several issues in the same batch;
if another PR creating it lands first, this one will need a rebase.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from continuum.actions.idempotency import idempotency_key
from continuum.actions.ledger import ActionLedger, ActionOutcome
from continuum.events import EventType
from continuum.models import ActionStatus, Run, UnknownSideEffect
from continuum.storage import SQLiteStorage


@contextmanager
def _noop_atomic_claim(run_id: str | None = None, key: str | None = None) -> Iterator[None]:
    """The ``Storage`` base-class default: resolve and append with no transaction."""
    yield


@pytest.fixture
def race(tmp_path: Any) -> tuple[Any, ...]:
    """Two ledgers over one store, plus a second run for foreign-identity races."""
    db = tmp_path / "claim_conflict.db"
    store_a = SQLiteStorage(db)
    store_a.create_run(Run(run_id="run_cas", goal="issue 2226"))
    store_a.append_event("run_cas", EventType.RUN_STARTED, {"goal": "issue 2226"})
    store_a.create_run(Run(run_id="run_2", goal="issue 2226 foreign"))
    store_a.append_event("run_2", EventType.RUN_STARTED, {"goal": "issue 2226 foreign"})
    store_b = SQLiteStorage(db)
    store_b.atomic_claim = _noop_atomic_claim  # type: ignore[method-assign]
    ledger_a = ActionLedger(store_a, "run_cas", holder_id="A")
    ledger_a2 = ActionLedger(store_a, "run_2", holder_id="A2")
    ledger_b = ActionLedger(store_b, "run_cas", holder_id="B")
    yield store_a, store_b, ledger_a, ledger_a2, ledger_b
    store_a.close()
    store_b.close()


def _run_race(
    ledger_b: ActionLedger,
    worker_a: Any,
    claim_kwargs: dict[str, Any],
) -> Any:
    """Run B's claim while A acts after B's first fold; return B's result."""
    real_resolve_claim = ledger_b.resolve_claim
    b_folded = threading.Event()
    a_done = threading.Event()
    calls = {"n": 0}

    def hooked(action_type: str, arguments: Any = None, **kwargs: Any) -> Any:
        resolution = real_resolve_claim(action_type, arguments, **kwargs)
        calls["n"] += 1
        if calls["n"] == 1:
            b_folded.set()
            assert a_done.wait(timeout=30), "worker A never acted"
        return resolution

    ledger_b.resolve_claim = hooked  # type: ignore[method-assign]
    results: dict[str, Any] = {}

    def run_a() -> None:
        assert b_folded.wait(timeout=30), "worker B never folded the log"
        worker_a()
        a_done.set()

    def run_b() -> None:
        try:
            results["b"] = ledger_b.claim("charge_card", {"amount": 10}, **claim_kwargs)
        except Exception as exc:  # noqa: BLE001 - the test asserts on the outcome
            results["b"] = exc

    thread_a = threading.Thread(target=run_a)
    thread_b = threading.Thread(target=run_b)
    thread_b.start()
    thread_a.start()
    thread_a.join(timeout=60)
    thread_b.join(timeout=60)
    assert not thread_a.is_alive() and not thread_b.is_alive(), "claim workers deadlocked"
    return results["b"]


def test_a_foreign_completed_claim_answers_with_its_result(
    race: tuple[Any, ...],
) -> None:
    """Another run completed the same unscoped identity: no fresh slot."""
    store, _store_b, _ledger_a, ledger_a2, ledger_b = race

    def worker_a() -> None:
        outcome = ledger_a2.claim("charge_card", {"amount": 10}, scoped_to_run=False)
        assert outcome.fresh
        ledger_a2.complete(outcome.key, external_id="tx-a2")
        # The foreign run's events do not move this run's head, so an unrelated
        # event is what makes B's record stale.
        store.append_event(
            "run_cas",
            EventType.PERCEPTION_OBSERVED,
            {"content_hash": "foreign-race"},
        )

    result = _run_race(ledger_b, worker_a, {"scoped_to_run": False})

    assert isinstance(result, ActionOutcome)
    assert result.fresh is False
    assert result.action.status is ActionStatus.COMPLETED
    assert result.action.external_id == "tx-a2"
    assert store.verify_events("run_cas").ok


def test_a_foreign_in_flight_claim_raises_unknown_side_effect(
    race: tuple[Any, ...],
) -> None:
    """Another run is mid-flight on the same unscoped identity: refuse."""
    store, _store_b, _ledger_a, ledger_a2, ledger_b = race

    def worker_a() -> None:
        outcome = ledger_a2.claim("charge_card", {"amount": 10}, scoped_to_run=False)
        assert outcome.fresh
        store.append_event(
            "run_cas",
            EventType.PERCEPTION_OBSERVED,
            {"content_hash": "foreign-race"},
        )

    result = _run_race(ledger_b, worker_a, {"scoped_to_run": False})

    assert isinstance(result, UnknownSideEffect)
    assert store.verify_events("run_cas").ok


def test_a_local_completed_claim_answers_with_its_result(
    race: tuple[Any, ...],
) -> None:
    """The winner settled in this run before B's record: no fresh slot."""
    store, _store_b, ledger_a, _ledger_a2, ledger_b = race

    def worker_a() -> None:
        outcome = ledger_a.claim("charge_card", {"amount": 10})
        assert outcome.fresh
        ledger_a.complete(outcome.key, external_id="tx-a")

    result = _run_race(ledger_b, worker_a, {})

    assert isinstance(result, ActionOutcome)
    assert result.fresh is False
    assert result.action.status is ActionStatus.COMPLETED
    assert result.action.external_id == "tx-a"
    assert store.verify_events("run_cas").ok


def test_an_inline_resolver_settles_the_winning_claim(race: tuple[Any, ...]) -> None:
    """B loses to an in-flight claim; on_unknown reconciles it and answers."""
    store, _store_b, ledger_a, _ledger_a2, ledger_b = race

    def worker_a() -> None:
        outcome = ledger_a.claim("charge_card", {"amount": 10})
        assert outcome.fresh

    def resolve(action: Any) -> ActionOutcome:
        key = idempotency_key("charge_card", {"amount": 10}, scope="run_cas")
        recovered = ledger_b.reconcile(key, occurred=True, external_id="tx-b")
        return ActionOutcome(key=key, action=recovered, fresh=False)

    result = _run_race(ledger_b, worker_a, {"on_unknown": resolve})

    assert isinstance(result, ActionOutcome)
    assert result.fresh is False
    assert result.action.status is ActionStatus.COMPLETED
    assert result.action.external_id == "tx-b"
    actions = ledger_a.all()
    assert len(actions) == 1 and actions[0].status is ActionStatus.COMPLETED
    assert store.verify_events("run_cas").ok
