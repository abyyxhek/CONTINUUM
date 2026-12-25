"""Batch settlement of review-parked actions and its telemetry guards (#2248).

``ActionLedger.reconcile_batch`` settles uncertain actions from real-world
evidence and, when a human reviewer clears review-parked items, records a
batch-approval telemetry event with the dwell the items spent parked. The
telemetry is advisory: a failure measuring the dwell or recording the event
must warn and let the settlement stand, never fail the batch.

Note: this file is created independently by several issues in the same batch;
if another PR creating it lands first, this one will need a rebase.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from continuum.actions.ledger import ActionLedger
from continuum.models import ActionStatus, Run
from continuum.storage import SQLiteStorage


def _parked_ledger(tmp_path: Path) -> tuple[SQLiteStorage, ActionLedger, str]:
    """One claimed action, parked for human review."""
    db = str(tmp_path / "batch.db")
    store = SQLiteStorage(db)
    store.create_run(Run(run_id="run_1", goal="Batch review"))
    ledger = ActionLedger(store, "run_1")
    outcome = ledger.claim("send_email", {"to": "a@b.c"})
    ledger.flag_for_review(outcome.key, "needs a human eye")
    return store, ledger, outcome.key


def test_reconcile_batch_with_no_items_returns_empty(tmp_path: Path) -> None:
    _store, ledger, _key = _parked_ledger(tmp_path)
    assert ledger.reconcile_batch([], reviewer="alice") == []


def test_reconcile_batch_survives_a_dwell_measurement_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A broken parked-events read warns; the settlement still lands."""
    _store, ledger, key = _parked_ledger(tmp_path)

    def _boom(events: list[Any]) -> list[Any]:
        raise RuntimeError("parked store down")

    monkeypatch.setattr("continuum.recovery.fatigue._open_parked_events", _boom)
    with caplog.at_level(logging.WARNING):
        results = ledger.reconcile_batch([(key, True)], reviewer="alice")

    assert len(results) == 1
    assert results[0].status is ActionStatus.COMPLETED
    assert "could not measure dwell seconds" in caplog.text


def test_reconcile_batch_handles_naive_parked_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parked event without tzinfo is read as UTC, not crashed on."""
    from continuum.recovery import fatigue as fatigue_mod

    store, ledger, key = _parked_ledger(tmp_path)
    parked = fatigue_mod._open_parked_events(list(store.read_all_events("run_1")))
    assert len(parked) == 1
    naive = parked[0].model_copy(update={"timestamp": parked[0].timestamp.replace(tzinfo=None)})
    monkeypatch.setattr("continuum.recovery.fatigue._open_parked_events", lambda events: [naive])
    monkeypatch.setattr("continuum.recovery.fatigue._payload", lambda ev: {"key": key})
    monkeypatch.setattr(
        "continuum.actions.ledger.utcnow",
        lambda: datetime(2026, 12, 8, 3, 0, 0),
    )
    captured: dict[str, Any] = {}
    real_record = fatigue_mod.record_batch_approval

    def _capture(*args: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return real_record(*args, **kwargs)

    monkeypatch.setattr("continuum.recovery.fatigue.record_batch_approval", _capture)
    results = ledger.reconcile_batch([(key, True)], reviewer="alice")

    assert len(results) == 1
    assert results[0].status is ActionStatus.COMPLETED
    dwell = captured.get("dwell_seconds")
    assert isinstance(dwell, float) and dwell >= 0


def test_reconcile_batch_survives_a_telemetry_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A broken batch-approval write warns; the results are still returned."""
    _store, ledger, key = _parked_ledger(tmp_path)

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("telemetry down")

    monkeypatch.setattr("continuum.recovery.fatigue.record_batch_approval", _boom)
    with caplog.at_level(logging.WARNING):
        results = ledger.reconcile_batch([(key, True)], reviewer="alice")

    assert len(results) == 1
    assert results[0].status is ActionStatus.COMPLETED
    assert "could not record batch approval telemetry" in caplog.text


def test_reconcile_survives_a_dwell_measurement_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A failing open_dwell_seconds call warns; single-item reconcile still lands."""
    _store, ledger, key = _parked_ledger(tmp_path)

    def _boom(*args: Any, **kwargs: Any) -> float:
        raise RuntimeError("dwell probe down")

    monkeypatch.setattr("continuum.recovery.fatigue.open_dwell_seconds", _boom)
    with caplog.at_level(logging.WARNING):
        result = ledger.reconcile(key, occurred=True, reviewer="alice", record_telemetry=True)

    assert result.status is ActionStatus.COMPLETED
    assert "could not measure dwell seconds for review settlement" in caplog.text
