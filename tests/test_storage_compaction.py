"""Tests for resolve_compaction_bound in storage/compaction.py (#2530)."""

from __future__ import annotations

from pathlib import Path

import pytest

from continuum.checkpoint import CheckpointManager
from continuum.events import EventType
from continuum.models import Run
from continuum.storage import SQLiteStorage
from continuum.storage.compaction import resolve_compaction_bound


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _seed_run(store: SQLiteStorage, run_id: str = "run_cmp") -> int:
    store.create_run_started(Run(run_id=run_id, goal="Compact log safely"))
    store.append_event(
        run_id,
        EventType.EVIDENCE_ADDED,
        {"evidence_id": "ev_1", "summary": "verified"},
    )
    return store.last_sequence(run_id)


@pytest.mark.parametrize("offset", [0, 5])
def test_resolve_compaction_bound_refuses_through_sequence_at_or_above_anchor(
    tmp_path: Path,
    offset: int,
) -> None:
    with SQLiteStorage(str(tmp_path / "cmp.db")) as store:
        _seed_run(store)
        CheckpointManager(store).checkpoint("run_cmp", reason="baseline")
        # checkpoint() appends STATE_CHECKPOINTED; resolve_compaction_bound will
        # anchor once more at the new head, so anchor_sequence = head_before + 2.
        expected_anchor = store.last_sequence("run_cmp") + 2
        bad_through = expected_anchor + offset

        with pytest.raises(
            ValueError,
            match=(
                rf"through_sequence {bad_through} would archive the anchor marker "
                rf"at sequence {expected_anchor}: the live log must retain its anchor"
            ),
        ):
            resolve_compaction_bound(store, "run_cmp", through_sequence=bad_through)


def test_resolve_compaction_bound_refuses_non_positive_through_sequence(tmp_path: Path) -> None:
    with SQLiteStorage(str(tmp_path / "cmp.db")) as store:
        _seed_run(store)
        with pytest.raises(ValueError, match="nothing to compact: anchor would be empty"):
            resolve_compaction_bound(store, "run_cmp", through_sequence=0)


def test_resolve_compaction_bound_wraps_anchoring_failure(tmp_path: Path) -> None:
    with (
        SQLiteStorage(str(tmp_path / "cmp.db")) as store,
        pytest.raises(ValueError, match=r"run 'missing_run' could not be anchored:"),
    ):
        resolve_compaction_bound(store, "missing_run", through_sequence=None)


def test_resolve_compaction_bound_refuses_unprojectable_state_when_version_remains_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with SQLiteStorage(str(tmp_path / "cmp.db")) as store:
        _seed_run(store)
        monkeypatch.setattr(store, "latest_version", lambda _run_id: None)
        with pytest.raises(
            ValueError,
            match=r"run 'run_cmp' could not be anchored: no projectable state",
        ):
            resolve_compaction_bound(store, "run_cmp", through_sequence=None)


def test_resolve_compaction_bound_reuses_fresh_head_anchor_without_reanchoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with SQLiteStorage(str(tmp_path / "cmp.db")) as store:
        head_before = _seed_run(store)
        state_at_head = CheckpointManager(store).project_current("run_cmp", full_history=True)
        store.put_version(state_at_head, reason="at head", force=True)
        latest_before = store.latest_version("run_cmp")
        assert latest_before is not None
        assert latest_before.source_sequence == head_before

        def fail_if_called(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("CheckpointManager.checkpoint should not be called")

        monkeypatch.setattr(CheckpointManager, "checkpoint", fail_if_called)

        state_version, through = resolve_compaction_bound(store, "run_cmp", through_sequence=None)

        assert state_version.version == latest_before.version
        assert through == head_before
