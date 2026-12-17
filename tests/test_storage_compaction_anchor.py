"""Compaction can reuse a version that already covers the event log."""

from pathlib import Path

import pytest

from continuum.checkpoint import CheckpointManager
from continuum.checkpoint.policy import CheckpointTrigger
from continuum.models import Run
from continuum.storage import SQLiteStorage
from continuum.storage.compaction import resolve_compaction_bound


def test_compaction_reuses_the_head_without_moving_the_recovery_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Checkpoints write .continuum/resume.json even with in-memory storage.
    monkeypatch.chdir(tmp_path)
    run_id = "compact"
    with SQLiteStorage(":memory:") as storage:
        storage.create_run_started(Run(run_id=run_id, goal="preserve the recovery point"))
        manager = CheckpointManager(storage)
        recovery = manager.checkpoint_on_recovery(run_id)
        before = len(storage.list_checkpoints(run_id))

        resolve_compaction_bound(storage, run_id, None)

        checkpoints = storage.list_checkpoints(run_id)
        assert len(checkpoints) == before + 1
        assert checkpoints[-1].trigger == CheckpointTrigger.COMPACTION
        assert manager.last_recovery_anchor(run_id) == recovery

        # The checkpoint itself appended an event. Persist its projection at
        # the new head without appending another checkpoint.
        head = storage.last_sequence(run_id)
        current = manager.project_current(run_id)
        assert current.source_sequence == head
        version = storage.put_version(current, force=True)

        reused, through = resolve_compaction_bound(storage, run_id, None)

        assert reused.version == version
        assert through == head
        assert len(storage.list_checkpoints(run_id)) == len(checkpoints)
        assert manager.last_recovery_anchor(run_id) == recovery
