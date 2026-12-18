"""Tests for semantic checkpoint diffing and rewind-impact preview (issue #2169)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from continuum.actions import ActionLedger
from continuum.checkpoint import CheckpointManager
from continuum.checkpoint.diff import (
    _RewindPreviewStorageView,
    compare_checkpoints,
    render_checkpoint_diff,
)
from continuum.cli import ExitCode, main
from continuum.events import EventType
from continuum.models import Goal, Progress, Run, SemanticState, StateCheckpoint
from continuum.storage import SQLiteStorage
from continuum.storage.base import RunNotFound


def _run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_compare_two_checkpoints_and_live_rewind_impact(tmp_path: Path) -> None:
    db = str(tmp_path / "cp_diff.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_cp", goal="ship feature"))
        store.append_event(
            "run_cp", EventType.WORK_ADDED, {"task_id": "t1", "description": "step 1"}
        )
        store.append_event("run_cp", EventType.WORK_COMPLETED, {"task_id": "t1"})
        store.append_event(
            "run_cp",
            EventType.DECISION_CREATED,
            {"decision_id": "d1", "decision": "use sqlite", "reason": "embedded"},
        )
        mgr = CheckpointManager(store)
        cp1 = mgr.checkpoint("run_cp", reason="before risky action")

        store.append_event(
            "run_cp",
            EventType.EVIDENCE_ADDED,
            {"evidence_id": "ev1", "summary": "integration benchmark"},
        )
        store.append_event(
            "run_cp",
            EventType.FINDING_ADDED,
            {"finding_id": "f1", "claim": "latency ok", "confidence": 0.9},
        )
        ledger = ActionLedger(store, "run_cp")
        claim = ledger.claim("deploy_prod", {"env": "prod"}, key="deploy:prod")
        ledger.fail(claim.key, "network drop after send", certain=False)
        cp2 = mgr.checkpoint("run_cp", reason="after uncertain action")

        # 1. Checkpoint-to-checkpoint comparison.
        diff = compare_checkpoints(store, "run_cp", cp1.checkpoint_id, cp2.checkpoint_id)
        assert diff.before.checkpoint_id == cp1.checkpoint_id
        assert diff.after.checkpoint_id == cp2.checkpoint_id
        assert diff.before.trigger == cp1.trigger
        assert diff.before.integrity_hash == cp1.integrity_hash
        changed_ids = {e.component_id for e in diff.semantic_diff.entries}
        assert "ev1" in changed_ids
        assert "f1" in changed_ids

        # Rewinding to cp1 would clear the post-cp1 UNKNOWN action and move
        # resume mode back from REQUEST_HUMAN -> RESUME (though gate reports
        # the open slot blocker for audit).
        assert diff.rewind_impact.current_mode == "request_human"
        assert diff.rewind_impact.projected_mode == "resume"
        assert diff.rewind_impact.current_safe is False
        assert diff.rewind_impact.projected_safe is True
        assert diff.rewind_impact.mode_changed is True
        assert len(diff.rewind_impact.cleared_uncertain_actions) == 1
        assert diff.rewind_impact.repair_plan_changed is True
        assert diff.rewind_impact.rewind_allowed is False
        assert diff.rewind_impact.precondition_blockers

        rendered = render_checkpoint_diff(diff)
        assert "Checkpoint comparison for run run_cp" in rendered
        assert "Resume mode: request_human -> resume" in rendered
        assert "Cleared uncertain actions (1):" in rendered

        # 2. Single-checkpoint comparison against live state (pure read-only).
        before_count = len(store.read_all_events("run_cp"))
        live_diff = compare_checkpoints(store, "run_cp", cp1.checkpoint_id)
        assert live_diff.after.checkpoint_id is None
        assert live_diff.after.trigger == "live"
        assert len(store.read_all_events("run_cp")) == before_count


def test_cli_diff_checkpoint_json_and_legacy_version_diff(tmp_path: Path) -> None:
    db = str(tmp_path / "cli_diff.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_42", goal="compare"))
        mgr = CheckpointManager(store)
        cp1 = mgr.checkpoint("run_42", reason="first")
        store.append_event(
            "run_42",
            EventType.DECISION_CREATED,
            {"decision_id": "d2", "decision": "keep modular", "reason": "clarity"},
        )
        cp2 = mgr.checkpoint("run_42", reason="second")

    # 1. Existing version-to-version diff still works identically.
    code_v, out_v, err_v = _run_cli(
        "--db", db, "--json", "diff", "run_42", str(cp1.version), str(cp2.version)
    )
    assert code_v == ExitCode.OK, err_v
    v_data = json.loads(out_v)
    assert v_data["from_version"] == cp1.version
    assert v_data["to_version"] == cp2.version
    assert any(e["component_id"] == "d2" for e in v_data["entries"])

    # 2. `continuum diff <run_id> --checkpoint <id1> <id2>` JSON output.
    code_cp, out_cp, err_cp = _run_cli(
        "--db",
        db,
        "--json",
        "diff",
        "run_42",
        "--checkpoint",
        cp1.checkpoint_id,
        cp2.checkpoint_id,
    )
    assert code_cp == ExitCode.OK, err_cp
    cp_data = json.loads(out_cp)
    assert cp_data["before"]["checkpoint_id"] == cp1.checkpoint_id
    assert cp_data["after"]["checkpoint_id"] == cp2.checkpoint_id
    assert cp_data["rewind_impact"]["projected_mode"] == "resume"
    assert cp_data["rewind_impact"]["rewind_allowed"] is True
    assert any(e["component_id"] == "d2" for e in cp_data["semantic_diff"]["entries"])

    # 3. `continuum diff --checkpoint <id1> <id2>` without explicit run_id resolves run from checkpoint_id.
    code_auto, out_auto, err_auto = _run_cli(
        "--db",
        db,
        "--json",
        "diff",
        "--checkpoint",
        cp1.checkpoint_id,
        cp2.checkpoint_id,
    )
    assert code_auto == ExitCode.OK, err_auto
    assert json.loads(out_auto)["run_id"] == "run_42"

    # 4. Unknown checkpoint returns NOT_FOUND cleanly.
    code_miss, _, err_miss = _run_cli(
        "--db",
        db,
        "diff",
        "run_42",
        "--checkpoint",
        "cp_does_not_exist",
    )
    assert code_miss == ExitCode.NOT_FOUND
    assert "no checkpoint" in err_miss


def test_rewind_preview_caps_the_read_window_at_the_target(tmp_path: Path) -> None:
    """A preview shows no history the rewind would discard (issue #2481)."""
    db = str(tmp_path / "cp_bound.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_bound", goal="ship feature"))
        for tiny_id in ("t1", "t2", "t3"):
            store.append_event(
                "run_bound", EventType.WORK_ADDED, {"task_id": tiny_id, "description": tiny_id}
            )
        target = CheckpointManager(store).checkpoint("run_bound", reason="three events")
        for tiny_id in ("t4", "t5"):
            store.append_event(
                "run_bound", EventType.WORK_ADDED, {"task_id": tiny_id, "description": tiny_id}
            )
        inner_events = list(store.read_events("run_bound"))
        inner_total = len(inner_events)
        view = _RewindPreviewStorageView(store, "run_bound", target)

        # No upto: clamped to the target's sequence.
        assert view._bound_upto(None) == target.state.source_sequence
        # Above the target: clamped down to it, not passed through.
        assert view._bound_upto(99) == target.state.source_sequence
        # Below the target: honoured as passed.
        assert view._bound_upto(1) == 1
        # The three windows differ: the first two stop at the target, the last
        # at the sequence asked for.
        bound = target.state.source_sequence
        assert list(view.read_events("run_bound")) == inner_events[:bound]
        assert list(view.read_events("run_bound", upto=99)) == inner_events[:bound]
        assert list(view.read_events("run_bound", upto=1)) == inner_events[:1]
        assert bound < inner_total
        # The inner store still reads the whole run, checkpoint events included.
        assert len(store.read_events("run_bound")) == inner_total

        # Archived history obeys the same cap: after compaction the preview must
        # still stop at the target, or an uncertain action from after the
        # checkpoint would show up in it (#2481, checked on 771eb024).
        store.compact_run("run_bound")
        archived = list(store.read_archived_events("run_bound"))
        assert archived[-1].sequence > bound
        assert list(view.read_all_events("run_bound")) == archived[:bound]
        assert list(view.read_all_events("run_bound", upto=99)) == archived[:bound]
        assert list(view.read_all_events("run_bound", upto=1)) == archived[:1]


def _state(sequence: int, completed: int) -> SemanticState:
    return SemanticState(
        run_id="run_1",
        goal=Goal(description="ship the thing"),
        progress=Progress(total=100, completed=completed),
        source_sequence=sequence,
    )


@pytest.fixture
def store(tmp_path: Path) -> SQLiteStorage:
    storage = SQLiteStorage(str(tmp_path / "preview.db"))
    storage.create_run(Run(run_id="run_1", goal="ship the thing"))
    for word in ("one", "two", "three"):
        storage.append_event("run_1", EventType.RUN_STARTED, {"goal": word})
    storage.put_version(_state(1, 10))
    storage.put_version(_state(3, 30))
    storage.put_checkpoint(StateCheckpoint(run_id="run_1", version=0, state=_state(1, 10)))
    storage.put_checkpoint(StateCheckpoint(run_id="run_1", version=1, state=_state(3, 30)))
    yield storage
    storage.close()


@pytest.fixture
def target(store: SQLiteStorage) -> StateCheckpoint:
    # The first checkpoint: history stops at sequence 1.
    return store.list_checkpoints("run_1")[0]


@pytest.fixture
def view(store: SQLiteStorage, target: StateCheckpoint) -> _RewindPreviewStorageView:
    return _RewindPreviewStorageView(store, "run_1", target)


def test_reads_are_forwarded(view: _RewindPreviewStorageView, store: SQLiteStorage) -> None:
    run = store.get_run("run_1")
    assert view.get_run("run_1") == run
    assert view.get_active_run() == run
    assert list(view.list_runs()) == [run]
    assert view.close() is None
    # Closing the view is the view's own lifetime: the store behind it stays
    # open, or every later reader of the run loses access (#2474).
    assert store.get_run("run_1") == run
    assert len(store.read_events("run_1")) == 3


def test_another_run_is_not_found(view: _RewindPreviewStorageView) -> None:
    with pytest.raises(RunNotFound):
        view.get_run("run_2")


def test_history_stops_at_the_target_checkpoint(
    view: _RewindPreviewStorageView, store: SQLiteStorage
) -> None:
    assert view.last_sequence("run_1") == 1
    assert len(view.read_events("run_1")) == 1
    # An explicit upto above the cap is still capped; below it is honoured.
    assert len(view.read_events("run_1", upto=99)) == 1
    assert len(view.read_events("run_1", upto=0)) == 0
    # Archived history is forwarded with the same cap: nothing was compacted here,
    # so it matches the inner store asked for the capped sequence.
    assert list(view.read_archived_events("run_1", upto=99)) == list(
        store.read_archived_events("run_1", upto=1)
    )
    # The inner store is untouched by the projection.
    assert len(store.read_events("run_1")) == 3


def test_versions_stop_at_the_target_checkpoint(view: _RewindPreviewStorageView) -> None:
    assert view.list_versions("run_1") == [0]
    assert view.latest_version("run_1").progress.completed == 10
    assert view.latest_version("run_2") is None
    assert view.get_version("run_1", 0).progress.completed == 10


def test_checkpoints_stop_at_the_target_checkpoint(
    view: _RewindPreviewStorageView, target: StateCheckpoint
) -> None:
    assert [cp.version for cp in view.list_checkpoints("run_1")] == [0]
    assert view.latest_checkpoint("run_1") == target
    assert view.get_checkpoint(target.checkpoint_id) == target


def test_integrity_and_read_only_writes(view: _RewindPreviewStorageView) -> None:
    report = view.verify_events("run_1")
    assert report.ok is True
    # A wrapper that skipped verification and returned an empty report would
    # also be ok, so pin that the chain was walked.
    assert report.checked == 3

    with pytest.raises(NotImplementedError):
        view.create_run(Run(run_id="run_2", goal="another"))
    with pytest.raises(NotImplementedError):
        view.create_run_started(Run(run_id="run_3", goal="another"))
    with pytest.raises(NotImplementedError):
        view.update_run(Run(run_id="run_1", goal="changed"))
    with pytest.raises(NotImplementedError):
        view.append_event("run_1", EventType.RUN_STARTED, {})
    with pytest.raises(NotImplementedError):
        view.put_version(_state(9, 90))
    with pytest.raises(NotImplementedError):
        view.put_checkpoint(StateCheckpoint(run_id="run_1", state=_state(9, 90)))
    with pytest.raises(NotImplementedError):
        view.delete_checkpoint("checkpoint_x")


def test_a_tampered_chain_fails_the_view_report(
    view: _RewindPreviewStorageView, store: SQLiteStorage
) -> None:
    store._connection.execute(
        "UPDATE events SET payload = ? WHERE run_id = ? AND sequence = ?",
        ('{"goal": "tampered"}', "run_1", 2),
    )
    store._connection.commit()
    report = view.verify_events("run_1")
    assert report.ok is False
    assert report.violations
