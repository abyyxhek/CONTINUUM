"""Tests for approve_merge refusals and anchor resolution in recovery/merge.py (#2535)."""

from __future__ import annotations

from pathlib import Path

import pytest

from continuum.checkpoint import CheckpointManager
from continuum.events import EventType
from continuum.models import Run
from continuum.recovery.merge import approve_merge
from continuum.storage import SQLiteStorage


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _seed_run(
    store: SQLiteStorage,
    run_id: str,
    *,
    with_checkpoint: bool = True,
    extra_events: int = 0,
) -> None:
    store.create_run_started(Run(run_id=run_id, goal=f"Goal for {run_id}"))
    store.append_event(
        run_id,
        EventType.EVIDENCE_ADDED,
        {"evidence_id": f"ev_{run_id}", "summary": "verified"},
    )
    for idx in range(extra_events):
        store.append_event(
            run_id,
            EventType.EVIDENCE_ADDED,
            {"evidence_id": f"ev_{run_id}_{idx}", "summary": "extra"},
        )
    if with_checkpoint:
        CheckpointManager(store).checkpoint(run_id, reason="baseline")


@pytest.mark.parametrize("bad_reason", ["", "   \t\n"])
def test_approve_merge_refuses_empty_or_blank_reason(tmp_path: Path, bad_reason: str) -> None:
    with SQLiteStorage(str(tmp_path / "merge.db")) as store:
        _seed_run(store, "target")
        with pytest.raises(
            ValueError,
            match="a merge needs a stated reason; the reason is the audit",
        ):
            approve_merge(store, "target", reason=bad_reason)


def test_approve_merge_refuses_self_merge(tmp_path: Path) -> None:
    with SQLiteStorage(str(tmp_path / "merge.db")) as store:
        _seed_run(store, "run_same")
        with pytest.raises(ValueError, match="cannot merge a run into itself"):
            approve_merge(store, "run_same", source_run_id="run_same", reason="audit")


def test_approve_merge_refuses_negative_target_anchor(tmp_path: Path) -> None:
    with SQLiteStorage(str(tmp_path / "merge.db")) as store:
        _seed_run(store, "target")
        with pytest.raises(ValueError, match="anchor_sequence must be non-negative, got -1"):
            approve_merge(store, "target", anchor_sequence=-1, reason="audit")


def test_approve_merge_refuses_target_anchor_beyond_head(tmp_path: Path) -> None:
    with SQLiteStorage(str(tmp_path / "merge.db")) as store:
        _seed_run(store, "target")
        head = store.last_sequence("target")
        beyond = head + 5
        with pytest.raises(
            ValueError,
            match=rf"anchor sequence {beyond} is beyond run 'target' head {head}",
        ):
            approve_merge(store, "target", anchor_sequence=beyond, reason="audit")


def test_approve_merge_refuses_negative_source_anchor(tmp_path: Path) -> None:
    with SQLiteStorage(str(tmp_path / "merge.db")) as store:
        _seed_run(store, "target")
        _seed_run(store, "source")
        with pytest.raises(ValueError, match="source_anchor_sequence must be non-negative, got -2"):
            approve_merge(
                store,
                "target",
                source_run_id="source",
                source_anchor_sequence=-2,
                reason="audit",
            )


def test_approve_merge_refuses_source_anchor_beyond_head(tmp_path: Path) -> None:
    with SQLiteStorage(str(tmp_path / "merge.db")) as store:
        _seed_run(store, "target")
        _seed_run(store, "source")
        source_head = store.last_sequence("source")
        beyond = source_head + 3
        with pytest.raises(
            ValueError,
            match=rf"anchor sequence {beyond} is beyond run 'source' head {source_head}",
        ):
            approve_merge(
                store,
                "target",
                source_run_id="source",
                source_anchor_sequence=beyond,
                reason="audit",
            )


def test_approve_merge_defaults_anchor_sequence_to_latest_version(tmp_path: Path) -> None:
    with SQLiteStorage(str(tmp_path / "merge.db")) as store:
        _seed_run(store, "target", with_checkpoint=True)
        latest = store.latest_version("target")
        assert latest is not None
        expected_anchor = latest.source_sequence

        run = approve_merge(store, "target", reason="  accept target tail  ")
        assert run.run_id == "target"

        merged_events = [
            ev for ev in store.read_events("target") if ev.type is EventType.RUN_MERGED
        ]
        assert len(merged_events) == 1
        payload = merged_events[0].payload
        assert payload["reason"] == "accept target tail"
        assert payload["anchor_sequence"] == expected_anchor
        assert payload["source_run_id"] is None
        assert payload["edit_type"] == "merge"


def test_approve_merge_with_source_run_records_both_sides(tmp_path: Path) -> None:
    with SQLiteStorage(str(tmp_path / "merge.db")) as store:
        _seed_run(store, "target", with_checkpoint=True)
        _seed_run(store, "source", with_checkpoint=True, extra_events=2)
        expected_target = store.latest_version("target")
        expected_source = store.latest_version("source")
        assert expected_target is not None
        assert expected_source is not None
        assert expected_target.source_sequence != expected_source.source_sequence

        run = approve_merge(
            store,
            "target",
            source_run_id="source",
            reason="combine verified branch",
        )
        assert run.run_id == "target"

        merged = [ev for ev in store.read_events("target") if ev.type is EventType.RUN_MERGED][-1]
        assert merged.payload["source_run_id"] == "source"
        assert merged.payload["target_anchor_sequence"] == expected_target.source_sequence
        assert merged.payload["source_anchor_sequence"] == expected_source.source_sequence
        expected_summary = {
            "unsettled_authorizations": [],
            "depended_results": [],
            "uncertain_slots": [],
        }
        assert merged.payload["target_summary"] == expected_summary
        assert merged.payload["source_summary"] == expected_summary

        # Explicit source_anchor_sequence path is also honored with distinct anchors.
        approve_merge(
            store,
            "target",
            source_run_id="source",
            anchor_sequence=1,
            source_anchor_sequence=2,
            reason="explicit anchors",
        )
        merged_explicit = [
            ev for ev in store.read_events("target") if ev.type is EventType.RUN_MERGED
        ][-1]
        assert merged_explicit.payload["target_anchor_sequence"] == 1
        assert merged_explicit.payload["source_anchor_sequence"] == 2
