"""The three unexercised arms of the observation pass (issue #2473).

A recorded-only observation (bytes, no digest) must read `recorded`; an event
that names no tool or no path must be dropped; and a non-`TOOL_COMPLETED` event
must be skipped before the file is ever opened.
"""

from __future__ import annotations

from pathlib import Path

from continuum.events import Event, EventType
from continuum.models import Run
from continuum.recovery.observations import (
    _entry_from_event,
    _resolved_path,
    collect_observations,
    observation_status,
)
from continuum.storage import SQLiteStorage


def test_bytes_without_a_digest_is_recorded(tmp_path: Path) -> None:
    seen = tmp_path / "seen.txt"
    seen.write_bytes(b"hello")
    assert observation_status(str(seen), None, 5) == "recorded"
    # The neighbour arms still speak up, so this is not a catch-all.
    assert observation_status(str(seen), None, 4) == "changed"
    assert observation_status(str(tmp_path / "gone.txt"), None, 5) == "missing"


def test_the_pass_skips_other_events_and_drops_a_malformed_one(tmp_path: Path) -> None:
    with SQLiteStorage(str(tmp_path / "obs.db")) as store:
        store.create_run(Run(run_id="run_o", goal="watch the file"))
        (tmp_path / "a.txt").write_bytes(b"hello")
        (tmp_path / "b.txt").write_bytes(b"world")
        store.append_event(
            "run_o", EventType.TOOL_COMPLETED, {"tool": "write", "path": "a.txt", "bytes": 5}
        )
        # Not TOOL_COMPLETED, but the payload is otherwise a valid observation
        # (tool, existing path, matching bytes), so only the event-type guard
        # keeps it out of the rows.
        store.append_event(
            "run_o",
            EventType.WORK_ADDED,
            {"task_id": "t1", "description": "x", "tool": "write", "path": "b.txt", "bytes": 5},
        )
        # TOOL_COMPLETED with a path but no tool: skipped at _resolved_path, so
        # the branch needs a path to be reached at all.
        store.append_event("run_o", EventType.TOOL_COMPLETED, {"tool": "write"})
        # TOOL_COMPLETED with a path and no usable tool: _entry_from_event's own
        # guard, which the missing-path event never reaches.
        store.append_event("run_o", EventType.TOOL_COMPLETED, {"path": "c.txt"})

        observations = collect_observations(store, "run_o", after_sequence=0, root=tmp_path)

    assert [(row["path"], row["status"]) for row in observations.rows] == [("a.txt", "recorded")]
    # Recorded is not drift: the file still matches what was logged.
    assert observations.drift == []


def test_a_malformed_payload_is_rejected_by_the_entry_guard() -> None:
    # The missing-path event never reaches _entry_from_event: _resolved_path
    # drops it first. A path without a tool is the event that reaches the guard.
    event = Event(
        run_id="run_o",
        sequence=1,
        event_id="evt_1",
        type=EventType.TOOL_COMPLETED,
        payload={"path": "c.txt"},
    )
    assert _resolved_path(event, Path.cwd()) is not None
    assert _entry_from_event(event, Path.cwd()) is None


def test_a_missing_path_is_rejected_before_the_entry_guard() -> None:
    event = Event(
        run_id="run_o",
        sequence=2,
        event_id="evt_2",
        type=EventType.TOOL_COMPLETED,
        payload={"tool": "write"},
    )
    assert _resolved_path(event, Path.cwd()) is None
