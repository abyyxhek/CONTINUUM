"""Targeted coverage tests for continuum.tui.model.overview_lines (issue #2269)."""

from __future__ import annotations

from pathlib import Path

from continuum.events import EventType
from continuum.models import Origin, Run
from continuum.storage import SQLiteStorage
from continuum.tui.model import overview_lines


def test_overview_lines_renders_plan_and_external_dependencies(tmp_path: Path) -> None:
    db = str(tmp_path / "tui_overview.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_tui_1", goal="Ship release"))
        store.append_event(
            "run_tui_1",
            EventType.PLAN_UPSERT,
            {
                "plan_id": "plan_1",
                "units": [{"id": "step_1", "title": "Run tests", "status": "done"}],
            },
            source=Origin.DETERMINISTIC,
        )
        store.append_event(
            "run_tui_1",
            EventType.DEPENDENCY_DECLARED,
            {"resource": "python", "version": "3.14.0"},
            source=Origin.DETERMINISTIC,
        )

        lines = overview_lines(store, "run_tui_1")

    rendered = "\n".join(lines)
    assert "plan:        1 unit(s)" in rendered
    assert "  - step_1: Run tests [completed]" in rendered
    assert "dependencies:" in rendered
    assert "  - python: 3.14.0 [" in rendered


def test_overview_lines_without_plan_or_dependencies(tmp_path: Path) -> None:
    db = str(tmp_path / "tui_overview_empty.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_tui_2", goal="Minimal run"))

        lines = overview_lines(store, "run_tui_2")

    rendered = "\n".join(lines)
    assert "plan:        (none)" in rendered
    assert "dependencies:" not in rendered
