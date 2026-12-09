"""Direct tests for the `cmd_health` advisory command (#2221).

`cmd_health` had no direct caller on `main`: every arm below -- the
no-active-run shortcut, the project-from-events fallback, and the three
swallow-and-report failure paths (prefix trust, trajectory report, reviewer
fatigue) -- was reachable only through the CLI entry point. The command is
read-only and advisory: it always returns ``ExitCode.OK``.
"""

from __future__ import annotations

import argparse
import io
import json

import pytest

from continuum.cli import ExitCode
from continuum.cli.main import cmd_health
from continuum.events import EventType
from continuum.models import Run
from continuum.storage import SQLiteStorage


def _args(run_id: str | None = None) -> argparse.Namespace:
    return argparse.Namespace(run_id=run_id, json=True, _palette=None)


def _seeded_run() -> SQLiteStorage:
    storage = SQLiteStorage(":memory:")
    storage.create_run(Run(run_id="run_1", goal="g"))
    storage.append_event("run_1", EventType.RUN_STARTED, {"goal": "g"})
    return storage


def _payload(out: io.StringIO) -> dict:
    return json.loads(out.getvalue())


def test_health_with_no_active_run_reports_full_trust() -> None:
    out = io.StringIO()
    code = cmd_health(_args(), SQLiteStorage(":memory:"), out, io.StringIO())

    assert code == ExitCode.OK
    assert _payload(out) == {
        "advisory": {
            "trust_score": 1.0,
            "breakdown": {"role": 1.0, "goal": 1.0, "evidence": 1.0},
        }
    }


def test_health_projects_from_events_when_no_checkpoint_exists() -> None:
    out = io.StringIO()
    code = cmd_health(_args("run_1"), _seeded_run(), out, io.StringIO())

    assert code == ExitCode.OK
    payload = _payload(out)
    assert payload["run_id"] == "run_1"
    assert 0.0 <= payload["advisory"]["trust_score"] <= 1.0


def test_health_reports_a_prefix_trust_failure_as_zero_trust(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(state: object) -> dict:
        raise RuntimeError("prefix store down")

    monkeypatch.setattr("continuum.analysis.prefix_trust.trust_over_prefix", _boom)
    out = io.StringIO()
    code = cmd_health(_args("run_1"), _seeded_run(), out, io.StringIO())

    assert code == ExitCode.OK
    payload = _payload(out)
    assert payload["error"] == "prefix store down"
    assert payload["advisory"]["trust_score"] == 0.0


def test_health_swallows_a_trajectory_report_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(storage: object, run_id: str) -> None:
        raise RuntimeError("trajectory store down")

    monkeypatch.setattr(
        "continuum.analysis.trajectory_report.health_maybe_generate_trajectory_report",
        _boom,
    )
    out = io.StringIO()
    code = cmd_health(_args("run_1"), _seeded_run(), out, io.StringIO())

    assert code == ExitCode.OK
    assert "trajectory_report" not in _payload(out)


def test_health_marks_fatigue_unavailable_when_its_probe_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(storage: object, run_id: str) -> dict:
        raise RuntimeError("fatigue store down")

    monkeypatch.setattr("continuum.recovery.fatigue.fatigue_advisory", _boom)
    out = io.StringIO()
    code = cmd_health(_args("run_1"), _seeded_run(), out, io.StringIO())

    assert code == ExitCode.OK
    assert _payload(out)["reviewer_fatigue"] == {
        "status": "unavailable",
        "error": "fatigue store down",
    }
