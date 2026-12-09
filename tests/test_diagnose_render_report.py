"""Targeted coverage tests for continuum.agents.diagnose.render_report (issue #2341)."""

from __future__ import annotations

from types import SimpleNamespace

from continuum.agents.diagnose import DEGRADED, DoctorReport, render_report


def test_render_report_filters_hooks_details_and_renders_server_status() -> None:
    hooks_ide = SimpleNamespace(
        ide="claude",
        surface="hooks",
        wired=True,
        state=DEGRADED,
        unresolved=False,
        stale=False,
        degraded=True,
        summary="degraded",
        details=[
            "ordinary hook note",
            "read-only gate active",
            "bakes --project flag",
        ],
        remedy="reinstall hooks",
    )

    ok_report = DoctorReport(
        ides=(hooks_ide,),  # type: ignore[arg-type]
        server={"healthy": True},
    )
    ok_text = render_report(ok_report)
    assert "ordinary hook note" not in ok_text
    assert "read-only gate active" in ok_text
    assert "bakes --project flag" in ok_text
    assert "server: handshake ok." in ok_text

    bad_report = DoctorReport(
        ides=(hooks_ide,),  # type: ignore[arg-type]
        server={"healthy": False},
    )
    bad_text = render_report(bad_report)
    assert "server: handshake failed; see `continuum mcp doctor`." in bad_text
