"""Branch coverage for _expand_known_shell_defaults (issue #2340).

`src/continuum/agents/diagnose.py` sits at 95.2% coverage; the two untested
lines are the body of the `_sub` replacement inside
`_expand_known_shell_defaults`: a set, non-empty variable is expanded, while
an unset or empty one leaves the `${VAR:-default}` text untouched. These
tests pin both arms plus the boundary paths around them. Tests only: no
`src/` behaviour change.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from continuum.agents import diagnose
from continuum.agents.diagnose import (
    DoctorReport,
    IdeReport,
    _expand_known_shell_defaults,
    render_report,
)
from continuum.mcp.authz import AuthorizationPolicy


def test_set_variable_is_expanded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A set, non-empty variable is replaced by its value (line 158)."""
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", "/home/u/proj")
    assert (
        _expand_known_shell_defaults("${CLAUDE_PROJECT_DIR:-.}/.venv/bin/continuum-mcp")
        == "/home/u/proj/.venv/bin/continuum-mcp"
    )


def test_unset_variable_leaves_placeholder_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unset variable keeps the whole `${VAR:-default}` text (line 158)."""
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    assert (
        _expand_known_shell_defaults("${CLAUDE_PROJECT_DIR:-.}/.venv/bin/continuum-mcp")
        == "${CLAUDE_PROJECT_DIR:-.}/.venv/bin/continuum-mcp"
    )


def test_empty_variable_leaves_placeholder_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty variable is falsy, so the placeholder is left as-is (line 158)."""
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", "")
    assert (
        _expand_known_shell_defaults("${CLAUDE_PROJECT_DIR:-.}/.venv/bin/continuum-mcp")
        == "${CLAUDE_PROJECT_DIR:-.}/.venv/bin/continuum-mcp"
    )


def test_mixed_placeholders_expand_only_the_set_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each placeholder is judged on its own variable."""
    monkeypatch.setenv("HOME_DIR", "/home/u")
    monkeypatch.delenv("MISSING_VAR", raising=False)
    assert (
        _expand_known_shell_defaults("${HOME_DIR:-~}/x/${MISSING_VAR:-dflt}/y")
        == "/home/u/x/${MISSING_VAR:-dflt}/y"
    )


def test_command_without_placeholders_is_unchanged() -> None:
    """Plain commands pass through untouched."""
    assert _expand_known_shell_defaults("continuum mcp start") == "continuum mcp start"


def _ide(**overrides: Any) -> IdeReport:
    base: dict[str, Any] = {
        "ide": "cursor",
        "surface": "mcp",
        "wired": True,
        "stale": False,
        "degraded": False,
        "summary": "ok",
    }
    base.update(overrides)
    return IdeReport(**base)


def test_hooks_detail_without_marker_is_skipped() -> None:
    """A hooks detail with neither marker is dropped (line 677)."""
    ide = _ide(stale=True, surface="hooks", details=("restart the server",))
    assert "restart the server" not in render_report(DoctorReport(ides=(ide,)))


def test_hooks_detail_with_read_only_marker_is_shown() -> None:
    """A hooks detail mentioning read-only survives the filter."""
    ide = _ide(stale=True, surface="hooks", details=("read-only mode is on",))
    assert "read-only mode is on" in render_report(DoctorReport(ides=(ide,)))


def test_hooks_detail_with_bakes_marker_is_shown() -> None:
    """A hooks detail mentioning bakes survives the filter."""
    ide = _ide(stale=True, surface="hooks", details=("bakes the old path",))
    assert "bakes the old path" in render_report(DoctorReport(ides=(ide,)))


def test_non_hooks_details_are_all_shown() -> None:
    """The filter only applies to the hooks surface."""
    ide = _ide(stale=True, surface="mcp", details=("restart the server",))
    assert "restart the server" in render_report(DoctorReport(ides=(ide,)))


def test_remedy_line_is_shown_after_details() -> None:
    """A remedy is rendered as a fix line."""
    ide = _ide(stale=True, details=("old path",), remedy="re-run setup")
    rendered = render_report(DoctorReport(ides=(ide,)))
    assert "-> fix: re-run setup" in rendered


def test_server_healthy_line() -> None:
    """A healthy server appends the handshake-ok line (line 687)."""
    rendered = render_report(DoctorReport(ides=(_ide(),), server={"healthy": True}))
    assert "server: handshake ok." in rendered
    assert "healthy: every wired IDE is current and authorized." in rendered


def test_server_unhealthy_line() -> None:
    """An unhealthy server appends the handshake-failed line (line 687)."""
    rendered = render_report(DoctorReport(ides=(_ide(),), server={"healthy": False}))
    assert "server: handshake failed; see `continuum mcp doctor`." in rendered
    assert "not healthy:" in rendered


def test_no_server_line_when_server_is_none() -> None:
    """No server section means no server line at all."""
    assert "server:" not in render_report(DoctorReport(ides=(_ide(),)))


def _policy_for(host: str) -> AuthorizationPolicy:
    return AuthorizationPolicy(allowed=[host])


def test_scan_mcp_host_reports_a_malformed_dict_container(tmp_path: Path) -> None:
    """A dict-typed container holding a string is reported, not fatal (#2272)."""

    root = tmp_path / "project"
    home = tmp_path / "home"
    root.mkdir()
    home.mkdir()
    path = root / ".cursor" / "mcp.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"mcpServers": "not-an-object"}), encoding="utf-8")

    report = diagnose._scan_mcp_host("cursor", root=root, home=home, policy=_policy_for("cursor"))

    assert report.wired is False
    assert any("is not a cursor config" in detail for detail in report.details)


def test_scan_mcp_host_reports_a_malformed_list_container(tmp_path: Path) -> None:
    """A list-typed container holding a mapping is reported, not fatal (#2272)."""

    root = tmp_path / "project"
    home = tmp_path / "home"
    root.mkdir()
    home.mkdir()
    path = root / ".continue" / "config.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("mcpServers:\n  name: continuum-mcp\n", encoding="utf-8")

    report = diagnose._scan_mcp_host(
        "continue", root=root, home=home, policy=_policy_for("continue")
    )

    assert report.wired is False
    assert any("is not a continue config" in detail for detail in report.details)
