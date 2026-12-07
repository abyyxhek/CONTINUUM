"""Branch coverage for _expand_known_shell_defaults (issue #2340).

`src/continuum/agents/diagnose.py` sits at 95.2% coverage; the two untested
lines are the body of the `_sub` replacement inside
`_expand_known_shell_defaults`: a set, non-empty variable is expanded, while
an unset or empty one leaves the `${VAR:-default}` text untouched. These
tests pin both arms plus the boundary paths around them. Tests only: no
`src/` behaviour change.
"""

from __future__ import annotations

import pytest

from continuum.agents.diagnose import _expand_known_shell_defaults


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
