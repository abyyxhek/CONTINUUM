"""Targeted coverage tests for continuum.agents.diagnose._expand_known_shell_defaults (issue #2340)."""

from __future__ import annotations

import pytest

from continuum.agents.diagnose import _expand_known_shell_defaults


def test_expand_known_shell_defaults_substitutes_set_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONTINUUM_TEST_DIR", "/opt/project")
    assert (
        _expand_known_shell_defaults("${CONTINUUM_TEST_DIR:-.}/bin/mcp") == "/opt/project/bin/mcp"
    )


def test_expand_known_shell_defaults_preserves_unset_or_empty_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CONTINUUM_TEST_DIR", raising=False)
    assert (
        _expand_known_shell_defaults("${CONTINUUM_TEST_DIR:-.}/bin/mcp")
        == "${CONTINUUM_TEST_DIR:-.}/bin/mcp"
    )

    monkeypatch.setenv("CONTINUUM_TEST_DIR", "")
    assert (
        _expand_known_shell_defaults("${CONTINUUM_TEST_DIR:-.}/bin/mcp")
        == "${CONTINUUM_TEST_DIR:-.}/bin/mcp"
    )
