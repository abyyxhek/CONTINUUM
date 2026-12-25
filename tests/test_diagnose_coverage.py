"""Targeted coverage tests for continuum.agents.diagnose._expand_known_shell_defaults (issue #2340)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from continuum.agents.diagnose import (
    _declared_clients,
    _expand_known_shell_defaults,
    _read_config,
    _scan_hook_client,
)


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


def test_read_config_returns_none_for_unknown_suffix_but_parses_extensionless(
    tmp_path: Path,
) -> None:
    """Unknown suffixes return None even when valid JSON; extensionless parses as JSON (#2527)."""
    txt_cfg = tmp_path / "settings.txt"
    txt_cfg.write_text(json.dumps({"ok": True}), encoding="utf-8")
    assert _read_config(txt_cfg) is None

    bare_cfg = tmp_path / "settings"
    bare_cfg.write_text(json.dumps({"ok": True}), encoding="utf-8")
    assert _read_config(bare_cfg) == {"ok": True}


@pytest.mark.parametrize(
    "entry",
    [
        {"env": "not-a-mapping"},
        {"env": ["not", "a", "mapping"]},
        {"env": {"UNRELATED": "1"}},
    ],
)
def test_declared_clients_returns_empty_for_non_mapping_or_missing_policy_env(
    entry: dict[str, object],
) -> None:
    """Non-mapping env blocks and env blocks without policy vars yield () (#2527)."""
    assert _declared_clients(entry) == ()


def test_scan_hook_client_ignores_non_managed_continuum_string(tmp_path: Path) -> None:
    """A string mentioning continuum that is not a managed hook leaves wired=False (#2527)."""
    settings = tmp_path / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "PostToolUse": [
                        {
                            "matcher": "Write",
                            "hooks": [{"type": "command", "command": "echo continuum notes"}],
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    report = _scan_hook_client("claude-code", root=tmp_path, home=tmp_path)
    assert report.wired is False
    assert report.details == ()
    assert report.summary == "claude-code: nothing configured"
