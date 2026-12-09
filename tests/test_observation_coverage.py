"""Atomic observation writes (issue #2263).

``_replace_atomically`` must leave the new payload in place with no debris
beside it, and a failed replace must clean up its temp file and re-raise
instead of leaving a half-written observation behind.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from continuum.mcp.observation import _replace_atomically


def _debris(target: Path) -> list[Path]:
    return [p for p in target.parent.iterdir() if p.name.startswith(".observed-")]


def test_replace_atomically_writes_payload_and_leaves_no_debris(tmp_path: Path) -> None:
    target = tmp_path / "observed.json"
    _replace_atomically(target, '{"client": "cursor"}')
    assert target.read_text(encoding="utf-8") == '{"client": "cursor"}'
    assert _debris(target) == []


def test_replace_atomically_replaces_existing_content(tmp_path: Path) -> None:
    target = tmp_path / "observed.json"
    target.write_text("old", encoding="utf-8")
    _replace_atomically(target, "new")
    assert target.read_text(encoding="utf-8") == "new"
    assert _debris(target) == []


def test_replace_atomically_cleans_up_after_failed_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "observed.json"
    target.write_text("old", encoding="utf-8")

    def _boom(src: str, dst: str) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="replace failed"):
        _replace_atomically(target, "new")
    assert target.read_text(encoding="utf-8") == "old"
    assert _debris(target) == []
