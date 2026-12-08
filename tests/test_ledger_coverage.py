"""Targeted coverage tests for ``continuum.actions.ledger.get_memory_provenance`` (#2373).

The action-index fallback in ``get_memory_provenance`` swallows any failure
the foreign index raises that is not a corrupt record: a flaky index must
not fail the forensic lookup, it just contributes nothing, so the lookup
returns ``None`` when nothing else matched.
"""

from __future__ import annotations

from typing import Any

import pytest

from continuum.actions.ledger import get_memory_provenance
from continuum.storage import SQLiteStorage


def test_a_failing_action_index_is_swallowed_and_the_lookup_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A generic index failure is not a corrupt record: the lookup just misses."""
    storage = SQLiteStorage(":memory:")
    monkeypatch.setattr(storage, "supports_action_index", True)

    def _flaky_foreign(key: str, exclude_run: str = "") -> Any:
        raise RuntimeError("index unavailable")

    monkeypatch.setattr(storage, "foreign_action", _flaky_foreign)

    assert get_memory_provenance(storage, "a" * 64) is None
