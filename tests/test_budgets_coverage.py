"""Branch coverage for ensure_authorization_entry (issue #2330).

`src/continuum/budgets.py` sits at 97.8% coverage; the two untested lines in
`ensure_authorization_entry` are the guards that refuse a malformed
`authorization_bound` section. These tests pin both refusal arms plus the
success and fallback paths around them. Tests only: no `src/` behaviour change.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from continuum.budgets import (
    AUTHORIZATION_BOUND_KEY,
    FALLBACK_MAX_ATTEMPTS,
    BudgetConfigError,
    ensure_authorization_entry,
    load_budgets,
)


@pytest.mark.parametrize("bad_section", ["send_invoice", ["send_invoice"], 3])
def test_non_object_authorization_bound_section_refused(bad_section: Any) -> None:
    """A non-object `authorization_bound` section is refused (line 729)."""
    raw: dict[str, Any] = {AUTHORIZATION_BOUND_KEY: bad_section}
    with pytest.raises(BudgetConfigError, match="'authorization_bound' must be an object"):
        ensure_authorization_entry(raw, "send_invoice", "auth-1")


@pytest.mark.parametrize("bad_entries", ["auth-1", ["auth-1"], 3])
def test_non_object_entries_for_action_type_refused(bad_entries: Any) -> None:
    """Non-object entries for one action type are refused (line 732)."""
    raw: dict[str, Any] = {AUTHORIZATION_BOUND_KEY: {"send_invoice": bad_entries}}
    with pytest.raises(
        BudgetConfigError,
        match="authorization-bound entries for 'send_invoice' must be an object",
    ):
        ensure_authorization_entry(raw, "send_invoice", "auth-1")


def test_fresh_authorization_gets_type_cap() -> None:
    """A fresh authorization starts at counter 0 with the per-type cap."""
    raw: dict[str, Any] = {"action_types": {"send_invoice": {"max_attempts": 5}}}
    entry = ensure_authorization_entry(raw, "send_invoice", "auth-1")
    assert entry == {"counter": 0, "max_attempts": 5}
    # The helper mutates `raw` in place: the section and entry are stored.
    assert raw[AUTHORIZATION_BOUND_KEY]["send_invoice"]["auth-1"] is entry


def test_fresh_authorization_falls_back_to_default_then_builtin() -> None:
    """No per-type cap: the registry default wins, else the builtin fallback."""
    with_default: dict[str, Any] = {"default_max_attempts": 2}
    entry = ensure_authorization_entry(with_default, "send_invoice", "auth-1")
    assert entry["max_attempts"] == 2

    bare: dict[str, Any] = {}
    entry = ensure_authorization_entry(bare, "send_invoice", "auth-1")
    assert entry["max_attempts"] == FALLBACK_MAX_ATTEMPTS


def test_bare_int_type_spec_and_cap_of_one() -> None:
    """A bare integer type spec is honoured, including a cap of one."""
    raw: dict[str, Any] = {"action_types": {"send_invoice": 1}}
    entry = ensure_authorization_entry(raw, "send_invoice", "auth-1")
    assert entry == {"counter": 0, "max_attempts": 1}


def test_existing_entry_returned_untouched() -> None:
    """An existing entry is returned as-is, never reset or re-capped."""
    existing: dict[str, Any] = {"counter": 2, "max_attempts": 5}
    raw: dict[str, Any] = {
        "action_types": {"send_invoice": {"max_attempts": 1}},
        AUTHORIZATION_BOUND_KEY: {"send_invoice": {"auth-1": existing}},
    }
    assert ensure_authorization_entry(raw, "send_invoice", "auth-1") is existing
    assert existing == {"counter": 2, "max_attempts": 5}


def test_non_dict_existing_entry_is_replaced_with_fresh_entry() -> None:
    """A stored entry that is not an object is replaced, not returned.

    Pins current behaviour: `entries.get` only returns dict entries, so a
    stray non-dict value falls through to creating a fresh entry.
    """
    raw: dict[str, Any] = {
        AUTHORIZATION_BOUND_KEY: {"send_invoice": {"auth-1": "stale"}},
    }
    entry = ensure_authorization_entry(raw, "send_invoice", "auth-1")
    assert entry == {"counter": 0, "max_attempts": FALLBACK_MAX_ATTEMPTS}
    assert raw[AUTHORIZATION_BOUND_KEY]["send_invoice"]["auth-1"] is entry


def test_sibling_entries_are_left_alone() -> None:
    """Ensuring one authorization leaves other types and ids untouched."""
    other: dict[str, Any] = {"counter": 1, "max_attempts": 4}
    raw: dict[str, Any] = {
        "action_types": {"send_invoice": {"max_attempts": 5}},
        AUTHORIZATION_BOUND_KEY: {
            "send_invoice": {"auth-1": other},
            "deploy": {"auth-9": {"counter": 0, "max_attempts": 2}},
        },
    }
    entry = ensure_authorization_entry(raw, "send_invoice", "auth-2")
    assert entry == {"counter": 0, "max_attempts": 5}
    assert raw[AUTHORIZATION_BOUND_KEY]["send_invoice"]["auth-1"] is other
    assert raw[AUTHORIZATION_BOUND_KEY]["deploy"] == {"auth-9": {"counter": 0, "max_attempts": 2}}


def test_absent_registry_returns_empty_dict(tmp_path: Path) -> None:
    """A missing registry file is an empty registry, not an error."""
    assert load_budgets(tmp_path / "budgets.json") == {}


@pytest.mark.parametrize("raw", [[1, 2], "budgets", 3, True, None])
def test_non_object_json_is_refused(tmp_path: Path, raw: Any) -> None:
    """A registry that is not a JSON object is refused (line 162)."""
    path = tmp_path / "budgets.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(BudgetConfigError, match="expected a JSON object"):
        load_budgets(path)


@pytest.mark.parametrize("bad", ["send_invoice", ["send_invoice"], 3])
def test_non_object_action_types_is_refused(tmp_path: Path, bad: Any) -> None:
    """An `action_types` section that is not an object is refused (line 165)."""
    path = tmp_path / "budgets.json"
    path.write_text(json.dumps({"action_types": bad}), encoding="utf-8")
    with pytest.raises(BudgetConfigError, match="'action_types' must be an object"):
        load_budgets(path)


def test_valid_registry_returns_raw(tmp_path: Path) -> None:
    """A well-formed registry loads unchanged."""
    raw = {
        "action_types": {"send_invoice": {"max_attempts": 3}},
        "default_max_attempts": 2,
    }
    path = tmp_path / "budgets.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert load_budgets(path) == raw


def test_empty_object_registry_is_accepted(tmp_path: Path) -> None:
    """An empty object is a valid, empty registry."""
    path = tmp_path / "budgets.json"
    path.write_text("{}", encoding="utf-8")
    assert load_budgets(path) == {}
