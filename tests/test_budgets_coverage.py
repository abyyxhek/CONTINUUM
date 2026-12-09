"""Targeted coverage tests for continuum.budgets.load_budgets (issue #2338)."""

from __future__ import annotations

from pathlib import Path

import pytest

from continuum.budgets import BudgetConfigError, load_budgets


def test_load_budgets_rejects_non_object_json_root(tmp_path: Path) -> None:
    cfg = tmp_path / "budgets.json"
    cfg.write_text('["not", "an", "object"]', encoding="utf-8")

    with pytest.raises(BudgetConfigError, match="expected a JSON object"):
        load_budgets(cfg)


def test_load_budgets_rejects_non_object_action_types(tmp_path: Path) -> None:
    cfg = tmp_path / "budgets.json"
    cfg.write_text('{"action_types": ["bad"]}', encoding="utf-8")

    with pytest.raises(BudgetConfigError, match="'action_types' must be an object"):
        load_budgets(cfg)
