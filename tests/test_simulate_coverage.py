"""Pin the repair-step parser's arms in ``simulate.py`` (#2253).

``_parse_step`` turns one decoded JSON entry into a ``RepairStep`` through
five shapes: an already-built step passes through, a ``"kind:target"`` string
splits into kind and target, a mapping with ``kind``/``target`` carries the
full optional fields, and a mapping with an ``action`` string falls back to
the same split. Anything else is refused with a ``ValueError`` naming the
entry, and an unknown repair kind is refused by the enum itself.

``_copy_environment_with_overrides`` (#2326) rebuilds a checkpoint
environment from a base snapshot, updating only the revalidated
dependencies: an explicit version wins, then the target environment's
resource, then the base version; a dependency found nowhere is left out.
"""

from __future__ import annotations

import pytest

from continuum.models import EnvironmentSnapshot, EnvResource
from continuum.recovery.planner import RepairKind, RepairPlan, RepairStep
from continuum.recovery.simulate import (
    _copy_environment_with_overrides,
    _parse_step,
    parse_repair_plan,
)


def test_a_repair_step_passes_through_unchanged() -> None:
    step = RepairStep(kind=RepairKind.HUMAN_REVIEW, target="goal")
    assert _parse_step(step) is step


def test_a_kind_target_string_splits_into_a_step() -> None:
    step = _parse_step("reconcile_action:act_1")
    assert step.kind is RepairKind.RECONCILE_ACTION
    assert step.target == "act_1"


def test_a_string_without_a_colon_is_refused() -> None:
    with pytest.raises(ValueError, match="expected '<repair_kind>:<target>'"):
        _parse_step("reconcile_action")


def test_a_string_with_an_unknown_kind_is_refused() -> None:
    with pytest.raises(ValueError):
        _parse_step("not_a_repair:act_1")


def test_a_kind_target_mapping_carries_the_optional_fields() -> None:
    step = _parse_step(
        {
            "kind": "renew_approval",
            "target": "plan_1",
            "reason": "expired",
            "blocking": False,
            "requires_human": True,
            "scope": "pandas",
        }
    )
    assert step.kind is RepairKind.RENEW_APPROVAL
    assert step.target == "plan_1"
    assert step.reason == "expired"
    assert step.blocking is False
    assert step.requires_human is True
    assert step.scope == "pandas"


def test_an_action_mapping_falls_back_to_the_kind_target_split() -> None:
    step = _parse_step(
        {"action": "revalidate_dependency:pandas", "reason": "moved", "requires_human": False}
    )
    assert step.kind is RepairKind.REVALIDATE_DEPENDENCY
    assert step.target == "pandas"
    assert step.reason == "moved"
    assert step.requires_human is False


def test_a_mapping_with_neither_kind_nor_a_kind_target_action_is_refused() -> None:
    with pytest.raises(ValueError, match="invalid repair step entry"):
        _parse_step({"action": "no colon here", "other": True})


def test_a_non_string_non_mapping_entry_is_refused() -> None:
    with pytest.raises(ValueError, match="invalid repair step entry"):
        _parse_step(42)


def _env(*resources: EnvResource) -> EnvironmentSnapshot:
    return EnvironmentSnapshot(run_id="run_1", resources={r.name: r for r in resources})


def test_no_environment_at_all_returns_none() -> None:
    assert _copy_environment_with_overrides("run_1", None, None, {"pandas"}, {}) is None


def test_an_explicit_version_overrides_the_base() -> None:
    base = _env(EnvResource(name="pandas", version="1.0"))
    result = _copy_environment_with_overrides("run_1", base, None, {"pandas"}, {"pandas": "2.0"})
    assert result is not None
    assert result.resources["pandas"].version == "2.0"


def test_a_non_string_version_is_stringified() -> None:
    base = _env(EnvResource(name="pandas", version="1.0"))
    result = _copy_environment_with_overrides("run_1", base, None, {"pandas"}, {"pandas": 3})
    assert result is not None
    assert result.resources["pandas"].version == "3"


def test_an_explicit_version_beats_the_target_environment() -> None:
    base = _env(EnvResource(name="pandas", version="1.0"))
    target = _env(EnvResource(name="pandas", version="2.0"))
    result = _copy_environment_with_overrides("run_1", base, target, {"pandas"}, {"pandas": "3.0"})
    assert result is not None
    assert result.resources["pandas"].version == "3.0"


def test_a_missing_version_falls_back_to_the_target_environment() -> None:
    base = _env(EnvResource(name="pandas", version="1.0"))
    target = _env(EnvResource(name="pandas", kind="value", version="2.0", checksum="abc"))
    result = _copy_environment_with_overrides("run_1", base, target, {"pandas"}, {})
    assert result is not None
    assert result.resources["pandas"] == target.resources["pandas"]


def test_a_missing_version_keeps_the_base_version() -> None:
    base = _env(EnvResource(name="pandas", kind="value", version="1.0", checksum="abc"))
    result = _copy_environment_with_overrides("run_1", base, None, {"pandas"}, {})
    assert result is not None
    assert result.resources["pandas"] == EnvResource(name="pandas", version="1.0")


def test_a_target_without_the_dep_still_keeps_the_base_version() -> None:
    base = _env(EnvResource(name="pandas", version="1.0"))
    target = _env(EnvResource(name="numpy", version="2.0"))
    result = _copy_environment_with_overrides("run_1", base, target, {"pandas"}, {})
    assert result is not None
    assert result.resources["pandas"].version == "1.0"


def test_a_dep_found_nowhere_is_left_out() -> None:
    base = _env(EnvResource(name="pandas", version="1.0"))
    target = _env(EnvResource(name="numpy", version="2.0"))
    result = _copy_environment_with_overrides("run_1", base, target, {"scipy"}, {})
    assert result is not None
    assert result.run_id == "run_1"
    assert "scipy" not in result.resources
    assert "numpy" not in result.resources
    assert result.resources["pandas"].version == "1.0"


def test_an_empty_revalidation_set_copies_the_base_environment() -> None:
    base = _env(EnvResource(name="pandas", version="1.0"))
    result = _copy_environment_with_overrides("run_1", base, None, set(), {})
    assert result is not None
    assert result.run_id == "run_1"
    assert result.resources["pandas"].version == "1.0"


def test_a_missing_base_starts_from_the_target_environment() -> None:
    target = _env(EnvResource(name="pandas", version="2.0"))
    result = _copy_environment_with_overrides("run_1", None, target, {"pandas"}, {})
    assert result is not None
    assert result.resources["pandas"] == target.resources["pandas"]


# --- parse_repair_plan shapes (#2225) -------------------------------------- #


def test_parse_repair_plan_passes_an_already_built_plan_through() -> None:
    plan = RepairPlan(steps=[RepairStep(kind=RepairKind.HUMAN_REVIEW, target="goal")])
    parsed, overrides = parse_repair_plan(plan)
    assert parsed is plan
    assert overrides == {}


def test_parse_repair_plan_refuses_a_non_object_non_list() -> None:
    with pytest.raises(ValueError, match="must be a JSON object or list, got int"):
        parse_repair_plan(42)


def test_parse_repair_plan_reads_a_nested_plan_mapping() -> None:
    plan, _ = parse_repair_plan(
        {"plan": {"steps": [{"kind": "reconcile_action", "target": "act_1"}]}}
    )
    assert len(plan.steps) == 1
    assert plan.steps[0].kind is RepairKind.RECONCILE_ACTION
    assert plan.steps[0].target == "act_1"


def test_parse_repair_plan_reads_a_nested_plan_list() -> None:
    plan, _ = parse_repair_plan({"plan": ["reconcile_action:act_1"]})
    assert len(plan.steps) == 1
    assert plan.steps[0].kind is RepairKind.RECONCILE_ACTION
    assert plan.steps[0].target == "act_1"


def test_parse_repair_plan_refuses_a_nested_plan_of_the_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"plan\['plan'\] must be a list or object with 'steps'"):
        parse_repair_plan({"plan": "junk"})


def test_parse_repair_plan_refuses_a_mapping_without_any_plan_key() -> None:
    with pytest.raises(ValueError, match="must contain 'steps', 'plan', or 'repairs'"):
        parse_repair_plan({})


def test_parse_repair_plan_refuses_non_list_steps() -> None:
    with pytest.raises(ValueError, match="repair steps must be a list"):
        parse_repair_plan({"steps": "notalist"})


def test_parse_repair_plan_reads_the_repairs_alias() -> None:
    plan, overrides = parse_repair_plan(
        {
            "repairs": ["reconcile_action:act_1", "revalidate_dependency:pandas"],
            "dependency_versions": {"pandas": "2.2"},
        }
    )
    assert len(plan.steps) == 2
    assert plan.steps[1].kind is RepairKind.REVALIDATE_DEPENDENCY
    assert overrides["dependency_versions"] == {"pandas": "2.2"}
