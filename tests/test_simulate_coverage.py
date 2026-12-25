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

from pathlib import Path

import pytest

from continuum.actions import ActionLedger
from continuum.checkpoint import CheckpointManager
from continuum.environment import StaticProvider, capture
from continuum.events import EventType, Origin
from continuum.models import (
    EnvironmentSnapshot,
    EnvResource,
    RecoveryMode,
    Run,
)
from continuum.recovery.planner import RepairKind, RepairPlan, RepairStep
from continuum.recovery.simulate import (
    _copy_environment_with_overrides,
    _parse_step,
    parse_repair_plan,
    simulate_recovery,
)
from continuum.storage import SQLiteStorage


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


# --- simulate_recovery step arms (#2224) ----------------------------------- #


def _seed_action_run(db: str) -> str:
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_act", goal="Send invoice cleanly"))
        ActionLedger(store, "run_act").claim(
            "send_invoice", {"invoice": "INV-1"}, key="invoice:INV-1"
        )
    return db


def test_reconcile_action_for_a_missing_key_is_not_applied(tmp_path: Path) -> None:
    db = _seed_action_run(str(tmp_path / "sim_missing.db"))
    with SQLiteStorage(db) as store:
        plan = RepairPlan(
            steps=[RepairStep(kind=RepairKind.RECONCILE_ACTION, target="missing-key")]
        )
        outcome = simulate_recovery(store, "run_act", plan=plan)

    result = outcome.step_results[0]
    assert result.applied is False
    assert result.detail == "action 'missing-key' not found in ledger"


def test_human_review_reconciles_the_claimed_action(tmp_path: Path) -> None:
    db = _seed_action_run(str(tmp_path / "sim_review.db"))
    with SQLiteStorage(db) as store:
        plan = RepairPlan(steps=[RepairStep(kind=RepairKind.HUMAN_REVIEW, target="invoice:INV-1")])
        outcome = simulate_recovery(store, "run_act", plan=plan)

    result = outcome.step_results[0]
    assert result.applied is True
    assert result.events_added == ("REVIEW_CONFIRMED",)
    assert result.detail == "simulated human review confirmation"


def test_replan_excluding_a_risky_step_drops_the_abort(tmp_path: Path) -> None:
    """Excluding the repeating step removes the risk that forced ABORT."""
    db = str(tmp_path / "sim_risk.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_risk", goal="Looping agent"))
        store.append_event(
            "run_risk",
            EventType.PLAN_UPSERT,
            {
                "plan_id": "p1",
                "units": [
                    {
                        "id": "step_bad",
                        "title": "bad loop",
                        "status": "pending",
                        "depends_on": [],
                    },
                    {
                        "id": "step_good",
                        "title": "safe path",
                        "status": "pending",
                        "depends_on": [],
                    },
                ],
            },
        )
        store.append_event(
            "run_risk",
            EventType.RISK_OBSERVED,
            {"trigger": "token_runaway", "score": 0.9, "repeating_step": "step_bad"},
            source=Origin.EXTERNAL_MONITOR,
        )
        CheckpointManager(store).checkpoint("run_risk", reason="cp1")

        control = simulate_recovery(store, "run_risk", plan=RepairPlan(steps=[]))
        assert control.post_mode is RecoveryMode.ABORT

        plan = RepairPlan(steps=[RepairStep(kind=RepairKind.REPLAN_EXCLUDING, target="step_bad")])
        outcome = simulate_recovery(store, "run_risk", plan=plan)
    assert outcome.post_mode is not RecoveryMode.ABORT


def test_replan_excluding_an_absent_step_adds_a_replanned_unit(tmp_path: Path) -> None:
    db = str(tmp_path / "sim_replan.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_replan", goal="Exercise replan"))
        store.append_event(
            "run_replan",
            EventType.PLAN_UPSERT,
            {
                "plan_id": "p1",
                "units": [
                    {
                        "id": "step_bad",
                        "title": "bad loop",
                        "status": "pending",
                        "depends_on": [],
                    },
                    {
                        "id": "step_good",
                        "title": "safe path",
                        "status": "pending",
                        "depends_on": [],
                    },
                ],
            },
        )
        CheckpointManager(store).checkpoint("run_replan", reason="cp1")
        plan = RepairPlan(
            steps=[RepairStep(kind=RepairKind.REPLAN_EXCLUDING, target="step_missing")]
        )
        outcome = simulate_recovery(store, "run_replan", plan=plan)

    assert "replanned_step" in {p.step_id for p in outcome.simulated_state.plan}


def test_revalidated_dependency_uses_the_simulated_environment(tmp_path: Path) -> None:
    """The post-repair assess runs against the simulated env, not None."""
    db = str(tmp_path / "sim_postenv.db")
    env_v1 = capture(
        "run_dep", StaticProvider({"pandas": EnvResource(name="pandas", version="2.0")})
    )
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_dep", goal="Analyze dataset"))
        store.append_event(
            "run_dep",
            EventType.DEPENDENCY_DECLARED,
            {"resource": "pandas", "version": "2.0"},
        )
        CheckpointManager(store).checkpoint("run_dep", environment=env_v1, reason="baseline")
        plan = RepairPlan(
            steps=[RepairStep(kind=RepairKind.REVALIDATE_DEPENDENCY, target="pandas")]
        )
        outcome = simulate_recovery(
            store,
            "run_dep",
            plan=plan,
            plan_overrides={"dependency_versions": {"pandas": "2.2"}},
            current_environment=None,
        )

    entries = outcome.post_decision.validation.report.statuses
    dep = next(
        e
        for e in entries
        if e.component.value == "external_dependency" and e.component_id == "pandas"
    )
    assert dep.status.value == "valid"
    assert dep.detail == "verified unchanged"


def test_estimated_progress_carries_the_declared_total(tmp_path: Path) -> None:
    db = str(tmp_path / "sim_total.db")
    with SQLiteStorage(db) as store:
        store.create_run(Run(run_id="run_tot", goal="Three steps"))
        store.append_event("run_tot", EventType.RUN_STARTED, {"goal": "Three steps", "total": 3})
        outcome = simulate_recovery(store, "run_tot", plan=RepairPlan(steps=[]))

    assert outcome.estimated_progress["total"] == 3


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


def test_clone_run_to_sandbox_skips_failing_checkpoint_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing checkpoint copy during sandbox cloning is skipped, not fatal."""
    db = str(tmp_path / "sim_cp_fail.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_cp_fail", goal="Survive bad checkpoint copy"))
        CheckpointManager(store).checkpoint("run_cp_fail", reason="cp_bad")
        CheckpointManager(store).checkpoint("run_cp_fail", reason="cp_good")

        orig_put_checkpoint = SQLiteStorage.put_checkpoint
        failed_reasons: list[str] = []
        copied_reasons: list[str | None] = []

        def flaky_put_checkpoint(self: SQLiteStorage, checkpoint: object) -> object:
            reason = getattr(checkpoint, "reason", None)
            if reason == "cp_bad":
                failed_reasons.append("cp_bad")
                raise RuntimeError("simulated checkpoint copy failure")
            result = orig_put_checkpoint(self, checkpoint)  # type: ignore[arg-type]
            copied_reasons.append(reason)
            return result

        monkeypatch.setattr(SQLiteStorage, "put_checkpoint", flaky_put_checkpoint)
        outcome = simulate_recovery(store, "run_cp_fail", plan=RepairPlan(steps=[]))

    assert failed_reasons == ["cp_bad"]
    assert "cp_good" in copied_reasons
    assert outcome.run_id == "run_cp_fail"
    assert outcome.step_results == ()
