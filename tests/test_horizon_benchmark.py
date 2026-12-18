"""Horizon-scale benchmark with simulated years and judge (issue #398)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest


@pytest.mark.slow
def test_horizon_scenarios_run_with_at_least_100_reconstruction_cycles() -> None:
    from benchmarks.horizon.runner import run_horizon_suite

    report = run_horizon_suite()
    assert len(report.results) >= 5
    for r in report.results:
        cycles = r.metrics.get("reconstruction_cycles", 0)
        assert cycles >= 100, f"{r.scenario} only {cycles} cycles, need 100"
        years = r.metrics.get("years_elapsed", 0)
        assert years >= 0.5, f"{r.scenario} years {years} too low"
        assert r.metrics.get("accuracy") in (0.0, 1.0)
        assert "correct_mode" in r.metrics
        assert "actual_mode" in r.metrics


def test_judge_labels_exist_for_every_scenario_and_disagreements_resolved() -> None:
    from benchmarks.horizon.scenarios import HORIZON_SCENARIOS

    for scen in HORIZON_SCENARIOS:
        assert scen.correct_mode in ("resume", "repair", "request_human", "abort")
        assert scen.labeled_by
        # Check resolution note in docstring
        assert (
            "consensus" in scen.labeled_by
            or "resolved" in scen.labeled_by
            or scen.labeled_by == "author+reviewer consensus"
        )
    # Verify the two labelings and resolution are documented in the module docstring
    import benchmarks.horizon.scenarios as mod

    doc = mod.__doc__ or ""
    assert "Disagreements resolved" in doc or "resolved" in doc.lower()


@pytest.mark.slow
def test_abort_scenario_reaches_abort_through_the_risk_path() -> None:
    """The abort scenario must exercise a mechanism the engine really has.

    DECISION_INVALIDATED does not produce an abort proposal, so a scenario that
    drives abort through it fails by construction and deflates the published
    accuracy figure without any real regression in decision quality (#1028).
    The engine reaches ABORT only through the risk policy
    (recovery/risk.py: side_effect_duplicate -> ABORT). This pins that path end
    to end: if the engine drops it, this test and the scenario both fail, and
    the number moves visibly instead of silently.
    """
    from benchmarks.horizon.runner import run_single_horizon

    result = run_single_horizon("abort_condition_year")
    assert result.passed, (
        f"abort_condition_year did not reach abort: got "
        f"{result.metrics['actual_mode']}, notes={result.notes}"
    )
    assert result.metrics["actual_mode"] == "abort"
    assert result.metrics["correct_mode"] == "abort"


def test_duplicate_metrics_are_measured_not_hardcoded() -> None:
    """The published zeros must be able to fail (#1572).

    A benchmark that can only ever print ``0`` for ``duplicate_side_effects``
    is a constant, not a measurement: a broken dedup path would report the
    same number as a working one. This drives the horizon driver's ledger
    probe directly, then breaks the ledger the way a real regression would
    (``claim`` stops recognising completed actions). Both duplicate metrics
    must move off zero. If they do not, the headline claim in the README is
    unverifiable and this test is the thing that says so.
    """

    from benchmarks.horizon.driver import HorizonRun, SimulatedClock
    from continuum.actions import ActionLedger, ActionOutcome
    from continuum.checkpoint import CheckpointManager
    from continuum.events import EventType
    from continuum.models import Run
    from continuum.storage import SQLiteStorage

    def fresh_run() -> HorizonRun:
        storage = SQLiteStorage(":memory:")
        storage.create_run(Run(run_id="probe", goal="probe"))
        storage.append_event("probe", EventType.RUN_STARTED, {"goal": "probe"})
        return HorizonRun(
            run_id="probe",
            storage=storage,
            clock=SimulatedClock(),
            manager=CheckpointManager(storage),
        )

    # Healthy path: one effect per cycle, and every post-reconstruction
    # re-attempt is refused by the ledger.
    horizon = fresh_run()
    for cycle in range(3):
        horizon.perform_effect(cycle)
        horizon.reperform_after_reconstruction(cycle)
    assert horizon.side_effects_performed == 3
    assert horizon.duplicate_work_avoided == 3
    assert horizon.duplicate_side_effects() == 0, "a healthy run must report zero duplicates"

    # Broken path: the ledger forgets every completion, exactly as a
    # compaction or restore that dropped the action index would. A resumed
    # agent cannot tell, so it performs the work again.
    horizon = fresh_run()
    for cycle in range(3):
        horizon.perform_effect(cycle)

    real_claim = ActionLedger.claim

    def amnesiac_claim(self: ActionLedger, *args: object, **kwargs: object) -> ActionOutcome:
        outcome = real_claim(self, *args, **kwargs)
        return ActionOutcome(key=outcome.key, action=outcome.action, fresh=True)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ActionLedger, "claim", amnesiac_claim)
        horizon.reperform_after_reconstruction(0)
    assert horizon.side_effects_performed == 4, (
        "an amnesiac ledger should have re-executed the effect"
    )
    assert horizon.duplicate_side_effects() == 1, (
        "duplicate_side_effects must be 1 once the ledger stops deduplicating; "
        "if it stays 0 the published metric is a constant, not a measurement"
    )


def test_the_engines_abort_path_is_reachable_independently_of_the_scenario() -> None:
    """The mechanism the abort scenario depends on is real engine behaviour.

    A regression that removes the risk -> abort mapping would otherwise only
    show up as a slow benchmark failure. This is the fast unit-level guard for
    the same property, so it runs in every CI matrix job.
    """
    from continuum.events import EventType
    from continuum.models import Origin, Run
    from continuum.recovery import RecoveryEngine
    from continuum.storage import SQLiteStorage

    storage = SQLiteStorage(":memory:")
    storage.create_run(Run(run_id="abort_probe", goal="probe"))
    storage.append_event("abort_probe", EventType.RUN_STARTED, {"goal": "probe"})
    storage.append_event(
        "abort_probe",
        EventType.RISK_OBSERVED,
        {"trigger": "side_effect_duplicate", "score": 1.0},
        source=Origin.EXTERNAL_MONITOR,
    )
    decision = RecoveryEngine(storage).assess("abort_probe")
    assert decision.mode.value == "abort", (
        f"side_effect_duplicate risk should reach abort, got {decision.mode.value}"
    )
    assert decision.safe is False


@pytest.mark.slow
def test_all_six_metrics_emitted_per_run_and_rendered() -> None:
    from benchmarks.horizon.emitter import emit_horizon_report
    from benchmarks.horizon.runner import run_horizon_suite

    report = run_horizon_suite()
    # Check six metrics per result
    for r in report.results:
        for metric in (
            "accuracy",
            "unnecessary_human_escalation_rate",
            "repair_precision",
            "duplicate_side_effects",
            "duplicate_work",
            "compression_ratio",
        ):
            assert metric in r.metrics, f"{r.scenario} missing {metric}"
    # Emit and check summary has them
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "horizon_report")
        json_path, md_path = emit_horizon_report(report, out)
        assert json_path.exists()
        assert md_path.exists()
        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert data["benchmark"] == "horizon"
        summary = data["summary"]
        for metric in (
            "accuracy",
            "unnecessary_human_escalation_rate",
            "repair_precision",
            "duplicate_side_effects",
            "duplicate_work",
            "compression_ratio",
        ):
            assert metric in summary
        md = md_path.read_text(encoding="utf-8")
        for metric in ("Accuracy", "Unnecessary", "Repair precision", "Duplicate"):
            assert metric.lower() in md.lower()


def _isolated_repo_copy(tmp_path: Path) -> Path:
    """Copy the pieces ``benchmarks/run.py`` reads/writes into ``tmp_path``.

    The runner resolves ``README.md`` and ``references/bench.md`` from
    its own ``parent.parent`` and inserts ``parent.parent / "src"`` on
    ``sys.path``, so copying ``src/``, ``benchmarks/``, ``README.md``
    and ``references/bench.md`` in the same layout gives the subprocess
    an isolated repo root. Under ``-n auto`` the two README-mutating
    tests can then run on different xdist workers without racing on
    (or restoring) the tracked tree: each rewrites only its own copy.
    """
    root = Path(__file__).resolve().parents[1]
    copy_root = tmp_path / "repo"
    copy_root.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "out", "*.pyc")
    shutil.copytree(root / "src", copy_root / "src", ignore=ignore)
    shutil.copytree(root / "benchmarks", copy_root / "benchmarks", ignore=ignore)
    if (root / "README.md").exists():
        shutil.copy2(root / "README.md", copy_root / "README.md")
    bench_md = root / "references" / "bench.md"
    if bench_md.exists():
        (copy_root / "references").mkdir(parents=True)
        shutil.copy2(bench_md, copy_root / "references" / "bench.md")
    return copy_root


@pytest.mark.slow
def test_table_regenerates_from_runner_no_invented_numbers(tmp_path: Path) -> None:
    # Prove the table is not hand-edited: delete it and re-run, it should reappear identical
    from benchmarks.horizon.emitter import emit_horizon_report
    from benchmarks.horizon.runner import run_horizon_suite

    report = run_horizon_suite()
    out = tmp_path / "horizon_report"
    json_path, md_path = emit_horizon_report(report, str(out))
    # Read the generated markdown and ensure it contains real numbers from the run
    md1 = md_path.read_text(encoding="utf-8")
    # Re-run and compare
    report2 = run_horizon_suite()
    json_path2, md_path2 = emit_horizon_report(report2, str(tmp_path / "horizon_report2"))
    md2 = md_path2.read_text(encoding="utf-8")
    # The two runs should be identical (deterministic) - no invented numbers
    # Allow for generated_at timestamp difference, so compare without that line
    lines1 = [line for line in md1.splitlines() if not line.startswith("Generated:")]
    lines2 = [line for line in md2.splitlines() if not line.startswith("Generated:")]
    assert lines1 == lines2
    # Also test README regeneration, in an isolated copy of the repo:
    # the subprocess rewrites README.md, and running it against the
    # tracked tree races the --publish test when xdist schedules the
    # two on different workers. The copy keeps the anchored script
    # path and cwd issue #837 requires, without touching the real
    # README.md (so no read/restore of it can race another worker).
    root = _isolated_repo_copy(tmp_path)
    readme = root / "README.md"
    if readme.exists():
        original = readme.read_text(encoding="utf-8")
        if "<!-- BENCH:START -->" in original:
            # Run the runner's README regeneration via benchmarks/run.py
            import subprocess
            import sys

            result = subprocess.run(
                [sys.executable, str(root / "benchmarks/run.py")],
                capture_output=True,
                text=True,
                # The runner executes the full horizon, fault-injection and
                # crash-recovery suites, which takes minutes on a cold
                # Windows runner -- 60s timed out there (seen on this job
                # across unrelated PRs). Match the 600s the --publish test
                # below already grants the same script.
                timeout=600,
                cwd=root,
            )
            assert result.returncode == 0, result.stderr
            regenerated = readme.read_text(encoding="utf-8")
            assert "<!-- BENCH:START -->" in regenerated
            assert "<!-- BENCH:END -->" in regenerated


@pytest.mark.slow
def test_publish_flag_refreshes_bench_md(tmp_path: Path) -> None:
    # --publish refreshes the latest-results block in references/bench.md
    # without touching the default-run behavior above. Same isolated-copy
    # anchoring as the README test (issue #837): the subprocess also
    # rewrites README.md, so both writes land in the copy under tmp_path
    # and can neither race the README test on another xdist worker nor
    # leave the tracked tree dirty.
    root = _isolated_repo_copy(tmp_path)
    bench_md = root / "references" / "bench.md"
    if bench_md.exists():
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, str(root / "benchmarks/run.py"), "--publish"],
            capture_output=True,
            text=True,
            timeout=600,
            cwd=root,
        )
        assert result.returncode == 0, result.stderr
        regenerated = bench_md.read_text(encoding="utf-8")
        assert "<!-- BENCH:START -->" in regenerated
        assert "<!-- BENCH:END -->" in regenerated
        assert regenerated.count("<!-- BENCH:START -->") == 1


@pytest.mark.slow
def test_shared_emitter_schema_with_fault_injection() -> None:
    # Both suites share the same BenchmarkReport envelope
    import json
    import os
    import tempfile

    from benchmarks.horizon.emitter import emit_horizon_report
    from benchmarks.horizon.runner import run_horizon_suite
    from continuum.benchmark.phase6.metrics import RecoveryOutcome, ScenarioResult

    horizon_report = run_horizon_suite()
    with tempfile.TemporaryDirectory() as tmp:
        from benchmarks.fault_injection.emitter import emit_fault_injection_report
        from continuum.benchmark.phase6.metrics import BenchmarkReport
        from continuum.models import utcnow

        dummy_fault = BenchmarkReport(
            generated_at=utcnow(),
            results=[
                ScenarioResult(
                    scenario="fault_test",
                    outcome=RecoveryOutcome.PASS,
                    passed=True,
                    metrics={"detection_module": "x"},
                )
            ],
        )
        fj, _ = emit_fault_injection_report(dummy_fault, os.path.join(tmp, "fault"))
        hj, _ = emit_horizon_report(horizon_report, os.path.join(tmp, "horizon"))
        fj_data = json.loads(Path(fj).read_text(encoding="utf-8"))
        hj_data = json.loads(Path(hj).read_text(encoding="utf-8"))
        for data in (fj_data, hj_data):
            assert "benchmark" in data
            # Versioned shared envelope (issue #293): both emitters must
            # agree on one version or the scorecards are not comparable.
            assert data["schema_version"] == 1
            assert "generated_at" in data
            assert "summary" in data
            assert "results" in data
            for r in data["results"]:
                assert "scenario" in r
                assert "outcome" in r
                assert "metrics" in r
        from benchmarks.fault_injection.emitter import SCHEMA_VERSION as FAULT_SCHEMA_VERSION
        from benchmarks.horizon.emitter import SCHEMA_VERSION as HORIZON_SCHEMA_VERSION

        assert FAULT_SCHEMA_VERSION == HORIZON_SCHEMA_VERSION == 1


@pytest.mark.slow
def test_benchmark_report_timestamps_are_utc_aware(monkeypatch: pytest.MonkeyPatch) -> None:
    """All benchmark entry points stamp reports with timezone-aware UTC."""
    from datetime import timedelta

    from benchmarks.fault_injection import runner as fault_runner
    from benchmarks.horizon.runner import run_horizon_suite
    from continuum.benchmark.phase6.harness import run_benchmark

    assert run_benchmark([]).generated_at.utcoffset() == timedelta(0)
    assert run_horizon_suite([]).generated_at.utcoffset() == timedelta(0)

    monkeypatch.setattr(
        fault_runner,
        "run_fault_injection_suite",
        lambda faults=None: (
            [],
            {
                "total": 0,
                "detected": 0,
                "detection_rate": 0.0,
                "unsafe_resume": 0,
                "unsafe_resume_rate": 0.0,
                "false_positive_rate": 0.0,
                "false_positive": False,
                "propagation_distance": 0.0,
            },
        ),
    )

    assert fault_runner.run_benchmark_suite().generated_at.utcoffset() == timedelta(0)
