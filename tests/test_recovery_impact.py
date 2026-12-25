"""Tests for DependencyGraph.impacted_by transitivity in recovery/impact.py (#2533)."""

from __future__ import annotations

from continuum.models import Decision, Evidence, Finding, Goal, SemanticState
from continuum.recovery.impact import DependencyGraph


def _build_state() -> SemanticState:
    return SemanticState(
        run_id="run_impact",
        goal=Goal(description="Assess dependency impact"),
        evidence=[
            Evidence(evidence_id="ev_ds", summary="from broken dataset", source="dataset"),
            Evidence(evidence_id="ev_other", summary="from intact api", source="other_api"),
            Evidence(evidence_id="ev_inline", summary="no external source", source=None),
        ],
        findings=[
            # Put f_leaf ahead of f_mid so fixed-point iteration must run multiple passes.
            Finding(finding_id="f_leaf", claim="leaf depends on mid", evidence=["f_mid"]),
            Finding(finding_id="f_mid", claim="mid depends on direct", evidence=["f_direct"]),
            Finding(finding_id="f_direct", claim="direct cites broken ev", evidence=["ev_ds"]),
            Finding(finding_id="f_clean", claim="clean finding", evidence=["ev_other"]),
        ],
        decisions=[
            Decision(decision_id="d_ev", decision="use ev_ds", evidence=["ev_ds"]),
            Decision(decision_id="d_transitive", decision="use f_leaf", evidence=["f_leaf"]),
            Decision(
                decision_id="d_clean",
                decision="use clean items",
                evidence=["ev_other", "f_clean"],
            ),
        ],
    )


def test_impacted_by_propagates_transitively_across_findings_and_decisions() -> None:
    graph = DependencyGraph(_build_state())

    impacted = graph.impacted_by(["dataset"])

    assert impacted.empty is False
    assert impacted.resources == frozenset({"dataset"})
    assert impacted.evidence == frozenset({"ev_ds"})
    assert impacted.findings == frozenset({"f_direct", "f_mid", "f_leaf"})
    assert impacted.decisions == frozenset({"d_ev", "d_transitive"})
    assert impacted.all_items == frozenset(
        {"ev_ds", "f_direct", "f_mid", "f_leaf", "d_ev", "d_transitive"}
    )


def test_impacted_set_empty_when_only_unrelated_evidence_exists() -> None:
    graph = DependencyGraph(_build_state())

    missing_resource = graph.impacted_by(["unreferenced_resource"])
    assert missing_resource.empty is True
    assert missing_resource.evidence == frozenset()
    assert missing_resource.findings == frozenset()
    assert missing_resource.decisions == frozenset()
    assert missing_resource.all_items == frozenset()

    empty_scope = graph.impacted_by([])
    assert empty_scope.empty is True
    assert empty_scope.all_items == frozenset()
