"""Curate resume context by provenance, not recency (issue #742).

The briefing used to render the newest agent-authored summary verbatim.
``docs/research/long_horizon_gaps.md`` names the failure mode: self-
conditioning. An error-laden summary from an abandoned attempt is the
*most recent* context by construction, and rehydrating it verbatim biases
every future session toward repeating the failed path.

CONTINUUM already holds the trustworthy half of the same information: the
sealed recovery contract (what is safe, what is invalidated), the validated
semantic state (verified evidence and findings), system-derived attempt
lessons (#313, from decisions and ledgers, never from an LLM), and bounded
trajectory reports (#393). This module decides what a new session should
rehydrate, deterministically and conservatively:

* **Provenance is explicit.** Every section is labeled ``verified``,
  ``system`` or ``agent`` - the briefing says where each fact came from,
  and agent material is always visually marked as self-authored.
* **Cautious ordering.** Verified and system-derived sections come before
  any agent-authored material, so the strongest evidence frames the
  session.
* **Quarantine, not deletion.** Stale or contradicted evidence and
  invalidated findings are listed with a reason under a quarantine header
  instead of disappearing - the resumed agent must know what NOT to trust.
  Agent summaries whose pinned environment no longer holds are dropped
  from the rehydrated context but remain in the log, recoverable through
  the ``--raw-summary`` diagnostic path in the CLI.
* **Bounded.** Section sizes are capped; identical inputs render
  byte-identically; no LLM, no clock, no randomness. The recovery verdict
  is an input, never an output: nothing here changes a mode or a safety
  result.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from continuum.events import EventType
from continuum.models import StateStatus
from continuum.recovery.derived import is_derived_unverified

if TYPE_CHECKING:
    from continuum.recovery.engine import RecoveryDecision
    from continuum.storage.base import Storage

__all__ = ["curate_briefing", "render_curated_briefing"]

logger = logging.getLogger(__name__)

#: Caps per section. The briefing is a hook payload - it rides into every
#: new session's context, so it must stay small by construction. Same
#: spirit as the 4096-char reasoning-summary cap.
_MAX_QUARANTINE_ITEMS = 8
_MAX_AGENT_PLAN_ITEMS = 3
_MAX_AGENT_DECISIONS = 3
_MAX_AGENT_OPEN_QUESTIONS = 3
_MAX_AGENT_WORKING_SET = 5
_MAX_COMPLETED_ACTIONS = 10
_COMPLETED_VALUE_CAP = 80

#: The three provenance tiers a section can carry, most trusted first.
_PROVENANCE_VERIFIED = "verified"
_PROVENANCE_SYSTEM = "system"
_PROVENANCE_AGENT = "agent"


def _latest_agent_summary(
    storage: Storage, run_id: str, decision: RecoveryDecision
) -> tuple[dict[str, Any], bool] | None:
    """The newest REASONING_SUMMARY payload and whether its pins still hold.

    Summaries are ``Origin.EXTERNAL_AGENT`` records (#235): the agent vouches
    for their own reasoning, CONTINUUM does not. A summary recorded with
    environment ``pinning`` (issue #241) is only as good as the pins. The
    check is the decision's own validation: a pinned resource that the
    fold now reports ``conflicted`` means the summary describes a world
    that no longer exists and is not rehydrated (it stays in the log).
    Unpinned summaries carry no world to contradict, so they pass.

    Returns ``(summary, pins_hold)`` or ``None`` when the run has no summary.

    Folds the full history, not just the live tail: compaction moves the
    pre-anchor prefix (summaries included) into ``events_archive``, so a
    live-only read would miss the newest summary on a compacted run and the
    agent section would silently vanish from the briefing - exactly when the
    long-running session it exists for has run long enough to be compacted
    (issue #1128).
    """
    summaries = [
        e for e in storage.read_all_events(run_id) if e.type is EventType.REASONING_SUMMARY
    ]
    if not summaries:
        return None
    payload = dict(summaries[-1].payload)
    summary = payload.get("summary")
    if not isinstance(summary, dict):
        summary = {}
    pinning = payload.get("pinning")
    if not isinstance(pinning, dict) or not pinning:
        return summary, True
    conflicted = {
        entry.component_id
        for entry in decision.validation.report.statuses
        if getattr(entry.status, "value", "") == "conflicted" and entry.component_id
    }
    # Pinning maps resource -> pinned version/hash; the resource name is the
    # identifier the validation report uses. Any overlap means the pinned
    # world has moved under the summary.
    pins_hold = not (set(pinning) & conflicted)
    return summary, pins_hold


def _quarantine(state: Any) -> list[dict[str, str]]:
    """Stale or contradicted items the resumed agent must not trust.

    Statuses other than VALID (stale, invalidated, requires_review - the
    ``StateStatus`` vocabulary) mean the fold has already judged the item;
    the briefing surfaces that judgment rather than silently omitting the
    item, because "I remember X" from a stale source is exactly the self-
    conditioning #742 guards against.
    """
    quarantined: list[dict[str, str]] = []

    def consider(kind: str, item: Any, label: str) -> None:
        status = getattr(item, "status", None)
        if status is None or status is StateStatus.VALID:
            return
        quarantined.append(
            {
                "kind": kind,
                "id": label,
                "reason": f"status {getattr(status, 'value', str(status))} - do not rely on this",
            }
        )

    for evidence in state.evidence:
        consider("evidence", evidence, evidence.summary or evidence.evidence_id)
    for finding in state.findings:
        consider("finding", finding, finding.claim)
    return quarantined[:_MAX_QUARANTINE_ITEMS]


def _compact_value(value: Any, cap: int = _COMPLETED_VALUE_CAP) -> str:
    """Render a value on one bounded line for the completed-actions list."""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
        except Exception:
            text = str(value)
    text = " ".join(text.splitlines())
    text = "".join(ch if ch.isprintable() else " " for ch in text)
    if len(text) > cap:
        text = text[: cap - 3] + "..."
    return text


def _completed_action_lines(storage: Storage, run_id: str) -> list[str]:
    """Completed ledger actions as a bounded, deterministic list of lines.

    The semantic state drops completed work, so a fresh session that reads
    only the projection cannot see which side effects already happened and
    may repeat them through a route outside the ledger (issue #2621). Fold
    the ledger events to recover the terminal records. Only COMPLETED actions
    are listed: failed and in-flight slots are reported elsewhere (the
    recovery verdict and quarantine), so repeating them is a separate
    decision. The newest ``_MAX_COMPLETED_ACTIONS`` are shown with a count of
    the older ones omitted, so a long run cannot bloat the hook payload.
    """
    try:
        events = list(storage.read_all_events(run_id))
    except Exception:
        logger.warning("could not read action ledger events for run %s", run_id, exc_info=True)
        return []
    from continuum.actions.ledger import fold_action_events
    from continuum.models import ActionStatus

    folded = fold_action_events(events)
    rendered_keys: dict[str, str] = {}
    for event in events:
        payload = getattr(event, "payload", None)
        if not isinstance(payload, dict):
            continue
        key = payload.get("key")
        rendered = payload.get("rendered_key")
        if key and rendered:
            rendered_keys[str(key)] = str(rendered)
    completed = [
        (key, action) for key, action in folded.items() if action.status is ActionStatus.COMPLETED
    ]
    if not completed:
        return []
    completed.sort(
        key=lambda pair: (
            str(pair[1].completed_at or pair[1].created_at),
            str(pair[0]),
        )
    )
    hidden = max(len(completed) - _MAX_COMPLETED_ACTIONS, 0)
    shown = completed[len(completed) - _MAX_COMPLETED_ACTIONS :] if hidden else completed
    lines: list[str] = []
    for key, action in shown:
        rendered = rendered_keys.get(str(key))
        if rendered:
            identity = f"key={_compact_value(rendered)}"
        elif action.arguments:
            identity = f"args={_compact_value(dict(action.arguments))}"
        else:
            identity = f"key={_compact_value(str(key))}"
        if action.external_id:
            reference = _compact_value(action.external_id)
        elif action.result is not None:
            reference = _compact_value(action.result)
        else:
            reference = "-"
        lines.append(
            f"completed {_compact_value(str(action.action_type))} {identity} result={reference}"
        )
    if hidden:
        lines.append(f"... and {hidden} earlier completed action(s) not shown")
    return lines


def curate_briefing(storage: Storage, run_id: str, decision: RecoveryDecision) -> dict[str, Any]:
    """Build the curated resume context for ``run_id``. Pure and deterministic.

    Inputs are the sealed decision (contract, validated state, mode) and the
    run's own event log; nothing is written, no clock is read. The output
    carries three things the raw render never did:

    * a ``provenance`` tier on every section (``verified`` / ``system`` /
      ``agent``), most trusted first;
    * a ``quarantine`` list of stale or contradicted items with reasons;
    * a per-section ``reason`` string saying why the section is included.

    The agent summary is rehydrated only when its environment pins still
    hold; otherwise it is omitted from ``sections`` and noted in
    ``omitted`` with the reason, still recoverable from the log.
    """
    state = decision.state
    contract = decision.contract
    sections: list[dict[str, Any]] = []

    # -- verified: the sealed contract's own account ------------------------ #
    verified_lines = [f"recovery verdict: {decision.mode.value} (safe={decision.safe})"]
    if contract.reason:
        verified_lines.append(f"why: {contract.reason}")
    if contract.next_allowed_action:
        verified_lines.append(f"next permitted action: {contract.next_allowed_action}")
    # The RISK_OBSERVED ids behind the verdict, so a resumed session knows which
    # observation to explain rather than only the mode it produced (#1424).
    if contract.triggering_risks:
        verified_lines.append(f"triggering risks: {', '.join(contract.triggering_risks)}")
    sections.append(
        {
            "title": "recovery verdict (verified, sealed contract)",
            "provenance": _PROVENANCE_VERIFIED,
            "reason": "sealed by the recovery engine from the hash-chained log",
            "lines": verified_lines,
        }
    )

    # -- verified: validated state ------------------------------------------ #
    state_lines = [
        f"goal: {state.goal.description}",
        f"progress: {state.progress.completed}/{state.progress.total or '?'} completed"
        + (f", {state.progress.failed} failed" if state.progress.failed else ""),
        f"verified evidence: {sum(1 for e in state.evidence if e.status is StateStatus.VALID)} item(s)",
        f"verified findings: {sum(1 for f in state.findings if f.status is StateStatus.VALID)} item(s)",
    ]
    sections.append(
        {
            "title": "semantic state (verified, projected from events)",
            "provenance": _PROVENANCE_VERIFIED,
            "reason": "projected and validated against the current environment",
            "lines": state_lines,
        }
    )

    # -- system: completed side effects from the ledger ---------------------- #
    completed_lines = _completed_action_lines(storage, run_id)
    if completed_lines:
        sections.append(
            {
                "title": "completed side effects (system-derived, from the ledger)",
                "provenance": _PROVENANCE_SYSTEM,
                "reason": "recorded as completed in the ledger; do not repeat them (issue #2621)",
                "lines": completed_lines,
            }
        )

    # -- system: attempt lessons and trajectory reports ---------------------- #
    if state.attempt_lessons:
        from continuum.recovery.summary import render_attempt_lesson

        lesson_lines: list[str] = []
        for lesson in state.attempt_lessons:
            lesson_lines += render_attempt_lesson(lesson)
        sections.append(
            {
                "title": "attempt lessons (system-derived)",
                "provenance": _PROVENANCE_SYSTEM,
                "reason": "derived from decisions and ledgers, never from an LLM (issue #313)",
                "lines": lesson_lines,
            }
        )
    if getattr(state, "trajectory_reports", None):
        from continuum.analysis.trajectory_report import render_trajectory_report

        reports = list(state.trajectory_reports)
        trajectory_lines: list[str] = []
        for report in reports:
            trajectory_lines += render_trajectory_report(report)
        # A report distilled from agent-asserted events inherits that trust
        # level: #392's non-amplification invariant has to show up in the tier
        # the briefing advertises, not only in the rendered provenance label.
        trajectory_unverified = any(
            is_derived_unverified(report.model_dump(mode="json")) for report in reports
        )
        sections.append(
            {
                "title": "trajectory reports (sleep-time, system-derived)"
                + (", unverified provenance" if trajectory_unverified else ""),
                "provenance": (_PROVENANCE_AGENT if trajectory_unverified else _PROVENANCE_SYSTEM),
                "reason": (
                    "derived from agent-asserted events: only as trustworthy as its "
                    "least-verified source (issue #392)"
                    if trajectory_unverified
                    else "distilled from archived history between sessions (issue #393)"
                ),
                "lines": trajectory_lines,
            }
        )

    # -- system: informed retry, engine-recorded ---------------------------- #
    if decision.informed_retry:
        from continuum.recovery.summary import render_informed_retry

        retry_lines = render_informed_retry(decision.informed_retry)
        # Same invariant as the trajectory section above: a block derived from
        # unverified events is surfaced as unverified material, never as trusted
        # system output.
        retry_unverified = is_derived_unverified(decision.informed_retry)
        if retry_lines:
            sections.append(
                {
                    "title": "what previous attempts changed (engine-recorded)"
                    + (", unverified provenance" if retry_unverified else ""),
                    "provenance": (_PROVENANCE_AGENT if retry_unverified else _PROVENANCE_SYSTEM),
                    "reason": (
                        "derived from agent-asserted events: only as trustworthy as its "
                        "least-verified source (issue #392)"
                        if retry_unverified
                        else "derived from the engine's own ledger of attempts (issue #265)"
                    ),
                    "lines": retry_lines,
                }
            )

    # -- agent: the self-authored summary, only when its world still exists -- #
    omitted: list[dict[str, str]] = []
    latest = _latest_agent_summary(storage, run_id, decision)
    if latest is not None:
        summary, pins_hold = latest
        if pins_hold:
            sections.append(
                {
                    "title": "where the last session left off (self-authored, unverified)",
                    "provenance": _PROVENANCE_AGENT,
                    "reason": "newest agent summary; the agent vouches for it, CONTINUUM does not",
                    "lines": _render_agent_summary(summary),
                }
            )
        else:
            omitted.append(
                {
                    "kind": "agent summary",
                    "reason": "environment pins on the newest summary no longer hold; "
                    "read it via `continuum briefing <run_id> --raw-summary`",
                }
            )

    quarantine = _quarantine(state)
    return {
        "run_id": run_id,
        "sections": sections,
        "quarantine": quarantine,
        "omitted": omitted,
    }


def _render_agent_summary(summary: dict[str, Any]) -> list[str]:
    """The bounded agent-summary lines, same shape the old briefing rendered."""
    lines: list[str] = []
    for item in summary.get("plan_stack", [])[:_MAX_AGENT_PLAN_ITEMS]:
        lines.append(f"plan: {item}")
    for d in summary.get("decisions", [])[-_MAX_AGENT_DECISIONS:]:
        what = d.get("what", "")
        why = d.get("why", "")
        lines.append(f"decision: {what}" + (f" ({why})" if why else ""))
    for q in summary.get("open_questions", [])[:_MAX_AGENT_OPEN_QUESTIONS]:
        lines.append(f"open: {q}")
    working_set = summary.get("working_set", [])
    if working_set:
        lines.append(f"working set: {', '.join(map(str, working_set[:_MAX_AGENT_WORKING_SET]))}")
    return lines


def render_curated_briefing(curated: dict[str, Any]) -> list[str]:
    """Render the curated briefing as deterministic text lines.

    Sections appear in curation order - verified first, agent material last -
    each under its title with its provenance tier, followed by the quarantine
    block. Byte-identical for identical input.
    """
    lines: list[str] = []
    for section in curated["sections"]:
        lines.append(f"{section['title']}")
        for line in section["lines"]:
            lines.append(f"  {line}")
        lines.append("")
    if curated["quarantine"]:
        lines.append("do not trust (quarantined):")
        for item in curated["quarantine"]:
            lines.append(f"  [{item['kind']}] {item['id']} - {item['reason']}")
        lines.append("")
    for item in curated["omitted"]:
        lines.append(f"omitted: {item['kind']} - {item['reason']}")
    return lines
