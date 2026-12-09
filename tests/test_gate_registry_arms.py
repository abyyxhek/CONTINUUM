"""Pin the gate registry loader's refusal arms (#2250).

``load_gate_config`` distinguishes an absent registry (``None``) from one
that exists and is broken: the latter raises ``GateConfigError`` naming the
resolved path rather than degrading into a silently permissive gate. A
missing file, invalid JSON and an object-less ``tools`` shape already had
tests; this module pins the structural arms the loader still left
uncovered: non-object roots, tools without a string ``key_template``,
non-string ``action_type`` and an invalid per-tool ``second_model``.

Also pins the untested ``split_memory_key`` arms (#2327): the non-memory
refusal, the too-short ``mem:`` and ``memory:`` shapes, and the success
paths where the record key keeps its colons.

Also pins the ``_apply_second_model_consensus`` ValueError arm (#2379):
a second-model config that fails validation is a fail-closed deny naming
the bad config, never an exception escaping ``decide`` — and a verifier
that raises ``ValueError`` mid-call stays a consensus-unavailable refusal
instead, because ``call_second_model`` absorbs it first.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from continuum.gate import GateConfigError, decide, load_gate_config, split_memory_key


def _write(path: Path, raw: object) -> Path:
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_missing_file_returns_none(tmp_path: Path) -> None:
    assert load_gate_config(tmp_path / "missing.json") is None


def test_non_object_root_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path / "gate.json", ["not", "an", "object"])
    with pytest.raises(GateConfigError, match=r"expected \{'tools': \{\.\.\.\}\}"):
        load_gate_config(path)


def test_non_object_tools_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path / "gate.json", {"tools": "wide open"})
    with pytest.raises(GateConfigError, match=r"expected \{'tools': \{\.\.\.\}\}"):
        load_gate_config(path)


def test_absent_tools_defaults_to_no_tools(tmp_path: Path) -> None:
    path = _write(tmp_path / "gate.json", {})
    assert load_gate_config(path) == {}


def test_tool_spec_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path / "gate.json", {"tools": {"edit": "open"}})
    with pytest.raises(GateConfigError, match="needs a string 'key_template'"):
        load_gate_config(path)


def test_tool_without_a_string_key_template_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path / "gate.json", {"tools": {"edit": {"key_template": 3}}})
    with pytest.raises(GateConfigError, match="needs a string 'key_template'"):
        load_gate_config(path)


def test_non_string_action_type_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "gate.json", {"tools": {"edit": {"key_template": "x-{id}", "action_type": 7}}}
    )
    with pytest.raises(GateConfigError, match="'action_type' must be a string"):
        load_gate_config(path)


def test_invalid_tool_second_model_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "gate.json",
        {"tools": {"edit": {"key_template": "x-{id}", "second_model": {"model": ""}}}},
    )
    with pytest.raises(GateConfigError, match="second_model"):
        load_gate_config(path)


def test_a_valid_minimal_registry_loads(tmp_path: Path) -> None:
    path = _write(tmp_path / "gate.json", {"tools": {"edit": {"key_template": "x-{id}"}}})
    assert load_gate_config(path) == {"edit": {"key_template": "x-{id}"}}


# --- split_memory_key: cover the untested arms (#2327) ---------------------- #


def test_split_memory_key_rejects_non_memory_key() -> None:
    assert split_memory_key("invoice:acme:7") is None


def test_split_memory_key_rejects_empty_key() -> None:
    assert split_memory_key("") is None


def test_split_memory_key_rejects_bare_mem_without_colon() -> None:
    assert split_memory_key("mem") is None


def test_split_memory_key_rejects_near_miss_prefix() -> None:
    assert split_memory_key("memo:store:tenant:rec") is None


def test_split_memory_key_rejects_memory_key_missing_namespace_and_record() -> None:
    assert split_memory_key("memory:store:tenant") is None


def test_split_memory_key_rejects_memory_key_missing_record() -> None:
    assert split_memory_key("memory:store:tenant:ns") is None


def test_split_memory_key_rejects_bare_memory_prefix() -> None:
    assert split_memory_key("memory:") is None


def test_split_memory_key_rejects_mem_key_missing_record() -> None:
    assert split_memory_key("mem:store:tenant") is None


def test_split_memory_key_rejects_mem_key_missing_tenant_and_record() -> None:
    assert split_memory_key("mem:store") is None


def test_split_memory_key_rejects_bare_mem_prefix() -> None:
    assert split_memory_key("mem:") is None


def test_split_memory_key_returns_tenant_and_record_for_mem_key() -> None:
    assert split_memory_key("mem:pgvector:acme:rec-1") == ("acme", "rec-1")


def test_split_memory_key_keeps_colons_in_mem_record_key() -> None:
    assert split_memory_key("mem:pgvector:acme:doc:section:1") == ("acme", "doc:section:1")


def test_split_memory_key_returns_empty_record_key_for_mem_key() -> None:
    assert split_memory_key("mem:store:tenant:") == ("tenant", "")


def test_split_memory_key_returns_tenant_and_record_for_memory_key() -> None:
    assert split_memory_key("memory:pgvector:tenant_1:kb:doc_10") == ("tenant_1", "doc_10")


def test_split_memory_key_keeps_colons_in_memory_record_key() -> None:
    assert split_memory_key("memory:pgvector:tenant_1:kb:doc:section:1") == (
        "tenant_1",
        "doc:section:1",
    )


def test_split_memory_key_returns_empty_record_key_for_memory_key() -> None:
    assert split_memory_key("memory:store:tenant:ns:") == ("tenant", "")


def _live_claim(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """A gated tool registry plus a live STARTED claim for it (#2379).

    Mirrors the ``decide`` fixture in ``tests/test_trust_gate.py`` so the
    core verdict allows and ``_apply_second_model_consensus`` actually runs.
    """
    from continuum.actions import ActionLedger
    from continuum.models import Run
    from continuum.storage import SQLiteStorage

    tools = {"send_email": {"key_template": "email:{to}"}}
    db = str(tmp_path / "gate_consensus.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="r_gate", goal="send invoice"))
        ActionLedger(store, "r_gate").claim(
            "send_email", {"to": "customer@example.com"}, key="email:customer@example.com"
        )
        return tools, ActionLedger(store, "r_gate").folded()


def test_second_model_empty_model_denies_gate_as_config_error(tmp_path: Path) -> None:
    tools, actions = _live_claim(tmp_path)
    verdict = decide(
        tools,
        "send_email",
        {"to": "customer@example.com"},
        run_id="r_gate",
        actions_by_key=actions,
        second_model={"provider": "openai", "model": ""},
        primary_reasoning="Send customer invoice",
    )
    assert verdict.allow is False
    assert verdict.reason == (
        "gate configuration error: second_model: 'model' must be non-empty "
        "when no verifier callable is set"
    )
    assert verdict.consensus is None


def test_second_model_non_object_config_denies_gate_as_config_error(tmp_path: Path) -> None:
    tools, actions = _live_claim(tmp_path)
    verdict = decide(
        tools,
        "send_email",
        {"to": "customer@example.com"},
        run_id="r_gate",
        actions_by_key=actions,
        second_model="openai",  # type: ignore[arg-type]
        primary_reasoning="Send customer invoice",
    )
    assert verdict.allow is False
    assert verdict.reason == "gate configuration error: second_model: must be an object"
    assert verdict.consensus is None


def test_second_model_bad_temperature_denies_gate_as_config_error(tmp_path: Path) -> None:
    tools, actions = _live_claim(tmp_path)
    verdict = decide(
        tools,
        "send_email",
        {"to": "customer@example.com"},
        run_id="r_gate",
        actions_by_key=actions,
        second_model={"provider": "openai", "model": "gpt-4o-mini", "temperature": 3.0},
        primary_reasoning="Send customer invoice",
    )
    assert verdict.allow is False
    assert verdict.reason == (
        "gate configuration error: second_model: 'temperature' must be finite and in [0.0, 2.0]"
    )
    assert verdict.consensus is None


def test_verifier_value_error_is_unavailable_not_config_error(tmp_path: Path) -> None:
    # Boundary of the arm above: a ValueError raised by the verifier itself
    # never reaches gate.py — call_second_model absorbs it (fail_closed) and
    # the gate refuses as SECOND_MODEL_UNAVAILABLE instead.
    def _boom(_prompt: str) -> dict[str, object]:
        raise ValueError("verifier exploded")

    tools, actions = _live_claim(tmp_path)
    verdict = decide(
        tools,
        "send_email",
        {"to": "customer@example.com"},
        run_id="r_gate",
        actions_by_key=actions,
        second_model={"provider": "openai", "model": "gpt-4o-mini"},
        consensus_verifier=_boom,
        primary_reasoning="Send customer invoice",
    )
    assert verdict.allow is False
    assert verdict.reason == (
        "SECOND_MODEL_UNAVAILABLE: second-model unavailable (fail_closed): verifier exploded"
    )
    assert verdict.consensus is not None
    assert verdict.consensus.agreed is False
    assert verdict.consensus.status == "error"
