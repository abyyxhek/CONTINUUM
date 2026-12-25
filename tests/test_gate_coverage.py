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

It also pins ``load_second_model_config``'s refusal arms (#2259): invalid
JSON, a non-object root and a ``second_model`` section the parser rejects.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from continuum.gate import (
    GateConfigError,
    load_gate_config,
    load_second_model_config,
    split_memory_key,
)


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


def test_second_model_config_missing_file_returns_none(tmp_path: Path) -> None:
    assert load_second_model_config(tmp_path / "missing.json") is None


def test_second_model_config_invalid_json_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "gate.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(GateConfigError, match="is not valid JSON"):
        load_second_model_config(path)


def test_second_model_config_non_object_root_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path / "gate.json", ["not", "an", "object"])
    with pytest.raises(GateConfigError, match=r"expected \{'tools': \{\.\.\.\}\}"):
        load_second_model_config(path)


def test_second_model_config_absent_section_returns_none(tmp_path: Path) -> None:
    path = _write(tmp_path / "gate.json", {"tools": {}})
    assert load_second_model_config(path) is None


def test_second_model_config_valid_section_loads(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "gate.json",
        {"second_model": {"provider": "openai", "model": "gpt-4o-mini", "temperature": 0.1}},
    )
    config = load_second_model_config(path)
    assert config is not None
    assert config.provider == "openai"
    assert config.model == "gpt-4o-mini"
    assert config.temperature == 0.1
    assert config.fallback == "fail_closed"
    assert config.timeout == 15.0


def test_second_model_config_empty_model_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path / "gate.json", {"second_model": {"model": ""}})
    with pytest.raises(GateConfigError, match="'model' must be non-empty"):
        load_second_model_config(path)


def test_second_model_config_non_object_section_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path / "gate.json", {"second_model": "wide open"})
    with pytest.raises(GateConfigError, match="must be an object"):
        load_second_model_config(path)


def test_decide_core_gate_config_error_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    from continuum import gate

    def _boom(_template: str, _tool_input: object) -> str:
        raise GateConfigError("bad template")

    monkeypatch.setattr(gate, "render_key", _boom)
    decision = gate._decide_core(
        {"my_tool": {"key_template": "{id}"}},
        "my_tool",
        {"id": "1"},
        run_id="run-1",
        actions_by_key={},
    )
    assert decision.allow is False
    assert "gate configuration error: bad template" in decision.reason


def test_decide_core_memory_foreign_lookup_exception_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from continuum import gate

    calls: list[tuple[str, str]] = []

    class _FailingStorage:
        supports_action_index = True

        def foreign_action(self, key: str, *, exclude_run: str) -> object:
            calls.append((key, exclude_run))
            raise RuntimeError("index offline")

    monkeypatch.setattr(gate, "is_memory_key", lambda _key: True)
    decision = gate._decide_core(
        {"mem_tool": {"key_template": "{id}"}},
        "mem_tool",
        {"id": "k1"},
        run_id="run-1",
        actions_by_key={},
        storage=_FailingStorage(),
    )
    assert len(calls) == 1
    assert calls[0][1] == "run-1"
    assert decision.allow is False
    assert "has no ledger claim" in decision.reason


def test_decide_core_memory_unknown_and_closed_status_refuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from continuum import gate
    from continuum.models import ActionStatus

    monkeypatch.setattr(gate, "is_memory_key", lambda _key: True)
    config = {"mem_tool": {"action_type": "mem_write", "key_template": "{id}"}}
    expected_key = gate._expected_key("mem_write", "run-1", "k1")

    unknown_action = SimpleNamespace(status=ActionStatus.UNKNOWN, external_id=None)
    decision_unknown = gate._decide_core(
        config,
        "mem_tool",
        {"id": "k1"},
        run_id="run-1",
        actions_by_key={expected_key: unknown_action},
    )
    assert decision_unknown.allow is False
    assert "unknown outcome" in decision_unknown.reason

    closed_action = SimpleNamespace(status=ActionStatus.FAILED, external_id=None)
    decision_closed = gate._decide_core(
        config,
        "mem_tool",
        {"id": "k1"},
        run_id="run-1",
        actions_by_key={expected_key: closed_action},
    )
    assert decision_closed.allow is False
    assert "is closed" in decision_closed.reason
