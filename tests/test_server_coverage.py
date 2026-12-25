"""Coverage pins for the sidecar HTTP body-read refusal paths (issue #2283)
and the ``_append_projectable`` retry arms in the MCP server (issue #2383).
"""

from __future__ import annotations

import io
import json
import sys
from collections.abc import Iterator
from typing import Any

import pytest

from continuum.checkpoint import CheckpointManager
from continuum.events import EventType
from continuum.mcp import server as mcp_server
from continuum.mcp.authz import CONFIRM_ENV_VAR, AuthorizationPolicy
from continuum.mcp.server import ContinuumMCP, _append_projectable, build_server
from continuum.serve.server import MAX_SIDECAR_BODY_BYTES, SidecarHTTP, SidecarServer
from continuum.storage import ConcurrentWriteError, SQLiteStorage
from tests.mcp_helpers import fake_context as _ctx

TEST_CLIENT = "pytest-client"


class _FakeHeaders:
    """Minimal email-message stand-in: only ``get`` is consulted."""

    def __init__(self, values: dict[str, str]) -> None:
        self._values = values

    def get(self, key: str, default: str | None = None) -> str | None:
        return self._values.get(key, default)


@pytest.fixture()
def handler_class() -> Any:
    """The per-instance Handler class, captured from a port-0 SidecarHTTP."""
    sidecar = SidecarServer(database=":memory:")
    http = SidecarHTTP(sidecar, port=0)
    try:
        yield http.httpd.RequestHandlerClass
    finally:
        http.httpd.server_close()
        sidecar.close()


def _make_handler(handler_class: Any, headers: dict[str, str], body: bytes) -> Any:
    handler = handler_class.__new__(handler_class)
    handler.headers = _FakeHeaders(headers)
    handler.rfile = io.BytesIO(body)
    handler.wfile = io.BytesIO()
    handler.close_connection = False
    return handler


def _read_bounded(
    handler_class: Any, headers: dict[str, str], body: bytes
) -> tuple[Any, list[tuple[int, dict[str, Any]]]]:
    handler = _make_handler(handler_class, headers, body)
    captured: list[tuple[int, dict[str, Any]]] = []
    object.__setattr__(handler, "_json", lambda code, payload: captured.append((code, payload)))
    result = handler._read_body_bounded()
    return result, captured


def test_read_body_bounded_returns_the_full_body(handler_class: Any) -> None:
    result, captured = _read_bounded(handler_class, {"Content-Length": "3"}, b"abc")
    assert result == b"abc"
    assert captured == []


def test_read_body_bounded_incomplete_body_refuses_408_and_closes(handler_class: Any) -> None:
    """A body shorter than Content-Length is refused, never half-consumed (#2283)."""
    result, captured = _read_bounded(handler_class, {"Content-Length": "10"}, b"abc")
    assert result is None
    assert captured == [(408, {"error": "request body incomplete: 3 of 10 bytes"})]
    # The refusal path sets close_connection so an unread remainder cannot
    # smuggle the next request line.
    handler = _make_handler(handler_class, {"Content-Length": "10"}, b"abc")
    object.__setattr__(handler, "_json", lambda code, payload: None)
    handler._read_body_bounded()
    assert handler.close_connection is True


def test_read_body_bounded_zero_length_is_the_empty_object(handler_class: Any) -> None:
    result, captured = _read_bounded(handler_class, {"Content-Length": "0"}, b"")
    assert result == b"{}"
    assert captured == []


def test_read_body_bounded_missing_length_is_the_empty_object(handler_class: Any) -> None:
    result, captured = _read_bounded(handler_class, {}, b"")
    assert result == b"{}"
    assert captured == []


def test_read_body_bounded_malformed_length_refuses_400(handler_class: Any) -> None:
    result, captured = _read_bounded(handler_class, {"Content-Length": "abc"}, b"")
    assert result is None
    assert captured == [(400, {"error": "invalid Content-Length: 'abc'"})]


def test_read_body_bounded_over_limit_refuses_413(handler_class: Any) -> None:
    result, captured = _read_bounded(
        handler_class,
        {"Content-Length": str(MAX_SIDECAR_BODY_BYTES + 1)},
        b"abc",
    )
    assert result is None
    assert captured == [
        (
            413,
            {"error": f"request body exceeds {MAX_SIDECAR_BODY_BYTES} bytes"},
        )
    ]


def test_read_body_bounded_refuses_chunked_encoding(handler_class: Any) -> None:
    result, captured = _read_bounded(handler_class, {"Transfer-Encoding": "chunked"}, b"0\r\n\r\n")
    assert result is None
    assert captured == [(400, {"error": "chunked Transfer-Encoding is not supported"})]


# --- continuum_recovery_advisory failure arms (#2230) ----------------------- #
# --- continuum_restore recovery-anchor arms (#2228) ------------------------- #


@pytest.fixture(autouse=True)
def _no_confirm_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the confirmation gate deterministic (issue #201)."""
    monkeypatch.delenv(CONFIRM_ENV_VAR, raising=False)


@pytest.fixture
def server_ctx() -> Iterator[tuple[Any, Any]]:
    """A server whose caller is authorized to mutate."""
    from continuum.storage import SQLiteStorage

    storage = SQLiteStorage(":memory:")
    server, ctx = build_server(storage=storage, policy=AuthorizationPolicy([TEST_CLIENT]))
    yield server, ctx
    ctx.close()


async def _call(server: Any, name: str, **arguments: Any) -> dict[str, Any]:
    """Invoke a tool the way a client would and parse its JSON result."""
    result = await server.call_tool(name, arguments, context=_ctx(TEST_CLIENT))
    assert result.content, f"{name} returned no content"
    return json.loads(result.content[0].text)


async def _seed_run(server: Any, run_id: str = "run_1") -> None:
    await _call(
        server,
        "continuum_record_progress",
        run_id=run_id,
        completed=20,
        total=100,
        goal="Analyze 100 documents",
    )


@pytest.mark.asyncio
async def test_advisory_reports_no_liveness_when_its_probe_fails(
    server_ctx: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing liveness probe degrades to an empty verdict, never an error."""

    def _boom(storage: Any, run_id: str) -> dict[str, Any]:
        raise RuntimeError("health store down")

    monkeypatch.setattr("continuum.recovery.health.advisory_for_storage", _boom)
    server, _ = server_ctx
    await _seed_run(server)
    payload = await _call(server, "continuum_recovery_advisory", run_id="run_1")

    assert payload["liveness"] == {"breached": False, "silence_seconds": None}


@pytest.mark.asyncio
async def test_advisory_carries_a_generated_trajectory_report(
    server_ctx: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trajectory report that exists is carried through as JSON."""

    class _StubReport:
        def model_dump(self, *, mode: str = "json") -> dict[str, Any]:
            return {"x": 1}

    monkeypatch.setattr(
        "continuum.analysis.trajectory_report.health_maybe_generate_trajectory_report",
        lambda storage, run_id: _StubReport(),
    )
    server, _ = server_ctx
    await _seed_run(server)
    payload = await _call(server, "continuum_recovery_advisory", run_id="run_1")

    assert payload["trajectory_report"] == {"x": 1}


@pytest.mark.asyncio
async def test_advisory_omits_the_trajectory_report_when_generation_fails(
    server_ctx: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing trajectory generator is swallowed; the advisory still answers."""

    def _boom(storage: Any, run_id: str) -> None:
        raise RuntimeError("trajectory store down")

    monkeypatch.setattr(
        "continuum.analysis.trajectory_report.health_maybe_generate_trajectory_report",
        _boom,
    )
    server, _ = server_ctx
    await _seed_run(server)
    payload = await _call(server, "continuum_recovery_advisory", run_id="run_1")

    assert payload["trajectory_report"] is None


@pytest.mark.asyncio
async def test_advisory_marks_fatigue_unavailable_when_its_probe_fails(
    server_ctx: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing fatigue probe degrades to an unavailable status, never an error."""

    def _boom(storage: Any, run_id: str) -> dict[str, Any]:
        raise RuntimeError("fatigue store down")

    monkeypatch.setattr("continuum.recovery.fatigue.fatigue_advisory", _boom)
    server, _ = server_ctx
    await _seed_run(server)
    payload = await _call(server, "continuum_recovery_advisory", run_id="run_1")

    assert payload["reviewer_fatigue"] == {
        "status": "unavailable",
        "error": "fatigue store down",
    }


async def test_restore_refuses_a_recovery_anchor_combined_with_a_target(
    server_ctx: tuple[Any, Any],
) -> None:
    """`to_recovery_anchor` and `target` name two different anchors."""
    from mcp.server.mcpserver.exceptions import ToolError

    server, _ = server_ctx
    await _seed_run(server)
    with pytest.raises(ToolError, match="cannot be combined"):
        await server.call_tool(
            "continuum_restore",
            {
                "run_id": "run_1",
                "reason": "test",
                "target": "cp_x",
                "to_recovery_anchor": True,
            },
            context=_ctx(TEST_CLIENT),
        )


@pytest.mark.asyncio
async def test_restore_without_a_recovery_anchor_is_refused(
    server_ctx: tuple[Any, Any],
) -> None:
    """A run with no RECOVERY-trigger checkpoint has no recovery anchor."""
    from mcp.server.mcpserver.exceptions import ToolError

    server, _ = server_ctx
    await _seed_run(server)
    with pytest.raises(ToolError, match="has no recovery anchor"):
        await server.call_tool(
            "continuum_restore",
            {"run_id": "run_1", "reason": "test", "to_recovery_anchor": True},
            context=_ctx(TEST_CLIENT),
        )


@pytest.mark.asyncio
async def test_restore_to_the_recovery_anchor_uses_its_sequence(
    server_ctx: tuple[Any, Any],
) -> None:
    """The restore anchors on the latest RECOVERY checkpoint's sequence."""
    server, ctx = server_ctx
    await _seed_run(server)
    checkpoint = CheckpointManager(ctx.storage).checkpoint_on_recovery("run_1")

    payload = await _call(
        server,
        "continuum_restore",
        run_id="run_1",
        reason="test",
        to_recovery_anchor=True,
    )

    assert payload["anchor_sequence"] == checkpoint.state.source_sequence


# --------------------------------------------------------------------------- #
# ``_append_projectable`` retry arms (issue #2383)
# --------------------------------------------------------------------------- #


@pytest.fixture
def mcp_ctx() -> Iterator[ContinuumMCP]:
    """A ``ContinuumMCP`` over in-memory storage with one seeded run."""
    ctx = ContinuumMCP(storage=SQLiteStorage(":memory:"))
    ctx.ensure_run("run-1", goal="Analyze 100 documents")
    yield ctx
    ctx.close()


_PROGRESS_PAYLOAD: dict[str, Any] = {
    "completed": 20,
    "failed": 0,
    "total": 100,
    "pending": 80,
}


def _make_append_race(
    ctx: ContinuumMCP, monkeypatch: pytest.MonkeyPatch, *, fail_times: int
) -> dict[str, int]:
    """Make ``append_event`` lose the optimistic-concurrency race first.

    Returns the attempt counter so tests can assert how many appends ran.
    """
    real_append = ctx.storage.append_event
    attempts = {"count": 0}

    def append_event(*args: Any, **kwargs: Any) -> Any:
        attempts["count"] += 1
        if attempts["count"] <= fail_times:
            raise ConcurrentWriteError("simulated concurrent write")
        return real_append(*args, **kwargs)

    monkeypatch.setattr(ctx.storage, "append_event", append_event)
    return attempts


def test_append_projectable_appends_on_first_try(mcp_ctx: ContinuumMCP) -> None:
    """The success path commits the candidate and returns its projection (#2383)."""
    state, event = _append_projectable(mcp_ctx, "run-1", EventType.TASK_UPDATED, _PROGRESS_PAYLOAD)
    assert state.progress.completed == 20
    assert state.progress.total == 100
    assert event.sequence == 2
    assert event.type is EventType.TASK_UPDATED


def test_append_projectable_retries_after_one_concurrent_write(
    mcp_ctx: ContinuumMCP, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One lost race is retried and the second attempt lands (#2383)."""
    attempts = _make_append_race(mcp_ctx, monkeypatch, fail_times=1)
    state, event = _append_projectable(mcp_ctx, "run-1", EventType.TASK_UPDATED, _PROGRESS_PAYLOAD)
    assert state.progress.completed == 20
    assert event.sequence == 2
    assert attempts["count"] == 2


def test_append_projectable_raises_after_losing_every_retry(
    mcp_ctx: ContinuumMCP, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Losing the race on every attempt raises and records nothing (#2383)."""
    attempts = _make_append_race(mcp_ctx, monkeypatch, fail_times=99)
    with pytest.raises(ValueError, match="lost the race 3 times"):
        _append_projectable(mcp_ctx, "run-1", EventType.TASK_UPDATED, _PROGRESS_PAYLOAD)
    assert attempts["count"] == 3
    assert len(list(mcp_ctx.storage.read_all_events("run-1"))) == 1


def test_append_projectable_single_attempt_raises_after_one_loss(
    mcp_ctx: ContinuumMCP, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``attempts=1`` a single lost race is already the last one (#2383)."""
    attempts = _make_append_race(mcp_ctx, monkeypatch, fail_times=99)
    with pytest.raises(ValueError, match="lost the race 1 times"):
        _append_projectable(mcp_ctx, "run-1", EventType.TASK_UPDATED, _PROGRESS_PAYLOAD, attempts=1)
    assert attempts["count"] == 1


def test_append_projectable_zero_attempts_hits_the_unreachable_arm(
    mcp_ctx: ContinuumMCP,
) -> None:
    """``attempts=0`` never enters the loop, so the guard after it fires (#2383)."""
    with pytest.raises(AssertionError, match="unreachable"):
        _append_projectable(mcp_ctx, "run-1", EventType.TASK_UPDATED, _PROGRESS_PAYLOAD, attempts=0)
    assert len(list(mcp_ctx.storage.read_all_events("run-1"))) == 1


# --------------------------------------------------------------------------- #
# ``continuum_rewind`` refusal and success arms (issue #2435)
# --------------------------------------------------------------------------- #


async def _checkpoint_version(server: Any) -> str:
    """Seed ``run_1`` and return the version of a fresh checkpoint."""
    await _seed_run(server)
    payload = await _call(server, "continuum_checkpoint", run_id="run_1", reason="cp1")
    return str(payload["version"])


@pytest.mark.asyncio
async def test_rewind_refuses_when_edit_preconditions_are_unaccounted(
    server_ctx: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ``EditPreconditionError`` becomes a structured refusal, not a crash (#2435)."""
    from continuum.recovery.gate import EditPreconditionError

    def _refuse(*args: Any, **kwargs: Any) -> Any:
        raise EditPreconditionError(
            "unaccounted preconditions in the span",
            edit_type="rewind",
            derivation=None,
            unaccounted=[],
            rationale={"why": "test"},
        )

    monkeypatch.setattr("continuum.checkpoint.rewind.rewind_to_checkpoint", _refuse)
    server, _ = server_ctx
    version = await _checkpoint_version(server)
    payload = await _call(server, "continuum_rewind", run_id="run_1", to_checkpoint=version)

    assert payload == {
        "run_id": "run_1",
        "edit_type": "rewind",
        "refused": True,
        "rationale": {"why": "test"},
        "error": "unaccounted preconditions in the span",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({"conflicts": ("work.txt",)}, {"conflicts": ["work.txt"], "unrecoverable": []}),
        ({"unrecoverable": ("gone.bin",)}, {"conflicts": [], "unrecoverable": ["gone.bin"]}),
    ],
)
async def test_rewind_reports_a_refusal_for_conflicts_or_unrecoverable_files(
    server_ctx: tuple[Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    override: dict[str, tuple[str, ...]],
    expected: dict[str, list[str]],
) -> None:
    """A rewind that left conflicts or unrecoverable files is reported as refused (#2435)."""
    import dataclasses

    from continuum.checkpoint import rewind as rewind_module

    real_rewind = rewind_module.rewind_to_checkpoint

    def _with_problems(*args: Any, **kwargs: Any) -> Any:
        return dataclasses.replace(real_rewind(*args, **kwargs), **override)

    monkeypatch.setattr("continuum.checkpoint.rewind.rewind_to_checkpoint", _with_problems)
    server, _ = server_ctx
    version = await _checkpoint_version(server)
    payload = await _call(server, "continuum_rewind", run_id="run_1", to_checkpoint=version)

    assert payload["refused"] is True
    assert payload["run_id"] == "run_1"
    assert payload["target_version"] == int(version)
    assert payload["conflicts"] == expected["conflicts"]
    assert payload["unrecoverable"] == expected["unrecoverable"]
    assert "dry_run" not in payload
    assert "lineage_event" not in payload


@pytest.mark.asyncio
async def test_rewind_success_returns_the_lineage_and_carry_forward(
    server_ctx: tuple[Any, Any],
) -> None:
    """A clean rewind reports the target, the resume mode and the lineage event (#2435)."""
    server, _ = server_ctx
    version = await _checkpoint_version(server)
    payload = await _call(server, "continuum_rewind", run_id="run_1", to_checkpoint=version)

    assert "refused" not in payload
    assert payload["run_id"] == "run_1"
    assert payload["target_version"] == int(version)
    assert payload["reverted_files"] == []
    assert payload["deleted_files"] == []
    assert isinstance(payload["resume_safe"], bool)
    assert payload["resume_mode"]
    assert payload["carry_forward"] == []
    assert payload["lineage_event"]
    assert "preconditions" in payload
    assert "preserved_summary" in payload


def test_mcp_main_runs_server_and_closes_context(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str | None, str]] = []
    closed = False

    class _FakeServer:
        def run(self, *, transport: str) -> None:
            calls.append(("run", transport))

    class _FakeCtx:
        def close(self) -> None:
            nonlocal closed
            closed = True

    def _fake_build(db: str | None) -> tuple[_FakeServer, _FakeCtx]:
        calls.append(("db", db or ""))
        return _FakeServer(), _FakeCtx()

    monkeypatch.setattr(mcp_server, "build_server", _fake_build)
    code = mcp_server.main(["--db", "mem.db", "--transport", "sse"])
    assert code == 0
    assert calls == [("db", "mem.db"), ("run", "sse")]
    assert closed is True


def test_mcp_main_closes_context_when_server_run_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed = False

    class _FailingServer:
        def run(self, *, transport: str) -> None:
            raise RuntimeError("transport failed")

    class _FakeCtx:
        def close(self) -> None:
            nonlocal closed
            closed = True

    monkeypatch.setattr(mcp_server, "build_server", lambda _db: (_FailingServer(), _FakeCtx()))
    with pytest.raises(RuntimeError, match="transport failed"):
        mcp_server.main([])
    assert closed is True


@pytest.mark.parametrize("missing_name", ["mcp", "mcp.server"])
def test_mcp_main_reports_missing_mcp_dependency(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    missing_name: str,
) -> None:
    def _missing_mcp(_db: str | None) -> Any:
        raise ModuleNotFoundError(f"No module named {missing_name!r}", name=missing_name)

    monkeypatch.setattr(mcp_server, "build_server", _missing_mcp)
    code = mcp_server.main([])
    assert code == 1
    err = capsys.readouterr().err
    assert "optional 'mcp' dependency" in err
    assert "pip install continuum-agent[mcp]" in err


def test_mcp_main_reraises_unrelated_module_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _missing_other(_db: str | None) -> Any:
        raise ModuleNotFoundError("No module named 'other_pkg'", name="other_pkg")

    monkeypatch.setattr(mcp_server, "build_server", _missing_other)
    with pytest.raises(ModuleNotFoundError, match="other_pkg"):
        mcp_server.main([])


# ``continuum_amend`` arms behind the amendment engine import (issue #2433)
# --------------------------------------------------------------------------- #


class _StubAmendRefusalError(Exception):
    """Stands in for ``continuum.recovery.amend.AmendRefusalError``."""


@pytest.fixture
def amend_engine(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install a stand-in ``continuum.recovery.amend`` and record how it is called."""
    import enum
    import types
    from types import SimpleNamespace

    calls: dict[str, Any] = {"refuse": None}

    class _Operation(enum.StrEnum):
        REMOVE = "remove"
        INSERT = "insert"
        MODIFY = "modify"

    def amend_run(storage: Any, run_id: str, **kwargs: Any) -> Any:
        calls["kwargs"] = kwargs
        if calls["refuse"] is not None:
            raise _StubAmendRefusalError(calls["refuse"])
        return SimpleNamespace(anchor=7, amended_event_id="ev_new")

    module = types.ModuleType("continuum.recovery.amend")
    module.AmendOperation = _Operation  # type: ignore[attr-defined]
    module.AmendRefusalError = _StubAmendRefusalError  # type: ignore[attr-defined]
    module.amend_run = amend_run  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "continuum.recovery.amend", module)
    return calls


@pytest.mark.asyncio
async def test_amend_reports_the_engine_result_and_passes_a_human_source(
    server_ctx: tuple[Any, Any], amend_engine: dict[str, Any]
) -> None:
    """A successful amendment reports the anchor and the new event id (#2433)."""
    from continuum.events import Origin

    server, _ = server_ctx
    await _seed_run(server)
    payload = await _call(
        server,
        "continuum_amend",
        run_id="run_1",
        operation="remove",
        target_event_id="ev_1",
        reason="drop it",
        carry_forward=["p1"],
    )

    assert payload == {
        "run_id": "run_1",
        "operation": "remove",
        "target_event_id": "ev_1",
        "amended": True,
        "anchor": 7,
        "amended_event_id": "ev_new",
    }
    kwargs = amend_engine["kwargs"]
    assert kwargs["operation"].value == "remove"
    assert kwargs["event_id"] == "ev_1"
    assert kwargs["reason"] == "drop it"
    assert kwargs["carry_forward"] == ["p1"]
    assert kwargs["source"] is Origin.HUMAN
    assert kwargs["event_type"] is None
    assert kwargs["payload"] is None


@pytest.mark.asyncio
async def test_amend_uses_the_replacement_payload_when_it_is_a_dict(
    server_ctx: tuple[Any, Any], amend_engine: dict[str, Any]
) -> None:
    """``replacement.payload`` is the payload; ``replacement.type`` is the event type (#2433)."""
    server, _ = server_ctx
    await _seed_run(server)
    await _call(
        server,
        "continuum_amend",
        run_id="run_1",
        operation="modify",
        target_event_id="ev_1",
        replacement={"type": "task_updated", "payload": {"completed": 5}},
    )

    assert amend_engine["kwargs"]["event_type"] == "task_updated"
    assert amend_engine["kwargs"]["payload"] == {"completed": 5}


@pytest.mark.asyncio
async def test_amend_uses_the_whole_replacement_when_its_payload_is_not_a_dict(
    server_ctx: tuple[Any, Any], amend_engine: dict[str, Any]
) -> None:
    """Without a dict ``payload`` the whole replacement is the payload (#2433)."""
    server, _ = server_ctx
    await _seed_run(server)
    replacement = {"type": "task_updated", "payload": "not-a-dict"}
    await _call(
        server,
        "continuum_amend",
        run_id="run_1",
        operation="insert",
        replacement=replacement,
    )

    assert amend_engine["kwargs"]["event_type"] == "task_updated"
    assert amend_engine["kwargs"]["payload"] == replacement


@pytest.mark.asyncio
async def test_amend_reports_a_refusal_from_the_engine(
    server_ctx: tuple[Any, Any], amend_engine: dict[str, Any]
) -> None:
    """An ``AmendRefusalError`` becomes a structured, unamended refusal (#2433)."""
    amend_engine["refuse"] = "preconditions are unaccounted"
    server, _ = server_ctx
    await _seed_run(server)
    payload = await _call(
        server,
        "continuum_amend",
        run_id="run_1",
        operation="remove",
        target_event_id="ev_1",
    )

    assert payload == {
        "run_id": "run_1",
        "operation": "remove",
        "target_event_id": "ev_1",
        "amended": False,
        "refused": True,
        "error": "preconditions are unaccounted",
    }


@pytest.mark.asyncio
async def test_amend_refuses_an_unknown_operation(
    server_ctx: tuple[Any, Any], amend_engine: dict[str, Any]
) -> None:
    """An operation other than remove, insert or modify raises before the engine runs (#2433)."""
    from mcp.server.mcpserver.exceptions import ToolError

    server, _ = server_ctx
    await _seed_run(server)
    with pytest.raises(ToolError, match="invalid amendment operation 'explode'"):
        await server.call_tool(
            "continuum_amend",
            {"run_id": "run_1", "operation": "explode", "target_event_id": "ev_1"},
            context=_ctx(TEST_CLIENT),
        )

    assert "kwargs" not in amend_engine
