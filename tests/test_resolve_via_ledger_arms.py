from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from continuum.actions import idempotency as idemp_mod
from continuum.actions.idempotency import _resolve_via_ledger, stable_hash


def test_empty_anchored_leaves_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    incoming_args: dict[str, Any] = {"record_id": "INV-9", "request_id": "REQ-1"}
    stored_args: dict[str, Any] = {"record_id": "INV-9", "request_id": "REQ-2"}

    def fake_leaf_tokens(tokens: object) -> frozenset[str]:
        if isinstance(tokens, dict):
            if set(tokens.keys()) == {"run_id"}:
                return frozenset({"RUN-500"})
            if tokens.get("request_id") == "REQ-2":
                return frozenset()
            return frozenset({"INV-9"})
        if tokens == "RUN-500":
            return frozenset({"RUN-500"})
        return frozenset({"INV-9"})

    monkeypatch.setattr(idemp_mod, "leaf_tokens", fake_leaf_tokens)

    ledger = SimpleNamespace(
        run_id="RUN-500",
        _replay=lambda: {
            "entry-1": {
                "action_type": "sync_record",
                "arguments": stored_args,
                "status": "completed",
            }
        },
    )

    result = _resolve_via_ledger(
        "sync_record",
        incoming_args,
        volatile=("request_id",),
        ledger=ledger,
    )
    assert result is None


def test_multiple_completed_entries_returns_none() -> None:
    args: dict[str, Any] = {"invoice_id": "INV-202"}
    match_key = stable_hash({"type": "send_email", "tokens": ["INV-202"]})
    ledger = {
        match_key: [
            {
                "action_type": "send_email",
                "arguments": args,
                "status": "completed",
            },
            {
                "action_type": "send_email",
                "arguments": args,
                "status": "completed",
            },
        ]
    }

    result = _resolve_via_ledger(
        "send_email",
        args,
        volatile=(),
        ledger=ledger,
    )
    assert result is None


def test_non_completed_only_entries_hits_backstop_and_returns_none() -> None:
    args: dict[str, Any] = {"invoice_id": "INV-203"}
    match_key = stable_hash({"type": "send_email", "tokens": ["INV-203"]})
    ledger = {
        match_key: [
            {
                "action_type": "send_email",
                "arguments": args,
                "status": "pending",
            }
        ]
    }

    result = _resolve_via_ledger(
        "send_email",
        args,
        volatile=(),
        ledger=ledger,
    )
    assert result is None


def test_resolve_via_ledger_returns_expected_hash_on_match() -> None:
    args: dict[str, Any] = {"file_code": "FILE-88"}
    match_key = stable_hash({"type": "archive_file", "tokens": ["FILE-88"]})
    ledger = {
        match_key: [
            {
                "action_type": "archive_file",
                "arguments": args,
                "status": "completed",
            }
        ]
    }

    result = _resolve_via_ledger(
        "archive_file",
        args,
        volatile=(),
        ledger=ledger,
    )
    assert result == stable_hash({"type": "archive_file", "tokens": ["FILE-88"]})
