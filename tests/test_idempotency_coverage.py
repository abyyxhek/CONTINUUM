"""Targeted coverage tests for ``continuum.actions.idempotency._canonical_leaf_tokens`` (#2372).

``_canonical_leaf_tokens`` collapses derived renderings of an authorization
token so equivalent spellings hash identically: a ``readme.md`` next to a
bare ``readme`` is the same token twice, and so is ``INV-001.sent`` next to
``INV-001``. An empty set has nothing to collapse.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from continuum.actions import idempotency as idemp_mod
from continuum.actions.idempotency import (
    _authz_superset_derives,
    _canonical_leaf_tokens,
    _resolve_via_ledger,
)
from continuum.models import ActionStatus
from continuum.security.hashing import stable_hash


def test_an_empty_token_set_is_returned_unchanged() -> None:
    """Nothing to collapse: the empty set passes through untouched."""
    assert _canonical_leaf_tokens(frozenset()) == frozenset()


def test_a_derived_rendering_collapses_onto_its_bare_stem() -> None:
    """`readme.md` beside `readme` is the same token twice."""
    assert _canonical_leaf_tokens(frozenset({"readme", "readme.md"})) == frozenset({"readme"})
    assert _canonical_leaf_tokens(frozenset({"INV-001", "INV-001.sent"})) == frozenset({"INV-001"})


def test_an_unknown_suffix_is_not_a_derived_rendering() -> None:
    """A suffix outside the known list keeps both spellings distinct."""
    assert _canonical_leaf_tokens(frozenset({"readme", "readme.xyz"})) == frozenset(
        {"readme", "readme.xyz"}
    )


def test_unrelated_tokens_are_kept() -> None:
    """Tokens that share no stem are all kept."""
    assert _canonical_leaf_tokens(frozenset({"alpha", "beta"})) == frozenset({"alpha", "beta"})


def test_action_status_import_error_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(idemp_mod, "ActionStatus", None, raising=False)
    monkeypatch.setitem(sys.modules, "continuum.models", ModuleType("continuum.models"))

    ledger = {
        "1": {
            "action_type": "send_email",
            "arguments": {"invoice_id": "INV-101"},
            "status": "completed",
        }
    }
    result = _resolve_via_ledger(
        "send_email",
        {"invoice_id": "INV-101"},
        volatile=(),
        ledger=ledger,
    )
    assert result is None


def test_empty_anchored_leaves_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = SimpleNamespace(
        run_id="RUN-500",
        _replay=lambda: {
            "1": {
                "action_type": "sync_record",
                "arguments": {"record_id": "INV-9", "request_id": "REQ-2"},
                "status": ActionStatus.COMPLETED,
            }
        },
    )

    def fake_leaf_tokens(tokens: object) -> frozenset[str]:
        if isinstance(tokens, dict) and tokens.get("request_id") == "REQ-2":
            return frozenset()
        return frozenset({"INV-9"})

    monkeypatch.setattr(idemp_mod, "leaf_tokens", fake_leaf_tokens)

    result = _resolve_via_ledger(
        "sync_record",
        {"record_id": "INV-9", "request_id": "REQ-1"},
        volatile=("request_id",),
        ledger=ledger,
    )
    assert result is None


def test_empty_canonical_tokens_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        idemp_mod,
        "_canonical_leaf_tokens",
        lambda _leaves: frozenset(),
    )
    ledger = {
        "1": {
            "action_type": "archive_file",
            "arguments": {"file_code": "FILE-88"},
            "status": ActionStatus.COMPLETED,
        }
    }
    result = _resolve_via_ledger(
        "archive_file",
        {"file_code": "FILE-88"},
        volatile=(),
        ledger=ledger,
    )
    assert result is None


def test_resolve_via_ledger_returns_expected_hash_on_match() -> None:
    ledger = {
        "1": {
            "action_type": "archive_file",
            "arguments": {"file_code": "FILE-88"},
            "status": ActionStatus.COMPLETED,
        }
    }
    result = _resolve_via_ledger(
        "archive_file",
        {"file_code": "FILE-88"},
        volatile=(),
        ledger=ledger,
    )
    assert result == stable_hash({"type": "archive_file", "tokens": ["FILE-88"]})


def test_folded_ledger_with_records_refuses_token_fallback() -> None:
    class Ledger:
        def folded(self):
            return {
                "existing": {
                    "action_type": "other.action",
                    "arguments": {"invoice": "INV-001"},
                }
            }

    result = idemp_mod.resolve_authorization_id(
        "test.action",
        arguments={"invoice": "INV-001"},
        ledger=Ledger(),
    )

    assert result is None


def test_all_ledger_with_records_refuses_token_fallback() -> None:
    class Ledger:
        def all(self):
            return [
                {
                    "action_type": "other.action",
                    "arguments": {"invoice": "INV-001"},
                }
            ]

    result = idemp_mod.resolve_authorization_id(
        "test.action",
        arguments={"invoice": "INV-001"},
        ledger=Ledger(),
    )

    assert result is None


def test_ledger_accessor_exception_refuses_token_fallback() -> None:
    class Ledger:
        def folded(self):
            raise RuntimeError("ledger unavailable")

    result = idemp_mod.resolve_authorization_id(
        "test.action",
        arguments={"invoice": "INV-001"},
        ledger=Ledger(),
    )

    assert result is None


def test_ledger_without_accessor_refuses_token_fallback() -> None:
    result = idemp_mod.resolve_authorization_id(
        "test.action",
        arguments={"invoice": "INV-001"},
        ledger=object(),
    )

    assert result is None


def test_ledger_resolution_exception_falls_back_to_tokens(monkeypatch) -> None:
    original_identity_tokens = idemp_mod.identity_tokens
    calls = 0

    def fail_once(*args, **kwargs):
        nonlocal calls
        calls += 1

        if calls == 1:
            raise RuntimeError("ledger resolution failed")

        return original_identity_tokens(*args, **kwargs)

    monkeypatch.setattr(idemp_mod, "identity_tokens", fail_once)

    result = idemp_mod.resolve_authorization_id(
        "test.action",
        arguments={"invoice": "INV-001"},
        ledger=object(),
    )

    assert result is not None
    assert calls == 2


def test_empty_arguments_produce_no_leaf_tokens() -> None:
    result = idemp_mod.resolve_authorization_id(
        "test.action",
        arguments={},
    )

    assert result is None


def test_empty_canonical_tokens_return_none(monkeypatch) -> None:
    monkeypatch.setattr(idemp_mod, "identity_tokens", lambda *args, **kwargs: {"invoice"})
    monkeypatch.setattr(idemp_mod, "leaf_tokens", lambda tokens: {"invoice"})
    monkeypatch.setattr(idemp_mod, "_canonical_leaf_tokens", lambda tokens: set())

    result = idemp_mod.resolve_authorization_id(
        "test.action",
        arguments={"invoice": "INV-001"},
    )

    assert result is None


def test_authz_superset_derives_rejects_extra_token_with_missing_stem() -> None:
    """An extra token whose stem is not in the subset cannot be derived (#2580)."""
    assert (
        _authz_superset_derives(frozenset({"invoice"}), frozenset({"invoice", "customer"})) is False
    )


def test_authz_superset_derives_rejects_extra_token_with_unknown_suffix() -> None:
    """An extra token with a matching stem but unknown suffix cannot be derived (#2580)."""
    assert (
        _authz_superset_derives(frozenset({"invoice"}), frozenset({"invoice", "invoice.xyz"}))
        is False
    )
