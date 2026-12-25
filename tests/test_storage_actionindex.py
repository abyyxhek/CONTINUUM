"""Targeted coverage tests for continuum.storage.actionindex (issue #2538)."""

from __future__ import annotations

from datetime import UTC, datetime

from continuum.events import EventType
from continuum.storage.actionindex import (
    ACTION_EVENT_TYPES,
    index_entry_from_payload,
    index_order_for,
)

_ACTION_EVENT = next(iter(ACTION_EVENT_TYPES))


def test_index_order_for_handles_naive_aware_and_iso_strings() -> None:
    naive = datetime(2026, 1, 2, 3, 4, 5, 123456)
    aware = datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=UTC)
    assert index_order_for(naive) == index_order_for(aware)
    assert index_order_for("2026-01-02T03:04:05.123456+00:00") == index_order_for(aware)


def test_index_entry_from_payload_rejects_non_action_and_malformed_inputs() -> None:
    assert index_entry_from_payload(EventType.RUN_STARTED, {"key": "k", "action": {}}) is None
    assert index_entry_from_payload(_ACTION_EVENT, {"key": "", "action": {}}) is None
    assert index_entry_from_payload(_ACTION_EVENT, {"key": "k", "action": "bad"}) is None

    unserializable = {"key": "k1", "action": {"run_id": "r1", "bad": {1, 2}}}
    assert index_entry_from_payload(_ACTION_EVENT, unserializable) is None


def test_index_entry_from_payload_extracts_valid_and_rendered_memory_key() -> None:
    plain = index_entry_from_payload(
        _ACTION_EVENT,
        {
            "key": "digest_1",
            "rendered_key": "not_a_memory_key",
            "action": {"run_id": "run_1", "action_id": "act_1", "status": "completed"},
        },
    )
    assert plain is not None
    assert plain[0] == "digest_1"
    assert plain[1] == "run_1"
    assert plain[2] == "act_1"
    assert plain[3] == "completed"
    assert plain[5] is None

    mem = index_entry_from_payload(
        _ACTION_EVENT,
        {
            "key": "digest_2",
            "rendered_key": "memory:user:pref",
            "action": {"run_id": "run_2", "action_id": "act_2", "status": "claimed"},
        },
    )
    assert mem is not None
    assert mem[5] == "memory:user:pref"
