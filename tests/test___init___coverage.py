"""Targeted coverage tests for continuum.benchmark helpers (issues #2306, #2328)."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from continuum.benchmark import MethodResult, _checkpoint_bytes, _to_json


def test_checkpoint_bytes_counts_utf8_bytes_from_canonical_json() -> None:
    checkpoint = SimpleNamespace(canonical_json=lambda: '{"note":"café"}')

    assert _checkpoint_bytes(checkpoint) == len('{"note":"café"}'.encode())


def test_checkpoint_bytes_returns_zero_on_missing_or_failing_canonical_json() -> None:
    assert _checkpoint_bytes(None) == 0
    assert _checkpoint_bytes(object()) == 0

    def broken() -> str:
        raise RuntimeError("serialization failed")

    assert _checkpoint_bytes(SimpleNamespace(canonical_json=broken)) == 0
    assert _checkpoint_bytes(SimpleNamespace(canonical_json=lambda: 123)) == 0


def _make_result() -> MethodResult:
    return MethodResult(
        method="continuum",
        scenario="process_crash",
        documents_total=4,
        documents_processed_unique=4,
        duplicate_work_ratio=0.0,
        side_effects_created=1,
        duplicate_side_effects=0,
        detected_stale=True,
        context_tokens=120,
        full_log_tokens=480,
        compression_ratio=4.0,
        elapsed_seconds=1.5,
    )


def test_to_json_round_trips_single_result() -> None:
    result = _make_result()

    assert json.loads(_to_json([result])) == [result.as_dict()]


def test_to_json_preserves_order_and_none_ratio() -> None:
    first = _make_result()
    second = replace(_make_result(), method="replay", compression_ratio=None)

    parsed = json.loads(_to_json([first, second]))

    assert parsed == [first.as_dict(), second.as_dict()]
    assert parsed[0]["method"] == "continuum"
    assert parsed[1]["method"] == "replay"
    assert parsed[1]["compression_ratio"] is None


def test_to_json_indents_two_spaces() -> None:
    raw = _to_json([_make_result()])

    assert raw.splitlines()[0] == "["
    assert raw.splitlines()[2] == '    "method": "continuum",'


def test_to_json_empty_list_returns_empty_array() -> None:
    assert _to_json([]) == "[]"


def test_to_json_escapes_non_ascii_by_default() -> None:
    result = replace(_make_result(), method="café")

    raw = _to_json([result])

    assert r"caf\u00e9" in raw
    assert json.loads(raw)[0]["method"] == "café"


def test_to_json_propagates_as_dict_failure() -> None:
    def broken() -> dict[str, object]:
        raise RuntimeError("serialization failed")

    with pytest.raises(RuntimeError, match="serialization failed"):
        _to_json([SimpleNamespace(as_dict=broken)])


def test_to_json_propagates_unserializable_value() -> None:
    with pytest.raises(TypeError):
        _to_json([SimpleNamespace(as_dict=lambda: {"value": object()})])
