"""Targeted coverage tests for continuum.adapters.verification.parse_consensus_response (issue #2434)."""

from __future__ import annotations

import pytest

from continuum.adapters.verification import parse_consensus_response


def test_parse_consensus_response_rejects_unsupported_type_and_non_object() -> None:
    with pytest.raises(ValueError, match="unsupported consensus response type"):
        parse_consensus_response(123)

    with pytest.raises(ValueError, match="consensus response must be a JSON object"):
        parse_consensus_response('["not", "an", "object"]')


def test_parse_consensus_response_requires_boolean_agreed_and_default_reasons() -> None:
    with pytest.raises(ValueError, match="missing boolean 'agreed'"):
        parse_consensus_response({"agreed": "yes"})

    agreed = parse_consensus_response({"agreed": True, "reason": "   "})
    assert agreed.reason == "second model agreed"
    assert agreed.status == "agreed"

    disagreed = parse_consensus_response({"agreed": False})
    assert disagreed.reason == "second model flagged an issue"
    assert disagreed.status == "disagreed"


@pytest.mark.parametrize("bad_conf", [True, "high", -0.1, 1.5, float("nan")])
def test_parse_consensus_response_rejects_invalid_confidence(bad_conf: object) -> None:
    with pytest.raises(ValueError, match="'confidence' must be "):
        parse_consensus_response({"agreed": True, "confidence": bad_conf})
