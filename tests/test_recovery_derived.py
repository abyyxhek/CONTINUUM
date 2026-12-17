"""Origin parsing fallbacks in recovery/derived.py (issue #2534).

``derived_label`` and ``is_derived_unverified`` read ``derived_origin``
from an untrusted payload. A missing key and an unparseable value must
both be treated as unverified: the ``except ValueError`` arm is what
stops a corrupt stamp being reported as verified provenance.
"""

from __future__ import annotations

from typing import Any

import pytest

from continuum.models import Origin
from continuum.recovery.derived import derived_label, is_derived_unverified

MISSING_LABEL = "unverified (derived from unverified sources)"


@pytest.mark.parametrize("payload", [{}, {"derived_origin": None}, {"other": "human"}])
def test_missing_origin_is_unverified(payload: dict[str, Any]) -> None:
    assert derived_label(payload) == MISSING_LABEL
    assert is_derived_unverified(payload) is True


@pytest.mark.parametrize("raw", ["", "not-an-origin", "HUMAN", "deterministic "])
def test_unparseable_origin_is_unverified(raw: str) -> None:
    payload = {"derived_origin": raw}
    assert derived_label(payload) == MISSING_LABEL
    assert is_derived_unverified(payload) is True


@pytest.mark.parametrize(
    "origin", [Origin.LLM, Origin.EXTERNAL_AGENT, Origin.IMPORTED]
)
def test_self_certified_origin_is_unverified(origin: Origin) -> None:
    payload = {"derived_origin": origin.value}
    assert derived_label(payload) == f"unverified (derived from {origin.value})"
    assert is_derived_unverified(payload) is True


@pytest.mark.parametrize(
    "origin", [Origin.DETERMINISTIC, Origin.HUMAN, Origin.EXTERNAL_MONITOR]
)
def test_trusted_origin_is_verified(origin: Origin) -> None:
    payload = {"derived_origin": origin.value}
    assert derived_label(payload) == f"derived from {origin.value}"
    assert is_derived_unverified(payload) is False


def test_every_origin_value_round_trips() -> None:
    for origin in Origin:
        payload = {"derived_origin": origin.value}
        assert is_derived_unverified(payload) is origin.self_certified
