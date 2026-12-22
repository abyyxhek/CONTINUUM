"""Coverage for recovery contract verification refusals and rendering (issue #2542)."""

from __future__ import annotations

import pytest

from continuum.models import RecoveryContract, RecoverySafety
from continuum.recovery.contract import (
    _spec_for_version,
    contract_digest,
    render_contract,
    seal_contract,
    verify_contract_detailed,
)


def _sample_contract(**overrides: object) -> RecoveryContract:
    defaults: dict[str, object] = {
        "run_id": "run_test_1",
        "checkpoint_version": 2,
        "contract_version": 1,
        "recovery_status": RecoverySafety.SAFE_TO_RESUME,
        "verified": ["git:main"],
        "reason": "all components verified",
        "evidence": ["git:main: clean"],
    }
    defaults.update(overrides)
    return RecoveryContract(**defaults)  # type: ignore[arg-type]


def test_verify_contract_detailed_refuses_unsealed_contract() -> None:
    contract = _sample_contract(integrity_hash=None)
    result = verify_contract_detailed(contract)
    assert result.verified is False
    assert result.version == 1
    assert "no integrity hash" in result.reason


def test_verify_contract_detailed_refuses_unsupported_version() -> None:
    contract = _sample_contract(contract_version=99, integrity_hash="deadbeef")
    result = verify_contract_detailed(contract)
    assert result.verified is False
    assert result.version == 99
    assert "unsupported contract version 99" in result.reason
    assert "[0, 1]" in result.reason


def test_spec_for_unknown_version_raises_key_error() -> None:
    with pytest.raises(KeyError, match="unknown contract version 42"):
        _spec_for_version(42)


def test_verify_contract_detailed_handles_current_legacy_and_tampered() -> None:
    sealed = seal_contract(_sample_contract())
    ok = verify_contract_detailed(sealed)
    assert ok.verified is True
    assert ok.version == 1
    assert ok.tried_versions == (1, 0)
    assert "declared version" in ok.reason

    legacy_base = _sample_contract(contract_version=1)
    legacy_sealed = legacy_base.model_copy(
        update={"integrity_hash": contract_digest(legacy_base, 0)}
    )
    legacy_ok = verify_contract_detailed(legacy_sealed)
    assert legacy_ok.verified is True
    assert legacy_ok.version == 0
    assert legacy_ok.tried_versions == (1, 0)
    assert "legacy version 0" in legacy_ok.reason

    tampered = sealed.model_copy(update={"reason": "tampered"})
    bad = verify_contract_detailed(tampered)
    assert bad.verified is False
    assert bad.version == 1
    assert bad.tried_versions == (1, 0)
    assert "integrity hash does not match" in bad.reason


def test_render_contract_covers_fallbacks_and_optional_sections() -> None:
    safe = _sample_contract(next_allowed_action=None)
    rendered_safe = render_contract(safe)
    assert "next_allowed:      continue" in rendered_safe
    assert "verified:          git:main" in rendered_safe

    gated = _sample_contract(
        recovery_status=RecoverySafety.REQUIRES_HUMAN,
        verified=[],
        invalidated=["file:app.py"],
        required_actions=["inspect app.py"],
        next_allowed_action=None,
        triggering_risks=["risk-1"],
        reason="needs review",
        evidence=["file:app.py: modified"],
        post_checkpoint_observations=[
            {"status": "changed", "path": "app.py", "tool": "Edit", "sequence": 7},
            {"truncated": True, "omitted": 3},
        ],
    )
    rendered_gated = render_contract(gated)
    assert "next_allowed:      none (settle required_actions first)" in rendered_gated
    assert "invalidated:       file:app.py" in rendered_gated
    assert "required_actions:\n  - inspect app.py" in rendered_gated
    assert "triggering_risks:\n  - risk-1" in rendered_gated
    assert "files changed since last checkpoint:" in rendered_gated
    assert "[changed] app.py (Edit, seq 7)" in rendered_gated
    assert "... 3 earlier observation(s) omitted" in rendered_gated
