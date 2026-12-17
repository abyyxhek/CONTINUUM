"""Diagnostics for missing, invalid and unreadable escalation policies."""

from pathlib import Path

import pytest

from continuum.recovery.escalation import (
    DEFAULT_ESCALATION_POLICY,
    EscalationPolicyError,
    load_escalation_policy,
)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("not JSON", "not valid JSON"),
        ("[]", "expected a JSON object"),
        ('{"hourly_prompt_cap": 0}', "'hourly_prompt_cap' must be an integer >= 1"),
        ('{"hourly_prompt_cap": true}', "'hourly_prompt_cap' must be an integer >= 1"),
        ('{"batch_window_seconds": -1}', "'batch_window_seconds' must be an integer >= 0"),
        ('{"blast_radius_threshold": 2}', "'blast_radius_threshold' must be within"),
        ('{"risk_weights": []}', "'risk_weights' must be an object"),
        ('{"risk_weights": {" ": 0.5}}', "risk weight keys must be non-empty strings"),
        ('{"risk_weights": {"email": "high"}}', "risk_weights['email'] must be a number"),
    ],
)
def test_invalid_policy_names_the_resolved_file_and_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, reason: str
) -> None:
    monkeypatch.chdir(tmp_path)
    path = Path("escalation.json")
    path.write_text(body, encoding="utf-8")

    with pytest.raises(EscalationPolicyError) as error:
        load_escalation_policy(path)

    assert str(path.resolve()) in str(error.value)
    assert reason in str(error.value)


def test_invalid_utf8_raises_a_decode_error_before_json_parsing(tmp_path: Path) -> None:
    path = tmp_path / "escalation.json"
    path.write_bytes(b'{"risk_weights": {"\xff": 0.5}}')

    # The loader currently lets decoding errors escape without the policy path.
    with pytest.raises(UnicodeDecodeError):
        load_escalation_policy(path)


def test_missing_policy_uses_defaults_without_creating_a_file(tmp_path: Path) -> None:
    path = tmp_path / "absent.json"
    assert load_escalation_policy(path) == DEFAULT_ESCALATION_POLICY
    assert not path.exists()
