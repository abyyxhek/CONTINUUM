"""In-process checks for a corpus entry that wrongly expects rejection."""

from dataclasses import replace

import pytest

from continuum.recovery.conformance import check_fixture, corpus_summary, load_corpus


@pytest.mark.parametrize("name", ["current-valid", "legacy-no-evidence"])
def test_valid_contract_cannot_be_declared_invalid(name: str) -> None:
    fixture = next(case for case in load_corpus() if case.name == name)
    original = check_fixture(fixture)
    assert original.passed

    result = check_fixture(replace(fixture, expected_verified=False))

    assert not result.passed
    assert result.fixture == name
    assert "expects verified=False" in result.detail
    assert "does match its stored hash" in result.detail

    summary = corpus_summary([original, result])
    assert summary["failed"] == 1
    assert summary["by_category"][fixture.category] == {"passed": 1, "failed": 1}
