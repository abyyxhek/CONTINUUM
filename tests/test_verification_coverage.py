"""Pin the second-model config parser's arms in verification.py (#2222).

``parse_second_model_config`` turns the raw ``second_model`` mapping from
``gate.json`` into a ``SecondModelConfig``: an already-built config passes
through untouched, a minimal mapping takes the documented defaults, and a full
mapping is trimmed and lowercased on the way in. Every malformed field is
refused with a ``ValueError`` naming the ``location`` and the field, so a
broken registry fails closed at load time instead of half-loading: non-object
roots, blank providers, non-string or blank models (unless a verifier callable
stands in for the model), non-number or out-of-range temperatures, unknown
fallbacks, non-number or non-positive timeouts, and blank ``endpoint``,
``api_key_env`` or ``primary_model`` strings.
"""

from __future__ import annotations

import pytest

from continuum.adapters.verification import (
    SecondModelConfig,
    parse_second_model_config,
    resolve_verifier,
)


def test_an_already_built_config_passes_through() -> None:
    config = SecondModelConfig(model="gpt-4o-mini")
    assert parse_second_model_config(config) is config


def test_a_full_mapping_is_trimmed_and_lowercased() -> None:
    config = parse_second_model_config(
        {
            "provider": "  Anthropic  ",
            "model": "  claude-haiku-4-5  ",
            "temperature": 0.5,
            "fallback": "fail_open",
            "endpoint": "  https://internal.example/v1/messages  ",
            "api_key_env": "  VERIFIER_KEY  ",
            "timeout": 30,
            "primary_model": "  gpt-4o  ",
        }
    )
    assert config == SecondModelConfig(
        provider="anthropic",
        model="claude-haiku-4-5",
        temperature=0.5,
        fallback="fail_open",
        endpoint="https://internal.example/v1/messages",
        api_key_env="VERIFIER_KEY",
        timeout=30.0,
        primary_model="gpt-4o",
    )


def test_a_minimal_mapping_takes_the_documented_defaults() -> None:
    assert parse_second_model_config({"model": "gpt-4o-mini"}) == SecondModelConfig(
        model="gpt-4o-mini"
    )


def test_a_non_object_root_is_refused() -> None:
    with pytest.raises(ValueError, match="second_model: must be an object"):
        parse_second_model_config(["not", "an", "object"])


def test_the_refusals_name_the_given_location() -> None:
    with pytest.raises(ValueError, match=r"gate\.json: second_model: 'provider'"):
        parse_second_model_config({"provider": ""}, location="gate.json: second_model")


def test_a_blank_or_non_string_provider_is_refused() -> None:
    for bad in (7, "   "):
        with pytest.raises(ValueError, match="'provider' must be a non-empty string"):
            parse_second_model_config({"provider": bad})


def test_a_non_string_model_is_refused() -> None:
    with pytest.raises(ValueError, match="'model' must be a string"):
        parse_second_model_config({"model": 7})


def test_an_empty_model_is_refused_without_a_verifier() -> None:
    with pytest.raises(ValueError, match="'model' must be non-empty when no verifier"):
        parse_second_model_config({"model": ""})


def test_a_resolvable_verifier_stands_in_for_a_missing_model() -> None:
    config = parse_second_model_config({"model": "", "verifier": "math:ceil"})
    assert config.model == ""
    assert config.verifier == "math:ceil"


def test_a_bool_or_non_number_temperature_is_refused() -> None:
    for bad in (True, "warm", None):
        with pytest.raises(ValueError, match=r"'temperature' must be a number in"):
            parse_second_model_config({"model": "m", "temperature": bad})


def test_an_out_of_range_or_non_finite_temperature_is_refused() -> None:
    for bad in (-0.1, 2.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match=r"'temperature' must be finite and in"):
            parse_second_model_config({"model": "m", "temperature": bad})


def test_both_temperature_bounds_are_accepted() -> None:
    assert parse_second_model_config({"model": "m", "temperature": 0.0}).temperature == 0.0
    assert parse_second_model_config({"model": "m", "temperature": 2.0}).temperature == 2.0


def test_an_unknown_or_non_string_fallback_is_refused() -> None:
    for bad in ("fail_sometimes", 3, None):
        with pytest.raises(ValueError, match=r"'fallback' must be one of"):
            parse_second_model_config({"model": "m", "fallback": bad})


def test_a_bool_or_non_number_timeout_is_refused() -> None:
    for bad in (False, "soon", None):
        with pytest.raises(ValueError, match="'timeout' must be a positive number"):
            parse_second_model_config({"model": "m", "timeout": bad})


def test_a_zero_negative_or_non_finite_timeout_is_refused() -> None:
    for bad in (0, -1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="'timeout' must be > 0"):
            parse_second_model_config({"model": "m", "timeout": bad})


def test_a_fractional_timeout_is_accepted() -> None:
    assert parse_second_model_config({"model": "m", "timeout": 0.5}).timeout == 0.5


def test_a_blank_or_non_string_endpoint_is_refused() -> None:
    for bad in (7, "   "):
        with pytest.raises(ValueError, match="'endpoint' must be a non-empty URL string"):
            parse_second_model_config({"model": "m", "endpoint": bad})


def test_a_blank_or_non_string_api_key_env_is_refused() -> None:
    for bad in (7, "   "):
        with pytest.raises(
            ValueError, match="'api_key_env' must be a non-empty environment variable name"
        ):
            parse_second_model_config({"model": "m", "api_key_env": bad})


def test_a_blank_or_non_string_primary_model_is_refused() -> None:
    for bad in (7, "   "):
        with pytest.raises(
            ValueError, match="'primary_model' must be a non-empty string when provided"
        ):
            parse_second_model_config({"model": "m", "primary_model": bad})


def test_a_callable_verifier_is_returned_unchanged() -> None:
    """A callable spec is already a verifier; resolving it is a no-op (#2370)."""

    def _verifier(text: str) -> bool:
        return text == "ok"

    assert resolve_verifier(_verifier) is _verifier


def test_a_missing_verifier_resolves_to_no_verifier() -> None:
    """``None`` means no verification hook, not an error (#2370)."""
    assert resolve_verifier(None) is None


def test_a_non_string_or_blank_verifier_is_refused() -> None:
    """Only a callable or a dotted path can name a verifier (#2370)."""
    for bad in (42, "", "   "):
        with pytest.raises(ValueError, match="must be a dotted path or callable"):
            resolve_verifier(bad)


def test_a_colon_path_resolves_the_named_callable() -> None:
    """The ``pkg.mod:fn`` spelling resolves to the named callable (#2370)."""
    assert resolve_verifier("continuum.adapters.verification:resolve_verifier") is resolve_verifier


def test_a_dotted_path_resolves_the_named_callable() -> None:
    """The ``pkg.mod.fn`` spelling resolves to the named callable (#2370)."""
    assert resolve_verifier("continuum.adapters.verification.resolve_verifier") is resolve_verifier


def test_a_path_with_an_empty_module_or_attribute_is_refused() -> None:
    """A path missing either half names nothing at all (#2370)."""
    for bad in (".resolve_verifier", "continuum.adapters.verification."):
        with pytest.raises(ValueError, match="must be 'pkg.mod:fn' or 'pkg.mod.fn'"):
            resolve_verifier(bad)


def test_an_unresolvable_path_is_refused() -> None:
    """A missing module or a missing attribute fails closed (#2370)."""
    with pytest.raises(ValueError, match="cannot resolve verifier"):
        resolve_verifier("continuum.adapters.no_such_module:fn")
    with pytest.raises(ValueError, match="cannot resolve verifier"):
        resolve_verifier("continuum.adapters.verification:no_such_name")


def test_a_resolved_non_callable_is_refused() -> None:
    """Resolving to something that cannot be called is not a verifier (#2370)."""
    with pytest.raises(ValueError, match="is not callable"):
        resolve_verifier("os:path")
