"""Targeted coverage tests for ``continuum.actions.idempotency._canonical_leaf_tokens`` (#2372).

``_canonical_leaf_tokens`` collapses derived renderings of an authorization
token so equivalent spellings hash identically: a ``readme.md`` next to a
bare ``readme`` is the same token twice, and so is ``INV-001.sent`` next to
``INV-001``. An empty set has nothing to collapse.
"""

from __future__ import annotations

from continuum.actions.idempotency import _canonical_leaf_tokens


def test_an_empty_token_set_is_returned_unchanged() -> None:
    """Nothing to collapse: the empty set passes through untouched."""
    assert _canonical_leaf_tokens(frozenset()) == frozenset()


def test_a_derived_rendering_collapses_onto_its_bare_stem() -> None:
    """``readme.md`` beside ``readme`` is the same token twice."""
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
