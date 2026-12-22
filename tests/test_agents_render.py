"""Fallback coverage for continuum.agents.render (issue #2540)."""

from __future__ import annotations

from continuum.agents.render import (
    GENERATED_MARKER,
    fingerprint_of,
    normalize_source,
    render,
    source_digest,
)
from continuum.agents.targets import InstructionTarget


def test_normalize_source_strips_trailing_blank_lines_and_handles_empty() -> None:
    assert normalize_source("hello\n\n\n") == "hello\n"
    assert normalize_source("\n\n") == "\n"
    assert normalize_source("") == "\n"


def test_render_with_and_without_frontmatter() -> None:
    target_with_fm = InstructionTarget(
        id="custom",
        path=".cursor/rules/custom.mdc",
        summary="custom rule target",
        frontmatter=(("description", "Custom instructions"), ("alwaysApply", "true")),
    )
    output = render(target_with_fm, "Rule body\n", command="continuum agents render")
    assert output.startswith(
        "---\ndescription: Custom instructions\nalwaysApply: true\n---\n"
        f"<!-- {GENERATED_MARKER} -->\n"
    )
    assert output.endswith("\nRule body\n")

    plain_target = InstructionTarget(
        id="plain",
        path="AGENTS.md",
        summary="plain markdown instructions",
        frontmatter=(),
    )
    plain_output = render(plain_target, "Plain body\n", command="continuum agents render")
    assert plain_output.startswith(f"<!-- {GENERATED_MARKER} -->\n")
    assert not plain_output.startswith("---\n")
    assert plain_output.endswith("\nPlain body\n")


def test_fingerprint_of_returns_none_without_marker_or_digest() -> None:
    digest = source_digest("Body text\n")
    marked = f"<!-- {GENERATED_MARKER} -->\n<!-- continuum-source-sha256: {digest} -->\n"
    fingerprint = fingerprint_of(marked)
    assert fingerprint is not None
    assert fingerprint.source_sha256 == digest
    assert fingerprint_of(marked.replace(GENERATED_MARKER, "")) is None
    only_marker = (
        f"<!-- {GENERATED_MARKER} -->\n<!-- Generated file. Do not edit by hand. -->\nBody text\n"
    )
    assert fingerprint_of(only_marker) is None
