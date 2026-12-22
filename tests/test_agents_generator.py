"""Tests for ``continuum.agents.generator`` (issue #2539)."""

from __future__ import annotations

from pathlib import Path

import pytest

from continuum.agents.generator import (
    DEFAULT_SOURCE,
    REGENERATE_COMMAND,
    CheckResult,
    InstallResult,
    check,
    install,
    remove,
    resolve_source,
)
from continuum.agents.render import GENERATED_MARKER, source_digest
from continuum.agents.targets import TARGETS, InstructionTarget

SAMPLE_SOURCE = "# Rules\n\n- verify changes before committing\n"


@pytest.fixture
def source_file(tmp_path: Path) -> Path:
    path = tmp_path / "source.md"
    path.write_text(SAMPLE_SOURCE, encoding="utf-8")
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    project = tmp_path / "repo"
    project.mkdir()
    return project


def test_resolve_source_uses_default_when_none() -> None:
    path, text = resolve_source(None)
    assert path == DEFAULT_SOURCE
    assert text == DEFAULT_SOURCE.read_text(encoding="utf-8")


def test_resolve_source_reads_custom_file(source_file: Path) -> None:
    path, text = resolve_source(source_file)
    assert path == source_file
    assert text == SAMPLE_SOURCE


def test_resolve_source_rejects_missing_or_directory_path(tmp_path: Path) -> None:
    missing = tmp_path / "missing.md"
    with pytest.raises(FileNotFoundError, match="instruction source not found"):
        resolve_source(missing)

    directory = tmp_path / "dir"
    directory.mkdir()
    with pytest.raises(FileNotFoundError, match="instruction source not found"):
        resolve_source(directory)


def test_install_creates_nested_parents_and_accepts_target_object(
    root: Path, source_file: Path
) -> None:
    custom = InstructionTarget(
        id="custom",
        path="nested/dir/RULES.md",
        summary="custom instruction target",
    )
    created = install(custom, root=root, source=source_file)
    assert created == InstallResult(custom, root / "nested/dir/RULES.md", "installed")
    assert created.path.is_file()

    repeated = install(custom, root=root, source=source_file)
    assert repeated == InstallResult(custom, created.path, "present")


def test_install_updates_when_source_changes_or_managed_body_differs(
    root: Path, source_file: Path
) -> None:
    first = install("claude", root=root, source=source_file)
    assert first.status == "installed"

    # Editing the managed body preserves the fingerprint, so reinstall repairs it.
    first.path.write_text(
        first.path.read_text(encoding="utf-8") + "\nextra local line\n",
        encoding="utf-8",
    )
    repaired = install("claude", root=root, source=source_file)
    assert repaired.status == "updated"
    assert check("claude", root=root, source=source_file).state == "current"

    # Updating the source changes the expected digest and triggers regeneration.
    source_file.write_text(SAMPLE_SOURCE + "- second rule\n", encoding="utf-8")
    updated = install("claude", root=root, source=source_file)
    assert updated.status == "updated"
    assert check("claude", root=root, source=source_file).state == "current"


@pytest.mark.parametrize(
    "content",
    [
        "# existing human instructions\n",
        "",
        f"# notes mentioning {GENERATED_MARKER} without a sha256 digest\n",
    ],
)
def test_install_refuses_to_overwrite_unmanaged_target(
    root: Path, source_file: Path, content: str
) -> None:
    destination = root / TARGETS["agents"].path
    destination.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="refusing to overwrite") as exc_info:
        install("agents", root=root, source=source_file)

    assert REGENERATE_COMMAND in str(exc_info.value)
    assert destination.read_text(encoding="utf-8") == content


def test_install_missing_source_raises_without_creating_target(root: Path, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="instruction source not found"):
        install("agents", root=root, source=tmp_path / "absent.md")
    assert not (root / TARGETS["agents"].path).exists()


def test_remove_only_deletes_fingerprinted_targets(root: Path, source_file: Path) -> None:
    assert remove("agents", root=root) is False

    handwritten = root / TARGETS["agents"].path
    handwritten.write_text("# handwritten\n", encoding="utf-8")
    assert remove("agents", root=root) is False
    assert handwritten.exists()

    impostor = root / TARGETS["gemini"].path
    impostor.write_text(f"# {GENERATED_MARKER} only\n", encoding="utf-8")
    assert remove("gemini", root=root) is False
    assert impostor.exists()

    target = TARGETS["claude"]
    installed = install(target, root=root, source=source_file)
    assert remove(target, root=root) is True
    assert not installed.path.exists()
    assert remove(target, root=root) is False


def test_check_reports_absent_unmanaged_current_and_both_drift_reasons(
    root: Path, source_file: Path
) -> None:
    target = TARGETS["claude"]
    destination = root / target.path

    assert check(target, root=root, source=source_file) == CheckResult(
        target, destination, "absent", "not generated"
    )

    destination.write_text("# human file\n", encoding="utf-8")
    assert check(target, root=root, source=source_file) == CheckResult(
        target, destination, "unmanaged", "exists but was not written by this generator"
    )
    destination.unlink()

    install(target, root=root, source=source_file)
    assert check(target, root=root, source=source_file) == CheckResult(
        target, destination, "current", "matches the source"
    )

    original_text = destination.read_text(encoding="utf-8")
    destination.write_text(original_text + "\nmanual tweak\n", encoding="utf-8")
    edited_drift = check(target, root=root, source=source_file)
    assert edited_drift.state == "drifted"
    assert "source digest still matches, but the body was edited by hand" in edited_drift.detail
    assert f"{REGENERATE_COMMAND} --target {target.id}" in edited_drift.detail

    destination.write_text(original_text, encoding="utf-8")
    old_digest = source_digest(SAMPLE_SOURCE)
    new_source = SAMPLE_SOURCE + "- newly added rule\n"
    new_digest = source_digest(new_source)
    source_file.write_text(new_source, encoding="utf-8")

    source_drift = check(target, root=root, source=source_file)
    assert source_drift.state == "drifted"
    assert (
        f"the source changed since this was rendered ({old_digest[:12]} vs {new_digest[:12]})"
        in source_drift.detail
    )
    assert f"{REGENERATE_COMMAND} --target {target.id}" in source_drift.detail


def test_unknown_target_id_raises_key_error(root: Path, source_file: Path) -> None:
    with pytest.raises(KeyError):
        install("nonexistent-target", root=root, source=source_file)
    with pytest.raises(KeyError):
        remove("nonexistent-target", root=root)
    with pytest.raises(KeyError):
        check("nonexistent-target", root=root, source=source_file)
