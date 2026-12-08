"""Tests for the observe hook's payload extraction (``continuum.clienthooks``).

Covers the durable facts a PostToolUse hook extracts from the host's report:
tool name, file path, size and digest, and the optional correlation
identifier that links the observation to a ledger action attempt (#785).

The correlation branches exist on a trust boundary. The hook process runs
inside the host (Claude Code, Cursor, ...), so every value it forwards is
agent-controlled. The hook's own contract forbids it from failing the host
tool call, so a malformed identifier is dropped while the observation is
still recorded, and the strict check stays on the explicit CLI flag (review
of #1680, and the coverage request on #1875).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from continuum.clienthooks import _remove_hooks, install_client_hook, observe_event_payload


def test_valid_correlation_id_is_carried_into_the_observation() -> None:
    """A valid top-level correlation ID is forwarded to the event payload."""
    payload = observe_event_payload(
        {
            "tool_name": "Bash",
            "tool_input": {"command": "make"},
            "correlation_id": "attempt-1",
        }
    )
    assert payload["correlation_id"] == "attempt-1"
    assert payload["tool"] == "Bash"


def test_correlation_id_nested_in_tool_input_is_carried() -> None:
    """A correlation ID nested in ``tool_input`` is read when the top level has none.

    Hosts pass the agent's tool arguments as ``tool_input`` and do not reserve
    a top-level slot for a correlation ID, so the nested read is the path the
    feature actually takes in production.
    """
    payload = observe_event_payload(
        {
            "tool_name": "Write",
            "tool_input": {
                "file_path": "x.py",
                "correlation_id": "attempt-2",
            },
        }
    )
    assert payload["correlation_id"] == "attempt-2"


def test_top_level_correlation_id_wins_over_a_nested_one() -> None:
    """A top-level ID is preferred; the nested one is only a fallback."""
    payload = observe_event_payload(
        {
            "tool_name": "Bash",
            "tool_input": {"command": "make", "correlation_id": "nested"},
            "correlation_id": "top-level",
        }
    )
    assert payload["correlation_id"] == "top-level"


@pytest.mark.parametrize("bad", [42, "", "   ", "x" * 129])
def test_malformed_correlation_id_is_dropped_not_fatal(bad: object) -> None:
    """A malformed agent-supplied ID is dropped while the observation survives.

    The hook must never fail the host tool call (its own contract), and the
    observation is durable evidence regardless of linkage quality.
    """
    payload = observe_event_payload(
        {
            "tool_name": "Write",
            "tool_input": {"file_path": "x.py", "correlation_id": bad},
        }
    )
    assert "correlation_id" not in payload
    assert payload["tool"] == "Write"


def test_observation_without_any_correlation_id_is_unchanged() -> None:
    """An observation with no identifier anywhere is recorded uncorrelated."""
    payload = observe_event_payload({"tool_name": "Write", "tool_input": {"file_path": "x.py"}})
    assert "correlation_id" not in payload
    assert payload["tool"] == "Write"


def test_non_mapping_tool_input_is_not_searched_for_a_correlation_id() -> None:
    """A ``tool_input`` that is not a mapping is skipped, not crashed on."""
    payload = observe_event_payload({"tool_name": "Bash", "tool_input": "make"})
    assert "correlation_id" not in payload
    assert payload["tool"] == "Bash"


def test_file_facts_are_still_recorded_alongside_a_correlation_id(
    tmp_path: Path,
) -> None:
    """Linking an observation does not displace the durable file facts.

    Size and digest describe what is on disk and are what recovery reads; the
    correlation ID is additive metadata on the same event.
    """
    written = tmp_path / "built.log"
    written.write_bytes(b"correlated build output" * 4)
    payload = observe_event_payload(
        {
            "tool_name": "Write",
            "tool_input": {
                "file_path": str(written),
                "correlation_id": "attempt-3",
            },
        }
    )
    assert payload["correlation_id"] == "attempt-3"
    assert payload["path"] == str(written)
    assert payload["bytes"] == len(b"correlated build output" * 4)
    assert payload["sha256"] == hashlib.sha256(b"correlated build output" * 4).hexdigest()


def test_is_managed_hook_rejects_non_string_and_unparsable_commands() -> None:
    from continuum.clienthooks import _is_managed_hook

    assert _is_managed_hook({}, "precompact") is False
    assert _is_managed_hook({"command": 123}, "precompact") is False
    assert _is_managed_hook({"command": 'continuum "unclosed'}, "precompact") is False
    assert _is_managed_hook({"command": "other-tool precompact"}, "precompact") is False
    assert _is_managed_hook({"command": "continuum observe precompact"}, "precompact") is True
    assert (
        _is_managed_hook({"command": "python -m continuum.cli observe precompact"}, "precompact")
        is True
    )


def test_missing_file_records_path_without_size_or_digest(tmp_path: Path) -> None:
    """A path that cannot be read records the path and nothing else.

    The absence is itself evidence; the hook does not guess values.
    """
    payload = observe_event_payload(
        {"tool_name": "Write", "tool_input": {"file_path": str(tmp_path / "gone.log")}}
    )
    assert payload["path"] == str(tmp_path / "gone.log")
    assert "bytes" not in payload
    assert "sha256" not in payload


def test_snapshot_failure_is_swallowed_not_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing snapshot must not fail the observation (lines 234-235).

    The snapshot is best-effort evidence; the durable file facts survive it.
    """
    import continuum.environment.file_snapshot as file_snapshot

    written = tmp_path / "built.log"
    written.write_bytes(b"build output")

    def _boom(path: str, **kwargs: object) -> None:
        raise RuntimeError("snapshot store unavailable")

    monkeypatch.setattr(file_snapshot, "snapshot_file", _boom)
    payload = observe_event_payload(
        {"tool_name": "Write", "tool_input": {"file_path": str(written)}}
    )
    assert payload["path"] == str(written)
    assert payload["bytes"] == len(b"build output")
    assert payload["sha256"] == hashlib.sha256(b"build output").hexdigest()


def test_snapshot_success_still_records_file_facts(tmp_path: Path) -> None:
    """The success path through the snapshot call keeps the file facts."""
    written = tmp_path / "built.log"
    written.write_bytes(b"build output")
    payload = observe_event_payload(
        {"tool_name": "Write", "tool_input": {"file_path": str(written)}}
    )
    assert payload["bytes"] == len(b"build output")
    assert payload["sha256"] == hashlib.sha256(b"build output").hexdigest()


# --- _install_hook malformed settings and skipped groups (#2257) ------------- #


def test_install_hook_rejects_settings_that_are_not_an_object(tmp_path: Path) -> None:
    """A settings file holding valid JSON that is not an object is refused.

    Overwriting it would destroy whatever the operator stored there, so the
    installer raises instead of guessing.
    """
    settings_path = tmp_path / "settings.json"
    settings_path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="does not contain a JSON object"):
        install_client_hook(
            settings_path,
            "continuum observe",
            event_name="PostToolUse",
            matcher="Write|Edit",
        )


def test_install_hook_rejects_a_hooks_section_that_is_not_an_object(
    tmp_path: Path,
) -> None:
    """A ``hooks`` value that is not an object cannot hold hook lists."""
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({"hooks": "not-an-object"}), encoding="utf-8")
    with pytest.raises(ValueError, match="'hooks' is not an object"):
        install_client_hook(
            settings_path,
            "continuum observe",
            event_name="PostToolUse",
            matcher="Write|Edit",
        )


def test_install_hook_rejects_an_event_section_that_is_not_a_list(
    tmp_path: Path,
) -> None:
    """A per-event hooks value that is not a list cannot hold hook groups."""
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(
        json.dumps({"hooks": {"PostToolUse": {"matcher": "Write|Edit"}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="'hooks.PostToolUse' is not a list"):
        install_client_hook(
            settings_path,
            "continuum observe",
            event_name="PostToolUse",
            matcher="Write|Edit",
        )


def test_install_hook_skips_groups_that_do_not_match(tmp_path: Path) -> None:
    """Groups for another matcher — and entries that are not groups at all — are left alone.

    The installer only reads groups shaped like its own; anything else is
    someone else's configuration and stays exactly where it was.
    """
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(
        json.dumps(
            {
                "hooks": {
                    "PostToolUse": [
                        "not-a-group",
                        {
                            "matcher": "Other|Tool",
                            "hooks": [{"type": "command", "command": "something else"}],
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    status = install_client_hook(
        settings_path,
        "continuum observe",
        event_name="PostToolUse",
        matcher="Write|Edit",
    )
    assert status == "installed"
    saved = json.loads(settings_path.read_text(encoding="utf-8"))
    groups = saved["hooks"]["PostToolUse"]
    assert groups[0] == "not-a-group"
    assert groups[1]["hooks"][0]["command"] == "something else"
    assert groups[2] == {
        "matcher": "Write|Edit",
        "hooks": [{"type": "command", "command": "continuum observe"}],
    }


def test_install_hook_skips_a_group_without_a_hooks_list(tmp_path: Path) -> None:
    """A matching group whose ``hooks`` is not a list is skipped, not crashed on.

    The installer appends a fresh group for its own entry instead of trying
    to repair the malformed one.
    """
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(
        json.dumps({"hooks": {"PostToolUse": [{"matcher": "Write|Edit", "hooks": "not-a-list"}]}}),
        encoding="utf-8",
    )
    status = install_client_hook(
        settings_path,
        "continuum observe",
        event_name="PostToolUse",
        matcher="Write|Edit",
    )
    assert status == "installed"
    saved = json.loads(settings_path.read_text(encoding="utf-8"))
    groups = saved["hooks"]["PostToolUse"]
    assert groups[0] == {"matcher": "Write|Edit", "hooks": "not-a-list"}
    assert groups[1] == {
        "matcher": "Write|Edit",
        "hooks": [{"type": "command", "command": "continuum observe"}],
    }


def test_remove_hooks_rejects_unreadable_settings(tmp_path: Path) -> None:
    """A settings file that is not valid JSON is refused, not overwritten.

    Same stance as the installer: a hand-edited file is a statement of
    intent, and silently replacing it would destroy work to save a typo.
    """
    settings_path = tmp_path / "settings.json"
    settings_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="is not valid JSON"):
        _remove_hooks(settings_path, lambda hook: True)


def test_remove_hooks_leaves_non_object_settings_alone(tmp_path: Path) -> None:
    """A settings file holding valid JSON that is not an object has no hooks to remove."""
    settings_path = tmp_path / "settings.json"
    settings_path.write_text("[1, 2]", encoding="utf-8")
    assert _remove_hooks(settings_path, lambda hook: True) is False
    assert settings_path.read_text(encoding="utf-8") == "[1, 2]"


def test_remove_hooks_keeps_groups_it_cannot_parse(tmp_path: Path) -> None:
    """Groups that are not shaped like hook groups survive a removal untouched.

    Only the entries the predicate recognises as ours go; a stray string or
    a group whose ``hooks`` is not a list is someone else's configuration
    and is kept exactly as it was.
    """
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(
        json.dumps(
            {
                "hooks": {
                    "PostToolUse": [
                        "junk-group",
                        {"matcher": "Write|Edit", "hooks": "not-a-list"},
                        {
                            "matcher": "Write|Edit",
                            "hooks": [
                                {"type": "command", "command": "continuum observe"},
                                {"type": "command", "command": "other-tool"},
                            ],
                        },
                    ]
                },
                "other": "keep-me",
            }
        ),
        encoding="utf-8",
    )
    removed = _remove_hooks(settings_path, lambda hook: hook.get("command") == "continuum observe")
    assert removed is True
    saved = json.loads(settings_path.read_text(encoding="utf-8"))
    assert saved["other"] == "keep-me"
    groups = saved["hooks"]["PostToolUse"]
    assert groups[0] == "junk-group"
    assert groups[1] == {"matcher": "Write|Edit", "hooks": "not-a-list"}
    assert groups[2]["hooks"] == [{"type": "command", "command": "other-tool"}]


def test_is_legacy_precompact_hook_recognises_the_hand_written_recipe() -> None:
    """The pre-#449 hand-written recipe is recognised, in both spellings (#2371)."""
    from continuum.clienthooks import _is_legacy_precompact_hook

    assert (
        _is_legacy_precompact_hook({"command": "continuum observe > precompact-resume.json"})
        is True
    )
    assert (
        _is_legacy_precompact_hook({"command": "python -m continuum.cli precompact-verify.json"})
        is True
    )


def test_is_legacy_precompact_hook_rejects_non_string_and_unparsable_commands() -> None:
    """No marker, no continuum call, or an unparsable command is not legacy (#2371)."""
    from continuum.clienthooks import _is_legacy_precompact_hook

    assert _is_legacy_precompact_hook({}) is False
    assert _is_legacy_precompact_hook({"command": 123}) is False
    assert _is_legacy_precompact_hook({"command": 'continuum "precompact-resume.json'}) is False
    assert _is_legacy_precompact_hook({"command": "cat precompact-resume.json"}) is False
    assert _is_legacy_precompact_hook({"command": "continuum observe"}) is False
