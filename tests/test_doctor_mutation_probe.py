"""Failure paths of the mutation-access probe in ``mcp/doctor.py`` (#2227).

``_check_mutation_access`` spawns the server and reads the verdict off the
wire. The healthy and refused paths already have tests in
``tests/test_mcp_doctor.py``; what was missing was everything that can go
wrong before a verdict exists: a binary that cannot be spawned, a server
that goes silent after the handshake, and a tool error that is neither a
refusal nor a downstream failure. All three must warn, never pass.

The spawn helpers are minimal copies of the ones in ``test_mcp_doctor.py``;
the registration is built the same way, so the probe reads a real file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from continuum.mcp.doctor import _check_mutation_access, _scripts_dir, find_registration

#: The venv's script directory, taken from the function under test.
SCRIPTS_DIR = _scripts_dir()


def _isolated_home(monkeypatch: Any, tmp_path: Path) -> Path:
    """Point ``~`` at an empty directory so only the cwd can hold a registration."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


def _write_registration(
    directory: Path, baked: str | None, *, host_file: str = ".mcp.json"
) -> Path:
    """A project-scope registration baking ``baked`` (as ``mcp install`` writes)."""
    entry: dict[str, Any] = {
        "type": "stdio",
        "command": str(SCRIPTS_DIR / "continuum-mcp"),
        "args": ["--db", str(directory / "continuum.db")],
    }
    if baked is not None:
        entry["env"] = {"CONTINUUM_MCP_MUTATING_CLIENTS": baked}
    path = directory / host_file
    path.write_text(
        json.dumps({"mcpServers": {"continuum-mcp": entry}}, indent=2), encoding="utf-8"
    )
    return path


def _fake_server(body: str) -> list[str]:
    """An argv whose stdout speaks whatever protocol failure ``body`` enacts."""
    return [sys.executable, "-c", body]


def _answering_server(answer: str) -> list[str]:
    """A server that handshakes, then answers ``tools/call`` with ``answer``."""
    body = (
        "import json, sys\n"
        "def send(obj):\n"
        "    sys.stdout.write(json.dumps(obj) + '\\n')\n"
        "    sys.stdout.flush()\n"
        "while True:\n"
        "    line = sys.stdin.readline()\n"
        "    if not line:\n"
        "        break\n"
        "    request = json.loads(line)\n"
        "    if 'id' not in request:\n"
        "        continue  # notifications get silence, like the real server\n"
        "    if request['method'] == 'initialize':\n"
        "        result = {'serverInfo': {'name': 'fake', 'version': '1'},\n"
        "                  'protocolVersion': '2024-11-05', 'capabilities': {}}\n"
        "    elif request['method'] == 'tools/call':\n"
        "        result = {'content': [{'type': 'text', 'text': " + repr(answer) + "}],\n"
        "                  'isError': True}\n"
        "    else:\n"
        "        result = {}\n"
        "    send({'jsonrpc': '2.0', 'id': request['id'], 'result': result})\n"
    )
    return _fake_server(body)


def _registration(monkeypatch: Any, tmp_path: Path) -> dict[str, Any]:
    _isolated_home(monkeypatch, tmp_path)
    _write_registration(tmp_path, "cursor")
    registration = find_registration(tmp_path)
    assert registration is not None
    return registration


def test_a_missing_probe_binary_warns_on_both_checks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A binary that cannot be spawned is a warning, not a verdict."""
    registration = _registration(monkeypatch, tmp_path)
    client, permission = _check_mutation_access(
        ["continuum-mcp-doctor-no-such-binary"], registration, 5.0
    )

    assert client["status"] == "warn"
    assert permission["status"] == "warn"
    assert (
        "spawning continuum-mcp-doctor-no-such-binary for the authorization probe failed"
        in client["detail"]
    )
    assert "the mutating tool was not called" in permission["detail"]
    assert permission["authorized"] is None


def test_a_server_silent_after_the_handshake_warns_on_both_checks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Answering initialize and then exiting leaves no verdict to report."""
    body = (
        "import json, sys\n"
        "req = json.loads(sys.stdin.readline())\n"
        "sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': "
        "{'serverInfo': {'name': 'fake', 'version': '1'}, "
        "'protocolVersion': '2024-11-05', 'capabilities': {}}}) + '\\n')\n"
        "sys.stdout.flush()\n"
    )
    registration = _registration(monkeypatch, tmp_path)
    client, permission = _check_mutation_access(_fake_server(body), registration, 2.0)

    assert client["status"] == "warn"
    assert permission["status"] == "warn"
    assert "the server never answered the continuum_record_progress call" in client["detail"]
    assert "the server never answered the continuum_record_progress call" in permission["detail"]
    assert permission["authorized"] is None


def test_an_unrecognised_tool_error_warns_instead_of_passing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An error that is neither a refusal nor a downstream failure warns."""
    registration = _registration(monkeypatch, tmp_path)
    answer = "Error executing tool continuum_record_progress: unexpected failure mode"
    client, permission = _check_mutation_access(_answering_server(answer), registration, 5.0)

    assert client["status"] == "warn"
    assert permission["status"] == "warn"
    assert "neither an authorization nor a downstream refusal" in client["detail"]
    assert permission["authorized"] is None
