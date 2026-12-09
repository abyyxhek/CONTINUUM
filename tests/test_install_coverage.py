"""Pin the ``verify_sdk`` arms in ``install.py`` (#2382).

``verify_sdk`` spawns a fresh interpreter to prove the ``mcp`` extra imports.
Its timeout arm (lines 411-412) had no test: a probe that hangs must report
``(False, "probe timed out")`` instead of hanging the install. The success,
refusal and empty-output arms around it are pinned here too, so the probe's
whole ``(ok, detail)`` contract is covered: a zero exit is ``(True, "")``, a
failed probe reports the last non-blank stderr line, and a silent failure
reports ``"(no output)"``.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import pytest

from continuum.mcp import install as mcp_install


def _completed(returncode: int, stderr: str) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stderr=stderr)


def _fake_run(
    monkeypatch: pytest.MonkeyPatch,
    result: subprocess.CompletedProcess[str] | BaseException,
) -> dict[str, Any]:
    """Replace ``subprocess.run`` with a stub returning (or raising) ``result``.

    Returns the recorded call, so tests can assert what the probe spawned.
    """
    seen: dict[str, Any] = {}

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen["args"] = args
        seen["kwargs"] = kwargs
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    return seen


# --- timeout arm: lines 411-412 -------------------------------------------- #


def test_verify_sdk_timeout_reports_probe_timed_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hanging probe reports the timeout instead of hanging the install."""
    seen = _fake_run(
        monkeypatch,
        subprocess.TimeoutExpired(cmd=[sys.executable, "-c", "import mcp"], timeout=0.5),
    )

    assert mcp_install.verify_sdk("script", timeout=0.5) == (
        False,
        "probe timed out",
    )
    assert seen["args"] == ([sys.executable, "-c", "import mcp"],)
    assert seen["kwargs"] == {"capture_output": True, "text": True, "timeout": 0.5}


def test_verify_sdk_timeout_for_module_form_imports_continuum_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The module form probes ``continuum.mcp`` as well, then times out the same."""
    seen = _fake_run(monkeypatch, subprocess.TimeoutExpired(cmd=["python", "-c", "x"], timeout=0.5))

    assert mcp_install.verify_sdk("module", timeout=0.5) == (
        False,
        "probe timed out",
    )
    assert seen["args"] == ([sys.executable, "-c", "import mcp, continuum.mcp"],)


# --- success path ---------------------------------------------------------- #


def test_verify_sdk_success_script_form(monkeypatch: pytest.MonkeyPatch) -> None:
    """A zero exit is success with an empty detail, for the script form."""
    seen = _fake_run(monkeypatch, _completed(0, ""))

    assert mcp_install.verify_sdk("script") == (True, "")
    assert seen["args"] == ([sys.executable, "-c", "import mcp"],)
    assert seen["kwargs"]["timeout"] == mcp_install.PROBE_TIMEOUT_SECONDS


def test_verify_sdk_success_module_form(monkeypatch: pytest.MonkeyPatch) -> None:
    """A zero exit is success with an empty detail, for the module form."""
    seen = _fake_run(monkeypatch, _completed(0, ""))

    assert mcp_install.verify_sdk("module") == (True, "")
    assert seen["args"] == ([sys.executable, "-c", "import mcp, continuum.mcp"],)


# --- refusal paths --------------------------------------------------------- #


def test_verify_sdk_failure_reports_the_last_stderr_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed probe reports the last non-blank stderr line, not the traceback."""
    stderr = (
        "Traceback (most recent call last):\n"
        '  File "<string>", line 1, in <module>\n'
        "ModuleNotFoundError: No module named 'mcp'\n"
        "\n"
    )
    _fake_run(monkeypatch, _completed(1, stderr))

    assert mcp_install.verify_sdk("script") == (
        False,
        "ModuleNotFoundError: No module named 'mcp'",
    )


def test_verify_sdk_silent_failure_reports_no_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed probe with no stderr at all reports ``"(no output)"``."""
    _fake_run(monkeypatch, _completed(1, ""))

    assert mcp_install.verify_sdk("module") == (False, "(no output)")


def test_verify_sdk_blank_only_stderr_reports_no_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blank-only stderr is silence too: whitespace lines are skipped."""
    _fake_run(monkeypatch, _completed(1, "\n  \n"))

    assert mcp_install.verify_sdk("script") == (False, "(no output)")
