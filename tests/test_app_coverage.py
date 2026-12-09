"""Coverage pins for `_run.inner` in tui/app.py (#2329).

`_run` is two lines of glue: it defines `inner`, which builds a `TuiApp`
and hands it to the real `_driver`, and returns whatever `curses.wrapper`
returns. The tests pin that wiring with a fake curses whose wrapper really
invokes the callback, a stubbed `_driver` that records what it was handed,
and the real driver for the end-to-end success path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from continuum.cli import ExitCode
from continuum.models import Run
from continuum.storage import SQLiteStorage
from continuum.tui.app import TuiApp, _run


class _FakeScreen:
    """Records what the driver draws and replays a fixed key script."""

    def __init__(self, keys: list[int]) -> None:
        self._keys = list(keys)
        self.lines: list[tuple[int, str]] = []

    def keypad(self, on: bool) -> None:
        return None

    def timeout(self, ms: int) -> None:
        return None

    def erase(self) -> None:
        self.lines = []

    def getmaxyx(self) -> tuple[int, int]:
        return (24, 80)

    def addnstr(self, y: int, x: int, text: str, n: int, attr: int = 0) -> None:
        self.lines.append((y, text[:n]))

    def refresh(self) -> None:
        return None

    def getch(self) -> int:
        return self._keys.pop(0) if self._keys else ord("q")


class _FakeCurses:
    """Just enough curses for `_run`: constants plus a wrapper that runs inner."""

    KEY_UP = 259
    KEY_DOWN = 258
    KEY_LEFT = 260
    KEY_RIGHT = 261
    KEY_ENTER = 343
    KEY_RESIZE = 410
    KEY_BACKSPACE = 263
    A_BOLD = 1
    A_REVERSE = 2

    class error(Exception):
        pass

    def __init__(self, screen: _FakeScreen | None = None) -> None:
        self.screen = screen if screen is not None else _FakeScreen([])
        self.wrapped: list[Any] = []

    @staticmethod
    def curs_set(visible: int) -> None:
        return None

    def wrapper(self, func: Any) -> int:
        self.wrapped.append(func)
        return func(self.screen)


class _RefusingCurses(_FakeCurses):
    """A wrapper that never invokes the callback: the terminal refused."""

    def wrapper(self, func: Any) -> int:
        return ExitCode.ERROR


class _ExplodingCurses(_FakeCurses):
    """A wrapper that blows up: a terminal too small or too alien."""

    def wrapper(self, func: Any) -> int:
        raise self.error("terminal too small")


def _record_driver(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """Replace `_driver` with a recorder and return the recorded calls."""
    calls: list[tuple[Any, ...]] = []

    def fake_driver(curses: Any, screen: Any, app: TuiApp, refresh_seconds: float) -> int:
        calls.append((curses, screen, app, refresh_seconds))
        return ExitCode.OK

    monkeypatch.setattr("continuum.tui.app._driver", fake_driver)
    return calls


def test_run_builds_the_app_and_hands_it_to_the_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`inner` builds a TuiApp from the given store and hands it to `_driver` (#2329)."""
    calls = _record_driver(monkeypatch)
    curses = _FakeCurses()
    db = str(tmp_path / "app.db")
    with SQLiteStorage(db) as store:
        store.create_run(Run(run_id="r1", goal="g"))
        code = _run(curses, store, 2.5, database_error="schema v6 is newer")

    assert code == ExitCode.OK
    assert len(curses.wrapped) == 1
    assert len(calls) == 1
    got_curses, got_screen, app, refresh_seconds = calls[0]
    assert got_curses is curses
    assert got_screen is curses.screen
    assert isinstance(app, TuiApp)
    assert app.storage is store
    assert app.database_error == "schema v6 is newer"
    assert refresh_seconds == 2.5


def test_run_without_a_database_builds_an_app_with_no_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default `database_error` is None and a missing store degrades (#2329)."""
    calls = _record_driver(monkeypatch)
    code = _run(_FakeCurses(), None, 0.0)

    assert code == ExitCode.OK
    assert len(calls) == 1
    app = calls[0][2]
    assert isinstance(app, TuiApp)
    assert app.storage is None
    assert app.database_error is None
    assert "Database unavailable." in app.lines


@pytest.mark.parametrize("refresh_seconds", [0.0, 0.5, 30.0])
def test_run_passes_refresh_seconds_through(
    refresh_seconds: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Boundary refresh values reach the driver unchanged (#2329)."""
    calls = _record_driver(monkeypatch)
    _run(_FakeCurses(), None, refresh_seconds)

    assert len(calls) == 1
    assert calls[0][3] == refresh_seconds


def test_run_returns_the_wrapper_result_when_it_never_calls_inner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wrapper that refuses to run `inner` means `_driver` is never reached (#2329)."""
    calls = _record_driver(monkeypatch)
    code = _run(_RefusingCurses(), None, 0.0)

    assert code == ExitCode.ERROR
    assert calls == []


def test_run_lets_a_wrapper_error_escape(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_run` does not swallow wrapper failures; `run_tui` turns them into ERROR (#2329)."""
    calls = _record_driver(monkeypatch)
    with pytest.raises(_ExplodingCurses.error, match="terminal too small"):
        _run(_ExplodingCurses(), None, 0.0)
    assert calls == []


def test_run_drives_the_real_driver_to_a_clean_quit(tmp_path: Path) -> None:
    """End to end: the wrapper invokes `inner` and the real driver quits cleanly (#2329)."""
    db = str(tmp_path / "app.db")
    screen = _FakeScreen([])  # the default key is q: the splash is all we see
    with SQLiteStorage(db) as store:
        store.create_run(Run(run_id="r1", goal="g"))
        code = _run(_FakeCurses(screen), store, 0.0)

    assert code == ExitCode.OK
    drawn = "\n".join(text for _, text in screen.lines)
    # The splash is block-art (or spaced letters on a narrow screen), so
    # the literal word never appears; the tagline is the stable marker.
    assert "durable recovery for long-running agents" in drawn
