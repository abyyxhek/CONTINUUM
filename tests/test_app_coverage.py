"""Coverage pins for `run_tui` (#2458), `_run.inner` (#2329), and `_driver` (#2439) in tui/app.py.

`run_tui` guards missing curses, non-TTY stdout, and terminal errors before
delegating to `_run`. `_run` defines `inner`, which builds a `TuiApp` and
hands it to `_driver`. The tests pin those paths with lightweight fake curses
and screen doubles plus the real driver for end-to-end and scrolling arms.
"""

from __future__ import annotations

import io
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from continuum.cli import ExitCode
from continuum.events import EventType
from continuum.models import Run
from continuum.storage import SQLiteStorage
from continuum.tui import app as tui_app
from continuum.tui import run_tui
from continuum.tui.app import TuiApp, _driver, _run


@pytest.fixture
def db(tmp_path: Path) -> str:
    return str(tmp_path / "tui.db")


def test_run_tui_refuses_when_curses_is_missing(db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "curses", None)

    err = io.StringIO()
    code = run_tui(SQLiteStorage(db), err=err)

    assert code == ExitCode.ERROR
    assert "dashboard" in err.getvalue()


def test_run_tui_refuses_without_a_tty(db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    class _NotATty(io.StringIO):
        def isatty(self) -> bool:
            return False

    monkeypatch.setitem(sys.modules, "curses", types.ModuleType("curses"))
    monkeypatch.setattr(sys, "stdout", _NotATty())

    err = io.StringIO()
    code = run_tui(SQLiteStorage(db), err=err)

    assert code == ExitCode.ERROR
    assert "not a TTY" in err.getvalue()


def test_run_tui_returns_success(db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    fake_curses = types.ModuleType("curses")
    monkeypatch.setitem(sys.modules, "curses", fake_curses)
    monkeypatch.setattr(sys, "stdout", _Tty())

    received = []

    def fake_run(*args):
        received.extend(args)
        return ExitCode.OK

    monkeypatch.setattr(tui_app, "_run", fake_run)

    storage = SQLiteStorage(db)
    code = run_tui(
        storage,
        refresh_seconds=0.5,
        database_error="test error",
    )

    assert code == ExitCode.OK
    assert received == [fake_curses, storage, 0.5, "test error"]


def test_run_tui_handles_curses_error(db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    fake_curses = types.ModuleType("curses")

    class FakeCursesError(Exception):
        pass

    fake_curses.error = FakeCursesError

    monkeypatch.setitem(sys.modules, "curses", fake_curses)
    monkeypatch.setattr(sys, "stdout", _Tty())

    def raise_curses_error(*args: Any) -> int:
        raise FakeCursesError("terminal too small")

    monkeypatch.setattr(tui_app, "_run", raise_curses_error)

    err = io.StringIO()
    code = run_tui(SQLiteStorage(db), err=err)

    assert code == ExitCode.ERROR
    assert "terminal too small" in err.getvalue()
    assert "dashboard" in err.getvalue()


def test_run_tui_uses_default_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    fake_curses = types.ModuleType("curses")
    monkeypatch.setitem(sys.modules, "curses", fake_curses)
    monkeypatch.setattr(sys, "stdout", _Tty())

    received = []

    def fake_run(*args):
        received.extend(args)
        return ExitCode.OK

    monkeypatch.setattr(tui_app, "_run", fake_run)

    code = run_tui(None)

    assert code == ExitCode.OK
    assert received == [fake_curses, None, 0.0, None]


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

    def curs_set(self, visible: int) -> None:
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


class _DriverScreen(_FakeScreen):
    """Fake screen modeling bounds, row overwrites, timeouts, and refresh calls."""

    def __init__(self, keys: list[int], *, size: tuple[int, int] = (24, 80)) -> None:
        super().__init__(keys)
        self._size = size
        self.rows: dict[int, tuple[str, int]] = {}
        self.timeouts: list[int] = []
        self.draws = 0
        self.refreshes = 0

    def timeout(self, ms: int) -> None:
        self.timeouts.append(ms)

    def erase(self) -> None:
        super().erase()
        self.rows = {}
        self.draws += 1

    def getmaxyx(self) -> tuple[int, int]:
        return self._size

    def addnstr(self, y: int, x: int, text: str, n: int, attr: int = 0) -> None:
        height, width = self._size
        if not (0 <= y < height and 0 <= x < width):
            raise _FakeCurses.error("addnstr out of bounds")
        clipped = text[: min(n, max(0, width - x - 1))]
        super().addnstr(y, x, clipped, len(clipped), attr)
        self.rows[y] = (clipped, attr)

    def refresh(self) -> None:
        self.refreshes += 1

    def visible_reversed_lines(self) -> list[tuple[int, str]]:
        return [
            (y, text)
            for y, (text, attr) in sorted(self.rows.items())
            if attr & _FakeCurses.A_REVERSE
        ]


class _CursorlessCurses(_FakeCurses):
    """A terminal whose curses rejects cursor visibility changes."""

    def __init__(self, screen: _FakeScreen | None = None) -> None:
        super().__init__(screen)
        self.curs_set_calls: list[int] = []

    def curs_set(self, visible: int) -> None:
        self.curs_set_calls.append(visible)
        raise _FakeCurses.error("curs_set not supported")


def _seed_run_with_events(db_path: Path, count: int = 5) -> SQLiteStorage:
    """Create a store with one run and `count` events so table tabs scroll."""
    store = SQLiteStorage(str(db_path))
    store.create_run(Run(run_id="r1", goal="g"))
    for i in range(count):
        store.append_event("r1", EventType.WORK_COMPLETED, {"doc": i})
    return store


def _open_events_tab(store: SQLiteStorage) -> TuiApp:
    """Open the detail view's events table tab for the seeded run."""
    app = TuiApp(store)
    app.handle_key("enter")  # landing -> runs
    app.handle_key("enter")  # runs -> detail
    app.handle_key("5")  # events table tab: cursor=1
    return app


def test_driver_scrolls_down_when_cursor_moves_below_viewport(tmp_path: Path) -> None:
    """Moving the cursor past `scroll + available` advances `app.scroll` (#2439)."""
    with _seed_run_with_events(tmp_path / "scroll_down.db", count=5) as store:
        app = _open_events_tab(store)
        assert app.cursor == 1
        assert app.scroll == 0

        # height=5 gives available = max(1, 5 - 3) = 2 visible body rows.
        screen = _DriverScreen(
            [_FakeCurses.KEY_DOWN, _FakeCurses.KEY_DOWN, ord("q")],
            size=(5, 80),
        )
        code = _driver(_FakeCurses(screen), screen, app, 0.0)

    assert code == ExitCode.OK
    assert screen.timeouts == [-1]
    assert app.cursor == 3
    assert app.scroll == 2
    reversed_lines = screen.visible_reversed_lines()
    assert len(reversed_lines) == 1
    assert reversed_lines[0][0] == 3
    assert reversed_lines[0][1].startswith("> ")


@pytest.mark.parametrize("height", [2, 3, 4])
def test_driver_clamps_available_rows_on_tiny_terminal(tmp_path: Path, height: int) -> None:
    """Boundary terminal heights `<= 4` clamp `available` to 1 row (#2439)."""
    with _seed_run_with_events(tmp_path / "tiny.db", count=4) as store:
        app = _open_events_tab(store)
        app.cursor = 2
        app.scroll = 0

        screen = _DriverScreen([ord("q")], size=(height, 80))
        code = _driver(_FakeCurses(screen), screen, app, 0.0)

    assert code == ExitCode.OK
    assert app.scroll == 2
    reversed_lines = screen.visible_reversed_lines()
    if height == 4:
        assert len(reversed_lines) == 1
        assert reversed_lines[0][0] == 2
        assert reversed_lines[0][1].startswith("> ")
    else:
        # height=2 clips y=2 out of bounds; height=3 overwrites y=2 with the footer.
        assert reversed_lines == []


def test_driver_scrolls_up_when_cursor_is_above_viewport(tmp_path: Path) -> None:
    """When `0 <= app.cursor < app.scroll`, `_driver` pulls `app.scroll` up to `cursor` (#2439)."""
    with _seed_run_with_events(tmp_path / "scroll_up.db", count=5) as store:
        app = _open_events_tab(store)
        app.cursor = 1
        app.scroll = 3

        screen = _DriverScreen([ord("q")], size=(5, 80))
        code = _driver(_FakeCurses(screen), screen, app, 0.0)

    assert code == ExitCode.OK
    assert app.cursor == 1
    assert app.scroll == 1
    reversed_lines = screen.visible_reversed_lines()
    assert len(reversed_lines) == 1
    assert reversed_lines[0][0] == 2
    assert reversed_lines[0][1].startswith("> ")


def test_driver_refreshes_on_timeout_tick_without_handling_a_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `-1` tick from `getch()` calls `app.refresh()` and redraws without `handle_key` (#2439)."""
    with _seed_run_with_events(tmp_path / "tick.db", count=2) as store:
        app = TuiApp(store)
        refreshes = 0
        handled: list[str] = []
        orig_refresh = app.refresh
        orig_handle_key = app.handle_key

        def counted_refresh() -> None:
            nonlocal refreshes
            refreshes += 1
            orig_refresh()

        def counted_handle_key(key: str) -> bool:
            handled.append(key)
            return orig_handle_key(key)

        monkeypatch.setattr(app, "refresh", counted_refresh)
        monkeypatch.setattr(app, "handle_key", counted_handle_key)

        screen = _DriverScreen([-1, -1, ord("q")])
        code = _driver(_FakeCurses(screen), screen, app, 0.25)

    assert code == ExitCode.OK
    assert screen.timeouts == [250]
    assert refreshes == 2
    assert handled == ["q"]
    assert screen.draws == 3
    assert screen.refreshes == 3


def test_driver_ignores_unmapped_key_codes_and_tolerates_curs_set_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unmapped key codes (`_key_name -> None`) and `curs_set` failures do not stall (#2439)."""
    with _seed_run_with_events(tmp_path / "unmapped.db", count=1) as store:
        app = TuiApp(store)
        handled: list[str] = []
        orig_handle_key = app.handle_key

        def recorded_handle_key(key: str) -> bool:
            handled.append(key)
            return orig_handle_key(key)

        monkeypatch.setattr(app, "handle_key", recorded_handle_key)

        screen = _DriverScreen([0, 512, -2, ord("q")])
        curses = _CursorlessCurses(screen)
        code = _driver(curses, screen, app, 0.0)

    assert code == ExitCode.OK
    assert curses.curs_set_calls == [0]
    assert handled == ["q"]
    assert screen.draws == 4
    assert screen.refreshes == 4
