"""Coverage for the detail tabs and the curses key names (issue #2485).

``_render_detail_tab`` builds one panel of the run detail view and
``_key_name`` maps a curses key code to the plain name ``TuiApp`` understands.
Both are pure enough to pin without a terminal: the first reads the store and
formats lines, the second reads a number and returns a string or ``None``.
"""

from __future__ import annotations

import curses
import io
from collections.abc import Iterator
from pathlib import Path

import pytest

from continuum.actions import ActionLedger
from continuum.cli import main
from continuum.storage import SQLiteStorage
from continuum.tui import TuiApp
from continuum.tui.app import _key_name


def _run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def db(tmp_path: Path) -> str:
    return str(tmp_path / "tui_app.db")


@pytest.fixture
def store(db: str) -> Iterator[SQLiteStorage]:
    with SQLiteStorage(db) as s:
        yield s


def test_render_detail_tab_budget_draws_a_row_per_action_type(
    db: str, store: SQLiteStorage
) -> None:
    """The budget tab prints a header and one padded row per action type."""
    _run("--db", db, "start", "r1", "--goal", "g")
    ActionLedger(SQLiteStorage(db), "r1").claim("send_invoice", {}, key="invoice:I-1")

    app = TuiApp(store)
    app._render_detail_tab(store, "r1", "budget")

    assert app.lines[0].split() == ["ACTION", "TYPE", "ATTEMPTS", "MAX", "REMAINING"]
    assert len(app.lines) == 2
    row = app.lines[1].split()
    assert row[0] == "send_invoice"
    assert row[1:] == ["1", "3", "2"]
    assert app.cursor == 1


def test_render_detail_tab_budget_names_the_empty_case(db: str, store: SQLiteStorage) -> None:
    """A run with no recorded attempts still renders, and says why it is empty."""
    _run("--db", db, "start", "r1", "--goal", "g")

    app = TuiApp(store)
    app._render_detail_tab(store, "r1", "budget")

    assert app.lines[0].split() == ["ACTION", "TYPE", "ATTEMPTS", "MAX", "REMAINING"]
    assert app.lines[1] == "No action attempts recorded."
    assert app.cursor == 1


def test_render_detail_tab_leaves_the_lines_alone_for_an_unknown_tab(
    db: str, store: SQLiteStorage
) -> None:
    """An unknown tab keeps whatever the previous one drew instead of blanking it."""
    _run("--db", db, "start", "r1", "--goal", "g")

    app = TuiApp(store)
    app.lines = ["previous tab"]
    app._render_detail_tab(store, "r1", "no-such-tab")
    assert app.lines == ["previous tab"]


def test_key_name_maps_special_keys_to_the_names_the_app_dispatches() -> None:
    """Every special code the driver maps, plus the plain newline codes."""
    assert _key_name(curses, curses.KEY_UP) == "up"
    assert _key_name(curses, curses.KEY_DOWN) == "down"
    assert _key_name(curses, curses.KEY_LEFT) == "left"
    assert _key_name(curses, curses.KEY_RIGHT) == "right"
    assert _key_name(curses, curses.KEY_ENTER) == "enter"
    assert _key_name(curses, curses.KEY_RESIZE) == "resize"
    assert _key_name(curses, curses.KEY_BACKSPACE) == "esc"
    assert _key_name(curses, 10) == "enter"
    assert _key_name(curses, 13) == "enter"
    assert _key_name(curses, 27) == "esc"


def test_key_name_returns_a_character_for_a_printable_code() -> None:
    """Other single-byte codes become their character, so letters work."""
    assert _key_name(curses, ord("y")) == "y"
    assert _key_name(curses, ord("1")) == "1"


def test_key_name_returns_none_for_codes_it_cannot_name() -> None:
    """Zero and wide key codes have no name; the driver must not draw one."""
    assert _key_name(curses, 0) is None
    assert _key_name(curses, 256) is None
    assert _key_name(curses, curses.KEY_F1) is None
