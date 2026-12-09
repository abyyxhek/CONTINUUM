"""Targeted coverage tests for ``continuum.cli.main._mcp_timeout`` (#2377).

``_mcp_timeout`` is the ``argparse`` type for the MCP timeout flag: a plain
number parses to a float, and anything that is not a usable timeout -- not
a number at all, or not finite and positive -- is refused with an
``ArgumentTypeError`` so the CLI reports the bad value instead of starting
with a nonsense timeout.
"""

from __future__ import annotations

import argparse

import pytest

from continuum.cli.main import _mcp_timeout


def test_a_plain_number_parses_as_a_float_timeout() -> None:
    """A usable timeout is just a number, read as a float."""
    assert _mcp_timeout("30") == 30.0
    assert _mcp_timeout("0.5") == 0.5


def test_a_non_numeric_timeout_is_refused() -> None:
    """A value ``float()`` cannot parse is not a usable timeout."""
    for bad in ("soon", ""):
        with pytest.raises(argparse.ArgumentTypeError, match="is not a usable timeout"):
            _mcp_timeout(bad)
