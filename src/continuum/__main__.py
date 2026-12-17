"""Allows ``python -m continuum`` alongside the installed ``continuum`` script.

Mirrors ``continuum/cli/__main__.py``, which does the same for the longer
``python -m continuum.cli``. Executed in a child interpreter by
``tests/test_cli_entrypoints.py``, so coverage cannot see it; the behaviour it
enables is asserted there instead.
"""

from continuum.cli.main import main

if __name__ == "__main__":  # pragma: no cover - measured via subprocess
    raise SystemExit(main())
