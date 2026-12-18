"""Targeted coverage tests for continuum.cli.main.cmd_reconcile_auto (issue #2432)."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from types import SimpleNamespace

import pytest

from continuum.cli.main import ExitCode, cmd_reconcile_auto
from continuum.models import Run
from continuum.reconcilers import ReconcilerConfigError
from continuum.storage import SQLiteStorage


def _make_args(**overrides: object) -> argparse.Namespace:
    base: dict[str, object] = {
        "run_id": "run_rec_1",
        "config": None,
        "reconciler": [],
        "authority": None,
        "dry_run": False,
        "json": False,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def test_cmd_reconcile_auto_handles_reconciler_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = str(tmp_path / "rec_err.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_rec_1", goal="Test reconcile"))

        def raise_cfg(_path: Path) -> object:
            raise ReconcilerConfigError("bad config")

        monkeypatch.setattr("continuum.reconcilers.load_reconcilers", raise_cfg)
        out, err = io.StringIO(), io.StringIO()
        code = cmd_reconcile_auto(_make_args(), store, out, err)

    assert code == ExitCode.ERROR
    assert "error: bad config" in err.getvalue()


@pytest.mark.parametrize(
    ("valid", "dry_run", "expected_fragment", "expected_code"),
    [
        (True, False, "still valid, reconciled and unblocked", ExitCode.OK),
        (False, True, "not valid, remains blocked", ExitCode.REQUIRES_HUMAN),
        (None, False, "probe could not determine validity", ExitCode.REQUIRES_HUMAN),
    ],
)
def test_cmd_reconcile_auto_authority_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    valid: bool | None,
    dry_run: bool,
    expected_fragment: str,
    expected_code: int,
) -> None:
    db = str(tmp_path / "rec_auth.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_rec_1", goal="Test authority"))
        monkeypatch.setattr("continuum.reconcilers.load_reconcilers", lambda _p: {})

        def fake_settle_authority(
            _storage: object,
            _run_id: str,
            _authority_id: str,
            _probes: object,
            *,
            dry_run: bool = False,
        ) -> object:
            return SimpleNamespace(
                valid=valid,
                detail="checked",
                as_dict=lambda: {"valid": valid, "detail": "checked"},
            )

        monkeypatch.setattr("continuum.reconcilers.settle_authority", fake_settle_authority)
        out, err = io.StringIO(), io.StringIO()
        code = cmd_reconcile_auto(
            _make_args(authority="auth_1", dry_run=dry_run),
            store,
            out,
            err,
        )

    assert code == expected_code
    rendered = out.getvalue()
    assert expected_fragment in rendered
    assert "detail: checked" in rendered
    if dry_run:
        assert "dry run: nothing was written" in rendered
