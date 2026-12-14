"""Subagent-family resolution and roll-up (issue #2475).

`children_of` has to accept the pre-column convention, where an older run
carries its parent in `metadata`, and it must ignore a run whose link points at
some other parent. `roll_up_children` must turn one child's assessment failure
into an error entry instead of raising out of the aggregate.
"""

from __future__ import annotations

from pathlib import Path

from continuum.models import Run, RunStatus
from continuum.recovery import RecoveryEngine
from continuum.recovery.family import children_of, roll_up_children
from continuum.storage import SQLiteStorage


def _run(run_id: str, *, parent: str | None = None, metadata: dict | None = None) -> Run:
    return Run(
        run_id=run_id,
        goal=f"child {run_id}",
        parent_run_id=parent,
        metadata=metadata or {},
    )


def _populate(store: SQLiteStorage) -> None:
    store.create_run(_run("run_p"))
    # The other parent a stray link points at; the column needs a real row.
    store.create_run(_run("run_x"))
    store.create_run(_run("run_modern", parent="run_p"))
    # The pre-column convention: the link lives in metadata only.
    store.create_run(_run("run_legacy", metadata={"parent_run_id": "run_p"}))
    # A metadata link to another parent is not this run's child.
    store.create_run(_run("run_other", metadata={"parent_run_id": "run_x"}))
    # A row whose column names another parent is not this run's child either,
    # even when its metadata names this one: the column is the newer record, so
    # it wins over the pre-column convention.
    store.create_run(_run("run_elsewhere", parent="run_x", metadata={"parent_run_id": "run_p"}))
    store.create_run(_run("run_stranger"))


def test_children_of_follows_both_links_and_skips_another_parent(tmp_path: Path) -> None:
    with SQLiteStorage(str(tmp_path / "family.db")) as store:
        _populate(store)
        found = {run.run_id for run in children_of(store, "run_p")}
        assert found == {"run_modern", "run_legacy"}
        assert children_of(store, "run_nobody") == []
        # run_x owns its own child, and run_elsewhere stays with run_x.
        assert {run.run_id for run in children_of(store, "run_x")} == {"run_other", "run_elsewhere"}


def test_children_of_skips_a_row_that_is_not_a_run() -> None:
    # A storage backend that hands back something else: line 65's `continue`.
    class Mixed:
        def list_runs(self, *, limit: int | None = None):
            del limit
            return [_run("run_child", parent="run_p"), "not a run"]

    found = children_of(Mixed(), "run_p")  # type: ignore[arg-type]
    assert [run.run_id for run in found] == ["run_child"]


def test_roll_up_children_turns_a_failed_assess_into_an_error_entry(
    tmp_path: Path, monkeypatch
) -> None:
    with SQLiteStorage(str(tmp_path / "family_err.db")) as store:
        _populate(store)

        def boom(self: RecoveryEngine, run_id: str, **kwargs: object) -> object:
            raise RuntimeError("assessment exploded")

        monkeypatch.setattr(RecoveryEngine, "assess", boom)
        statuses, blocked = roll_up_children(store, "run_p")

        assert blocked is True
        by_run = {entry.run_id: entry for entry in statuses}
        error = by_run["run_legacy"]
        assert error.mode == "error: assessment exploded"
        assert error.safe is False
        assert error.uncertain_actions == 0
        assert error.status == RunStatus.STARTED.value
