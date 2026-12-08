"""Targeted coverage tests for ``LangChainAgentAdapter.checkpoint_node`` (#2374).

When the run's event log cannot be read at all -- the storage raises
``RunNotFound`` instead of returning events -- the checkpoint node treats
the run as having no events and falls back to extracting semantic state
from the state dict, instead of failing the pipeline step.
"""

from __future__ import annotations

import pytest

from continuum.adapters.langchain import langchain_available
from continuum.models import Run, SemanticState
from continuum.storage import SQLiteStorage
from continuum.storage.base import RunNotFound


@pytest.mark.skipif(not langchain_available, reason="langchain-core not installed")
class TestCheckpointNodeRunNotFound:
    """The ``RunNotFound`` arm of ``checkpoint_node`` (lines 291-292)."""

    def test_checkpoint_node_falls_back_to_the_state_dict_when_the_log_is_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A ``RunNotFound`` from ``read_events`` means no events, not a failure."""
        from continuum.adapters.langchain import LangChainAgentAdapter

        store = SQLiteStorage(":memory:")
        store.create_run(Run(run_id="r_gone", goal="original"))
        adapter = LangChainAgentAdapter(store)

        def _missing_log(run_id: str) -> list[object]:
            raise RunNotFound(run_id)

        monkeypatch.setattr(adapter.storage, "read_events", _missing_log)
        seen: list[tuple[str, SemanticState, str]] = []
        monkeypatch.setattr(
            adapter,
            "capture_state",
            lambda run_id, semantic_state, *, reason: seen.append((run_id, semantic_state, reason)),
            raising=False,
        )
        state = {
            "continuum_run_id": "r_gone",
            "goal": "fallback goal",
            "completed_count": 1,
            "total_count": 2,
        }
        returned = adapter.checkpoint_node(state)
        assert returned is state
        assert [run_id for run_id, _, _ in seen] == ["r_gone"]
        assert [reason for _, _, reason in seen] == ["langchain checkpoint node"]
        assert seen[0][1].goal.description == "fallback goal"
        assert seen[0][1].progress.completed == 1
        assert seen[0][1].progress.total == 2
