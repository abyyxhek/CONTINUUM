"""The no-op lifecycle defaults on AgentAdapter (issue #2477).

An adapter author who implements only the four abstract methods must get a
working adapter: subagent and compaction lifecycle calls are optional, and the
base class answers them with a no-op instead of raising.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pytest

from continuum.adapters import AgentAdapter, GenericAgentAdapter
from continuum.models import Goal, Run, SemanticState, StateCheckpoint
from continuum.recovery import RecoveryDecision
from continuum.storage import SQLiteStorage


class StepOnlyAdapter(AgentAdapter):
    """The smallest adapter the interface allows: no lifecycle overrides.

    The four abstract methods are real, not stubs: `capture_state`,
    `restore_state` and `resume` go to the library's own adapter over a store of
    their own, so a checkpoint is a checkpoint and a decision is a decision. The
    lifecycle calls come from `AgentAdapter`, which is what this test is about.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self._tmpdir = tempfile.TemporaryDirectory()
        self._storage = SQLiteStorage(f"{self._tmpdir.name}/adapter.db")
        self._delegate = GenericAgentAdapter(self._storage)

    def capture_state(
        self,
        run_id: str,
        state: SemanticState,
        *,
        environment: Any = None,
        reason: str = "",
    ) -> StateCheckpoint:
        self.calls.append(("capture_state", (run_id,)))
        return self._delegate.capture_state(run_id, state, environment=environment, reason=reason)

    def restore_state(self, run_id: str, *, replay: bool = True) -> SemanticState:
        self.calls.append(("restore_state", (run_id,)))
        return self._delegate.restore_state(run_id, replay=replay)

    def intercept_action(
        self,
        run_id: str,
        action_type: str,
        action_fn: Callable[[], Any],
        arguments: Mapping[str, Any] | None = None,
        *,
        volatile: Sequence[str] = (),
        scoped_to_run: bool = True,
        dep_scope: str | None = None,
        key: str | None = None,
    ) -> Any:
        self.calls.append(("intercept_action", (run_id, action_type)))
        return self._delegate.intercept_action(
            run_id,
            action_type,
            action_fn,
            arguments,
            volatile=volatile,
            scoped_to_run=scoped_to_run,
            key=key,
            dep_scope=dep_scope,
        )

    def resume(
        self,
        run_id: str,
        *,
        current_environment: Any = None,
        expected_model: str | None = None,
        replay: bool = True,
    ) -> RecoveryDecision:
        self.calls.append(("resume", (run_id,)))
        return self._delegate.resume(
            run_id,
            current_environment=current_environment,
            expected_model=expected_model,
            replay=replay,
        )

    def close(self) -> None:
        self._storage.close()
        self._tmpdir.cleanup()


@pytest.fixture
def adapter() -> StepOnlyAdapter:
    made = StepOnlyAdapter()
    made._storage.create_run(Run(run_id="run_1", goal="read the logs"))
    yield made
    made.close()


def test_an_adapter_with_only_the_abstract_methods_can_be_built(adapter: StepOnlyAdapter) -> None:
    # Nothing in the interface forces an adapter to know about subagents or compaction.
    assert isinstance(adapter, AgentAdapter)


def test_spawn_subagent_default_does_nothing(adapter: StepOnlyAdapter) -> None:
    assert adapter.spawn_subagent("parent", "child", "read the logs") is None
    # The default records no event and calls none of the adapter's own methods.
    assert adapter.calls == []


def test_complete_subagent_default_does_nothing(adapter: StepOnlyAdapter) -> None:
    assert adapter.complete_subagent("parent", "child") is None
    assert (
        adapter.complete_subagent("parent", "child", success=False, result_summary="boom") is None
    )
    assert adapter.calls == []


def test_compact_context_default_does_nothing(adapter: StepOnlyAdapter) -> None:
    events_before = list(adapter._storage.read_events("run_1"))
    assert adapter.compact_context("run_1", retained_events=10, compacted_events=40) is None
    assert (
        adapter.compact_context(
            "run_1", retained_events=0, compacted_events=3, summary="trimmed the tool output"
        )
        is None
    )
    # No event was written to the log, not only no adapter call.
    assert adapter.calls == []
    assert list(adapter._storage.read_events("run_1")) == events_before


def test_the_defaults_are_overridable_without_touching_the_rest(adapter: StepOnlyAdapter) -> None:
    seen: list[tuple[str, str]] = []

    class Recording(StepOnlyAdapter):
        def spawn_subagent(
            self, parent_run_id: str, subagent_run_id: str, task_description: str
        ) -> None:
            seen.append((parent_run_id, subagent_run_id))

        def compact_context(
            self,
            run_id: str,
            *,
            retained_events: int,
            compacted_events: int,
            summary: str | None = None,
        ) -> None:
            seen.append((run_id, f"{retained_events}/{compacted_events}"))

    recording = Recording()
    recording.spawn_subagent("p", "c", "task")
    recording.compact_context("p", retained_events=2, compacted_events=8)
    assert seen == [("p", "c"), ("p", "2/8")]
    # A subclass that overrides two of the three keeps the third as a no-op.
    assert recording.complete_subagent("p", "c") is None


def test_the_fake_satisfies_the_interface_it_presents(adapter: StepOnlyAdapter) -> None:
    # The findings on the first version: capture_state returned the state it was
    # given instead of a checkpoint, and the other two raised. A fixture like
    # that cannot stand as an example of a working adapter.
    checkpoint = adapter.capture_state(
        "run_1", SemanticState(run_id="run_1", goal=Goal(description="read the logs"))
    )
    assert isinstance(checkpoint, StateCheckpoint)
    assert checkpoint.run_id == "run_1"
    assert adapter.restore_state("run_1") == checkpoint.state
    assert adapter.resume("run_1") is not None
    # The interface accepts replay as a keyword, so the fake must forward it.
    assert adapter.resume("run_1", replay=False) is not None
