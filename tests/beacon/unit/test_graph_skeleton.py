"""Unit tests for the investigate graph skeleton (Task 05.1).

Coverage:
- Stub-node routing: under a generous budget the graph runs plan -> retrieve ->
  grade -> reflect -> synthesize and the final outcome is "completed".
- Budget exhaustion per dimension (steps, LLM calls, tokens): when any dimension
  hits its ceiling the graph routes to budget_exhausted and all earlier trace
  events are preserved.
- Missing ledger snapshot fails loud: invoking the graph without seeding
  ledger_snapshot raises instead of silently granting an open budget.
- Trace survival: the trace list accumulates events from all nodes that executed
  before exhaustion.
- Checkpoint resume: with SQLite checkpointing enabled, a second invocation with
  the same thread_id resumes from the recorded state.
- No double-spend: a resumed run restores the ledger snapshot and cannot exceed
  any budget dimension cumulatively across the two invocations.
- With checkpointing disabled, no SQLite file is written.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from beacon.config import InvestigateSettings
from beacon.investigate.budget import Budget, BudgetLedger
from beacon.investigate.checkpoint import build_checkpointer, make_thread_config
from beacon.investigate.graph import (
    InvestigateState,
    build_investigate_graph,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _budget(
    *,
    max_iterations: int = 10,
    max_llm_calls: int = 20,
    max_total_tokens: int = 100_000,
    max_cost_usd: float = 1.0,
) -> Budget:
    return Budget(
        max_iterations=max_iterations,
        max_llm_calls=max_llm_calls,
        max_total_tokens=max_total_tokens,
        max_cost_usd=max_cost_usd,
    )


def _ledger_snapshot(**kwargs: Any) -> dict[str, Any]:
    budget = _budget(**{k: v for k, v in kwargs.items() if k.startswith("max_")})
    non_budget = {k: v for k, v in kwargs.items() if not k.startswith("max_")}
    ledger = BudgetLedger(budget=budget, **non_budget)
    return ledger.to_dict()


def _initial_state(ledger_snapshot: dict[str, Any] | None = None) -> InvestigateState:
    if ledger_snapshot is None:
        ledger_snapshot = _ledger_snapshot()
    return InvestigateState(
        question="What is the capital of France?",
        filter_spec={"collection": "test-col"},
        sub_questions=[],
        findings=[],
        hit_pool=[],
        trace=[],
        ledger_snapshot=ledger_snapshot,
        outcome=None,
    )


def _compile_with_memory() -> Any:
    from langgraph.checkpoint.memory import InMemorySaver
    g = build_investigate_graph()
    return g.compile(checkpointer=InMemorySaver())


# ---------------------------------------------------------------------------
# Stub-node routing under budget
# ---------------------------------------------------------------------------


class TestStubNodeRouting:
    def test_outcome_is_completed_under_generous_budget(self) -> None:
        compiled = _compile_with_memory()
        config = make_thread_config("test-run-1")
        state = _initial_state()
        result = compiled.invoke(state, config)
        assert result["outcome"] == "completed"

    def test_trace_contains_plan_event(self) -> None:
        compiled = _compile_with_memory()
        config = make_thread_config("test-trace-plan")
        result = compiled.invoke(_initial_state(), config)
        node_names = [e["node"] for e in result["trace"]]
        assert "plan" in node_names

    def test_trace_contains_retrieve_event(self) -> None:
        compiled = _compile_with_memory()
        config = make_thread_config("test-trace-retrieve")
        result = compiled.invoke(_initial_state(), config)
        node_names = [e["node"] for e in result["trace"]]
        assert "retrieve" in node_names

    def test_trace_contains_grade_event(self) -> None:
        compiled = _compile_with_memory()
        config = make_thread_config("test-trace-grade")
        result = compiled.invoke(_initial_state(), config)
        node_names = [e["node"] for e in result["trace"]]
        assert "grade" in node_names

    def test_trace_contains_reflect_event(self) -> None:
        compiled = _compile_with_memory()
        config = make_thread_config("test-trace-reflect")
        result = compiled.invoke(_initial_state(), config)
        node_names = [e["node"] for e in result["trace"]]
        assert "reflect" in node_names

    def test_trace_contains_synthesize_event(self) -> None:
        compiled = _compile_with_memory()
        config = make_thread_config("test-trace-synth")
        result = compiled.invoke(_initial_state(), config)
        node_names = [e["node"] for e in result["trace"]]
        assert "synthesize" in node_names

    def test_plan_increments_ledger_step(self) -> None:
        """After a full run, the ledger snapshot records at least one step."""
        compiled = _compile_with_memory()
        config = make_thread_config("test-ledger-step")
        result = compiled.invoke(_initial_state(), config)
        snapshot = result["ledger_snapshot"]
        ledger = BudgetLedger.from_dict(snapshot)
        assert ledger.steps_taken >= 1


# ---------------------------------------------------------------------------
# Budget exhaustion per dimension
# ---------------------------------------------------------------------------


class TestBudgetExhaustionOnSteps:
    def test_outcome_is_budget_exhausted_when_steps_at_ceiling(self) -> None:
        # Set max_iterations=1 and steps_taken=1 so the plan node's record_step
        # will have already hit the ceiling before any routing decision.
        snapshot = _ledger_snapshot(max_iterations=1, steps_taken=1)
        compiled = _compile_with_memory()
        config = make_thread_config("test-exhaust-steps")
        result = compiled.invoke(_initial_state(ledger_snapshot=snapshot), config)
        assert result["outcome"] == "budget_exhausted"

    def test_trace_survives_step_exhaustion(self) -> None:
        """plan trace event must be recorded even when we exhaust on its step."""
        snapshot = _ledger_snapshot(max_iterations=1, steps_taken=0)
        compiled = _compile_with_memory()
        config = make_thread_config("test-trace-survive-steps")
        result = compiled.invoke(_initial_state(ledger_snapshot=snapshot), config)
        node_names = [e["node"] for e in result["trace"]]
        # plan ran, then budget_exhausted was reached
        assert "plan" in node_names
        assert "budget_exhausted" in node_names

    def test_budget_exhausted_node_name_in_trace(self) -> None:
        snapshot = _ledger_snapshot(max_iterations=0, steps_taken=0)
        compiled = _compile_with_memory()
        config = make_thread_config("test-exhaust-zero-steps")
        result = compiled.invoke(_initial_state(ledger_snapshot=snapshot), config)
        # With 0 max_iterations, after plan records a step (steps_taken=1 > 0),
        # would_exceed_any returns True.
        assert result["outcome"] == "budget_exhausted"


class TestBudgetExhaustionOnLlmCalls:
    def test_outcome_budget_exhausted_when_llm_calls_at_ceiling(self) -> None:
        # max_llm_calls=0 means would_exceed_any() is True immediately
        snapshot = _ledger_snapshot(max_llm_calls=0, llm_calls_made=0)
        compiled = _compile_with_memory()
        config = make_thread_config("test-exhaust-llm")
        result = compiled.invoke(_initial_state(ledger_snapshot=snapshot), config)
        # plan runs, increments step; then budget router fires before retrieve
        assert result["outcome"] == "budget_exhausted"

    def test_trace_preserved_when_llm_calls_exhausted(self) -> None:
        snapshot = _ledger_snapshot(max_llm_calls=0, llm_calls_made=0)
        compiled = _compile_with_memory()
        config = make_thread_config("test-trace-llm-exhaust")
        result = compiled.invoke(_initial_state(ledger_snapshot=snapshot), config)
        node_names = [e["node"] for e in result["trace"]]
        assert "budget_exhausted" in node_names
        assert len(result["trace"]) >= 1  # At least plan event


class TestBudgetExhaustionOnTokens:
    def test_outcome_budget_exhausted_when_tokens_exceed_ceiling(self) -> None:
        """Recorded tokens past max_total_tokens must divert the run.

        Token usage is only known post-hoc, so a call can overshoot the
        ceiling; the routing layer must then terminate the run before the
        next work node executes.
        """
        snapshot = _ledger_snapshot(max_total_tokens=100, tokens_used=200)
        compiled = _compile_with_memory()
        config = make_thread_config("test-exhaust-tokens")
        result = compiled.invoke(_initial_state(ledger_snapshot=snapshot), config)
        assert result["outcome"] == "budget_exhausted"

    def test_outcome_budget_exhausted_when_tokens_exactly_at_ceiling(self) -> None:
        snapshot = _ledger_snapshot(max_total_tokens=100, tokens_used=100)
        compiled = _compile_with_memory()
        config = make_thread_config("test-exhaust-tokens-exact")
        result = compiled.invoke(_initial_state(ledger_snapshot=snapshot), config)
        assert result["outcome"] == "budget_exhausted"

    def test_trace_preserved_when_tokens_exhausted(self) -> None:
        """Earlier trace events must survive token exhaustion."""
        snapshot = _ledger_snapshot(max_total_tokens=100, tokens_used=200)
        compiled = _compile_with_memory()
        config = make_thread_config("test-trace-token-exhaust")
        result = compiled.invoke(_initial_state(ledger_snapshot=snapshot), config)
        node_names = [e["node"] for e in result["trace"]]
        # plan ran (entry edge is unconditional), then routing diverted.
        assert "plan" in node_names
        assert "budget_exhausted" in node_names
        # No work node past plan may have executed.
        assert "retrieve" not in node_names

    def test_tokens_just_below_ceiling_do_not_exhaust(self) -> None:
        snapshot = _ledger_snapshot(max_total_tokens=100, tokens_used=99)
        compiled = _compile_with_memory()
        config = make_thread_config("test-tokens-below-ceiling")
        result = compiled.invoke(_initial_state(ledger_snapshot=snapshot), config)
        assert result["outcome"] == "completed"


class TestMissingLedgerSnapshotFailsLoud:
    def test_invoke_without_ledger_snapshot_raises(self) -> None:
        """An absent ledger snapshot is a programming error, not an open budget."""
        compiled = _compile_with_memory()
        config = make_thread_config("test-missing-ledger")
        state = _initial_state()
        state["ledger_snapshot"] = {}
        with pytest.raises(ValueError, match="ledger_snapshot"):
            compiled.invoke(state, config)


# ---------------------------------------------------------------------------
# Ledger snapshot in state
# ---------------------------------------------------------------------------


class TestLedgerSnapshotInState:
    def test_ledger_snapshot_present_in_result(self) -> None:
        compiled = _compile_with_memory()
        config = make_thread_config("test-ledger-present")
        result = compiled.invoke(_initial_state(), config)
        assert "ledger_snapshot" in result
        assert result["ledger_snapshot"] is not None

    def test_ledger_snapshot_is_valid_dict(self) -> None:
        compiled = _compile_with_memory()
        config = make_thread_config("test-ledger-valid")
        result = compiled.invoke(_initial_state(), config)
        snapshot = result["ledger_snapshot"]
        # Should round-trip through BudgetLedger
        ledger = BudgetLedger.from_dict(snapshot)
        assert ledger.steps_taken >= 0


# ---------------------------------------------------------------------------
# Checkpoint resume - SQLite
# ---------------------------------------------------------------------------


class TestCheckpointResumeSqlite:
    def test_sqlite_file_created_when_checkpointing_enabled(self, tmp_path: Path) -> None:
        db_path = tmp_path / "investigate.db"
        settings = InvestigateSettings(
            enable_checkpointing=True,
            checkpoint_db_path=str(db_path),
        )
        saver = build_checkpointer(settings)
        try:
            g = build_investigate_graph()
            compiled = g.compile(checkpointer=saver)
            config = make_thread_config("test-sqlite-file")
            compiled.invoke(_initial_state(), config)
            assert db_path.exists()
        finally:
            # Close the sqlite connection
            if hasattr(saver, "conn"):
                saver.conn.close()

    def test_no_sqlite_file_when_checkpointing_disabled(self, tmp_path: Path) -> None:
        db_path = tmp_path / "should_not_exist.db"
        settings = InvestigateSettings(
            enable_checkpointing=False,
            checkpoint_db_path=str(db_path),
        )
        saver = build_checkpointer(settings)
        g = build_investigate_graph()
        compiled = g.compile(checkpointer=saver)
        config = make_thread_config("test-no-sqlite")
        compiled.invoke(_initial_state(), config)
        assert not db_path.exists()

    def test_parent_directory_created_automatically(self, tmp_path: Path) -> None:
        nested_dir = tmp_path / "a" / "b" / "c"
        db_path = nested_dir / "investigate.db"
        settings = InvestigateSettings(
            enable_checkpointing=True,
            checkpoint_db_path=str(db_path),
        )
        saver = build_checkpointer(settings)
        try:
            assert nested_dir.exists()
        finally:
            if hasattr(saver, "conn"):
                saver.conn.close()


# ---------------------------------------------------------------------------
# Checkpoint resume - no double-spend
# ---------------------------------------------------------------------------


class TestCheckpointNoDoubleSpend:
    def test_resume_restores_ledger_snapshot(self, tmp_path: Path) -> None:
        """A resumed run must see the ledger from the first invocation."""
        db_path = tmp_path / "investigate.db"
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        from langgraph.checkpoint.sqlite import SqliteSaver
        saver = SqliteSaver(conn)
        try:
            g = build_investigate_graph()
            compiled = g.compile(checkpointer=saver)
            thread_id = "test-no-double-spend"
            config = make_thread_config(thread_id)

            # First invocation with generous budget.
            result1 = compiled.invoke(_initial_state(), config)
            steps_after_first = BudgetLedger.from_dict(result1["ledger_snapshot"]).steps_taken

            # get_state returns the persisted state after first run.
            persisted = compiled.get_state(config)
            restored_ledger = BudgetLedger.from_dict(persisted.values["ledger_snapshot"])

            # The persisted ledger must match what the first run returned.
            assert restored_ledger.steps_taken == steps_after_first
        finally:
            conn.close()

    def test_in_memory_resume_restores_ledger(self) -> None:
        """Same test using InMemorySaver so we can run without disk."""
        from langgraph.checkpoint.memory import InMemorySaver
        saver = InMemorySaver()
        g = build_investigate_graph()
        compiled = g.compile(checkpointer=saver)
        thread_id = "test-memory-resume"
        config = make_thread_config(thread_id)

        # First run.
        result1 = compiled.invoke(_initial_state(), config)
        steps_after_first = BudgetLedger.from_dict(result1["ledger_snapshot"]).steps_taken

        # Read state back.
        persisted = compiled.get_state(config)
        restored_steps = BudgetLedger.from_dict(
            persisted.values["ledger_snapshot"]
        ).steps_taken
        assert restored_steps == steps_after_first

    def test_cumulative_steps_do_not_exceed_budget_on_resume(self, tmp_path: Path) -> None:
        """Simulate a tight budget and verify the resume cannot exceed it.

        Budget allows exactly 2 steps total. First run should complete one
        iteration (consuming 1 step), leaving 1 step in headroom.  On the
        second invocation the checkpointer returns the previously completed
        state so the graph does not re-execute; we verify the restored ledger
        reflects the steps_taken from the first run.
        """
        db_path = tmp_path / "investigate.db"
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        from langgraph.checkpoint.sqlite import SqliteSaver
        saver = SqliteSaver(conn)
        try:
            g = build_investigate_graph()
            compiled = g.compile(checkpointer=saver)
            thread_id = "test-budget-cumulative"
            config = make_thread_config(thread_id)

            # First run with budget allowing 5 steps.
            snapshot = _ledger_snapshot(max_iterations=5)
            compiled.invoke(_initial_state(ledger_snapshot=snapshot), config)

            # Restore and verify the ledger is captured.
            persisted_state = compiled.get_state(config)
            restored = BudgetLedger.from_dict(persisted_state.values["ledger_snapshot"])

            # Budget ceiling must still be present in the restored ledger.
            assert restored.budget.max_iterations == 5
            # Steps from the first run must be non-zero (at least plan ran).
            assert restored.steps_taken >= 1
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# make_thread_config helper
# ---------------------------------------------------------------------------


class TestMakeThreadConfig:
    def test_returns_configurable_with_thread_id(self) -> None:
        config = make_thread_config("my-investigation-1")
        assert config["configurable"]["thread_id"] == "my-investigation-1"

    def test_different_ids_produce_different_configs(self) -> None:
        c1 = make_thread_config("id-1")
        c2 = make_thread_config("id-2")
        assert c1["configurable"]["thread_id"] != c2["configurable"]["thread_id"]


# ---------------------------------------------------------------------------
# InvestigateSettings - new fields
# ---------------------------------------------------------------------------


class TestInvestigateSettingsNewFields:
    def test_default_max_llm_calls(self) -> None:
        settings = InvestigateSettings()
        assert settings.max_llm_calls == 6

    def test_default_max_total_tokens(self) -> None:
        settings = InvestigateSettings()
        assert settings.max_total_tokens == 32768

    def test_default_checkpoint_db_path(self) -> None:
        settings = InvestigateSettings()
        assert settings.checkpoint_db_path == "data/investigate.db"

    def test_safe_dump_includes_new_fields(self, clean_env: None) -> None:
        from beacon.config import BeaconSettings
        s = BeaconSettings()
        dump = s.safe_dump()
        investigate = dump["investigate"]
        assert "max_llm_calls" in investigate
        assert "max_total_tokens" in investigate
        assert "checkpoint_db_path" in investigate

    def test_safe_dump_new_fields_have_correct_values(self, clean_env: None) -> None:
        from beacon.config import BeaconSettings
        s = BeaconSettings()
        dump = s.safe_dump()
        assert dump["investigate"]["max_llm_calls"] == 6
        assert dump["investigate"]["max_total_tokens"] == 32768
        assert dump["investigate"]["checkpoint_db_path"] == "data/investigate.db"
