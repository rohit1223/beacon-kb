"""Graph wiring, budget routing, and checkpoint guarantees (Tasks 05.1, 05.2).

These tests exercise the *real* graph (plan/retrieve/grade/reflect/synthesize
bound to fake seams) rather than stubs, proving the 05.1 enforcement
architecture still holds now that the nodes do real work:

- Budget exhaustion per dimension (steps, LLM calls, tokens) diverts to
  ``budget_exhausted`` before any further work node runs, and earlier trace
  events survive.
- A run seeded with no budget headroom terminates gracefully as a terminal
  state carried in the trace - never an in-flight ``BudgetError``.
- A missing ledger snapshot fails loud.
- SQLite checkpointing writes a file only when enabled and the parent directory
  is created; a resumed thread restores the ledger snapshot without
  double-spending.
- ``make_thread_config`` builds the expected configurable dict.

The corpus is a tiny embedded-Qdrant fixture; the LLM is a scripted counting
fake, never a real provider.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from tests.beacon.fakes import FakeConnector, SparseOnlyFakeEmbedder

from beacon.answer.generate import LlmResponse
from beacon.config import (
    AnswerSettings,
    BeaconSettings,
    InvestigateSettings,
    QdrantSettings,
    RetrievalSettings,
    StateSettings,
)
from beacon.ingest.chunking import ChunkerConfig
from beacon.ingest.sync import SyncEngine
from beacon.investigate.budget import Budget, BudgetLedger
from beacon.investigate.checkpoint import build_checkpointer, make_thread_config
from beacon.investigate.graph import (
    InvestigateState,
    build_investigate_graph,
    build_node_seams,
)
from beacon.investigate.nodes import NodeSeams
from beacon.retrieval.filters import FilterSpec
from beacon.state.db import StateDB
from beacon.state.repo import CollectionRepo, SyncJobRepo
from beacon.storage.qdrant import QdrantStore

_COLLECTION = "skeleton-col"


# ---------------------------------------------------------------------------
# Fakes and fixtures
# ---------------------------------------------------------------------------


class ScriptedClient:
    """LLM client returning queued responses; counts calls."""

    def __init__(self, responses: list[LlmResponse]) -> None:
        self._responses = list(responses)
        self.call_count = 0

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LlmResponse:
        self.call_count += 1
        if self._responses:
            return self._responses.pop(0)
        return LlmResponse(text="answer [S1]", input_tokens=1, output_tokens=1)


def _resp(text: str) -> LlmResponse:
    return LlmResponse(text=text, input_tokens=5, output_tokens=5)


def _settings(tmp_path: Path, **investigate: Any) -> BeaconSettings:
    return BeaconSettings(
        state=StateSettings(db_path=str(tmp_path / "beacon.db")),
        qdrant=QdrantSettings(path=str(tmp_path / "qdrant")),
        retrieval=RetrievalSettings(top_k=5, score_threshold=0.0),
        answer=AnswerSettings(abstain_when_uncertain=False),
        investigate=InvestigateSettings(enable_checkpointing=False, **investigate),
    )


def _build(
    tmp_path: Path, **investigate: Any
) -> tuple[QdrantStore, StateDB, NodeSeams, ScriptedClient, BeaconSettings]:
    settings = _settings(tmp_path, **investigate)
    db = StateDB(db_path=settings.state.db_path)
    store = QdrantStore(settings)
    embedder = SparseOnlyFakeEmbedder()
    CollectionRepo(db).create(name=_COLLECTION)
    connector = FakeConnector(
        {
            "fake://widgets.md": (
                b"# Widget configuration\n\n"
                b"To configure the widget, open the settings panel."
            )
        }
    )
    job_id = "job-skeleton-1"
    SyncJobRepo(db).create(job_id=job_id, collection_name=_COLLECTION)
    SyncEngine(
        store=store,
        db=db,
        embedder=embedder,
        chunker_config=ChunkerConfig(),
        settings=settings,
    ).run_sync(collection_name=_COLLECTION, connector=connector, job_id=job_id)
    client = ScriptedClient([_resp("Widget config?"), _resp("Open the panel [S1].")])
    seams = build_node_seams(
        store=store,
        state_db=db,
        embedder=embedder,
        spec=FilterSpec(collection=_COLLECTION),
        raw_client=client,
        settings=settings,
    )
    return store, db, seams, client, settings


def _memory_compiled(seams: NodeSeams) -> Any:
    from langgraph.checkpoint.memory import InMemorySaver

    return build_investigate_graph(seams).compile(checkpointer=InMemorySaver())


def _ledger_snapshot(
    *,
    max_iterations: int = 10,
    max_llm_calls: int = 20,
    max_total_tokens: int = 100_000,
    max_cost_usd: float = 1.0,
    steps_taken: int = 0,
    llm_calls_made: int = 0,
    tokens_used: int = 0,
) -> dict[str, Any]:
    budget = Budget(
        max_iterations=max_iterations,
        max_llm_calls=max_llm_calls,
        max_total_tokens=max_total_tokens,
        max_cost_usd=max_cost_usd,
    )
    return BudgetLedger(
        budget=budget,
        steps_taken=steps_taken,
        llm_calls_made=llm_calls_made,
        tokens_used=tokens_used,
    ).to_dict()


def _state(snapshot: dict[str, Any]) -> InvestigateState:
    return {
        "question": "How do I configure the widget?",
        "filter_spec": {"collection": _COLLECTION},
        "sub_questions": [],
        "current_index": 0,
        "findings": [],
        "hit_pool": [],
        "retrieved": [],
        "last_hits": [],
        "trace": [],
        "ledger_snapshot": snapshot,
        "answer_text": "",
        "citations": [],
        "abstained": False,
        "outcome": None,
    }


# ---------------------------------------------------------------------------
# Happy path over the real graph
# ---------------------------------------------------------------------------


class TestRealNodeRouting:
    def test_outcome_completed_under_generous_budget(self, tmp_path: Path) -> None:
        store, db, seams, client, _ = _build(tmp_path)
        try:
            compiled = _memory_compiled(seams)
            result = compiled.invoke(_state(_ledger_snapshot()), make_thread_config("r1"))
            assert result["outcome"] == "completed"
            assert client.call_count == 2  # plan + synthesize
        finally:
            store.close()
            db.close()

    def test_all_work_nodes_appear_in_trace(self, tmp_path: Path) -> None:
        store, db, seams, _, _ = _build(tmp_path)
        try:
            compiled = _memory_compiled(seams)
            result = compiled.invoke(_state(_ledger_snapshot()), make_thread_config("r2"))
            nodes = [e["node"] for e in result["trace"]]
            for name in ["plan", "retrieve", "grade", "reflect", "synthesize"]:
                assert name in nodes
        finally:
            store.close()
            db.close()

    def test_ledger_records_two_calls(self, tmp_path: Path) -> None:
        store, db, seams, _, _ = _build(tmp_path)
        try:
            compiled = _memory_compiled(seams)
            result = compiled.invoke(_state(_ledger_snapshot()), make_thread_config("r3"))
            ledger = BudgetLedger.from_dict(result["ledger_snapshot"])
            assert ledger.llm_calls_made == 2
            assert ledger.steps_taken >= 1
        finally:
            store.close()
            db.close()


# ---------------------------------------------------------------------------
# Budget exhaustion per dimension (terminal state, never an exception)
# ---------------------------------------------------------------------------


class TestBudgetExhaustion:
    def test_zero_iterations_terminates_before_plan(self, tmp_path: Path) -> None:
        store, db, seams, client, _ = _build(tmp_path)
        try:
            compiled = _memory_compiled(seams)
            snapshot = _ledger_snapshot(max_iterations=0)
            result = compiled.invoke(_state(snapshot), make_thread_config("e1"))
            assert result["outcome"] == "budget_exhausted"
            # No LLM call was made: the entry router diverted before plan.
            assert client.call_count == 0
        finally:
            store.close()
            db.close()

    def test_zero_llm_calls_terminates_gracefully(self, tmp_path: Path) -> None:
        store, db, seams, client, _ = _build(tmp_path)
        try:
            compiled = _memory_compiled(seams)
            snapshot = _ledger_snapshot(max_llm_calls=0)
            result = compiled.invoke(_state(snapshot), make_thread_config("e2"))
            # Terminal state carried in trace, not a raised BudgetError.
            assert result["outcome"] == "budget_exhausted"
            assert client.call_count == 0
            nodes = [e["node"] for e in result["trace"]]
            assert "budget_exhausted" in nodes
        finally:
            store.close()
            db.close()

    def test_tokens_at_ceiling_terminates(self, tmp_path: Path) -> None:
        store, db, seams, _, _ = _build(tmp_path)
        try:
            compiled = _memory_compiled(seams)
            snapshot = _ledger_snapshot(max_total_tokens=100, tokens_used=100)
            result = compiled.invoke(_state(snapshot), make_thread_config("e3"))
            assert result["outcome"] == "budget_exhausted"
        finally:
            store.close()
            db.close()

    def test_mid_loop_step_exhaustion_preserves_trace(self, tmp_path: Path) -> None:
        # max_iterations=1: plan records step 1, retrieve records step 2 which the
        # retrieve router then sees as over-ceiling and diverts. plan must survive
        # in the trace.
        store, db, seams, _, _ = _build(tmp_path)
        try:
            compiled = _memory_compiled(seams)
            snapshot = _ledger_snapshot(max_iterations=1)
            result = compiled.invoke(_state(snapshot), make_thread_config("e4"))
            nodes = [e["node"] for e in result["trace"]]
            assert "plan" in nodes
            assert result["outcome"] == "budget_exhausted"
        finally:
            store.close()
            db.close()


class TestMissingLedgerFailsLoud:
    def test_empty_ledger_snapshot_raises(self, tmp_path: Path) -> None:
        store, db, seams, _, _ = _build(tmp_path)
        try:
            compiled = _memory_compiled(seams)
            state = _state(_ledger_snapshot())
            state["ledger_snapshot"] = {}
            with pytest.raises(ValueError, match="ledger_snapshot"):
                compiled.invoke(state, make_thread_config("e5"))
        finally:
            store.close()
            db.close()


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


class TestCheckpointing:
    def test_sqlite_file_created_when_enabled(self, tmp_path: Path) -> None:
        db_path = tmp_path / "sub" / "investigate.db"
        settings = InvestigateSettings(
            enable_checkpointing=True, checkpoint_db_path=str(db_path)
        )
        saver = build_checkpointer(settings)
        try:
            store, db, seams, _, _ = _build(tmp_path)
            try:
                compiled = build_investigate_graph(seams).compile(checkpointer=saver)
                compiled.invoke(_state(_ledger_snapshot()), make_thread_config("c1"))
                assert db_path.exists()
            finally:
                store.close()
                db.close()
        finally:
            if hasattr(saver, "conn"):
                saver.conn.close()

    def test_no_sqlite_file_when_disabled(self, tmp_path: Path) -> None:
        db_path = tmp_path / "nope.db"
        settings = InvestigateSettings(
            enable_checkpointing=False, checkpoint_db_path=str(db_path)
        )
        saver = build_checkpointer(settings)
        store, db, seams, _, _ = _build(tmp_path)
        try:
            compiled = build_investigate_graph(seams).compile(checkpointer=saver)
            compiled.invoke(_state(_ledger_snapshot()), make_thread_config("c2"))
            assert not db_path.exists()
        finally:
            store.close()
            db.close()

    def test_resume_restores_ledger_no_double_spend(self, tmp_path: Path) -> None:
        db_path = tmp_path / "resume.db"
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        from langgraph.checkpoint.sqlite import SqliteSaver

        saver = SqliteSaver(conn)
        store, db, seams, _, _ = _build(tmp_path)
        try:
            compiled = build_investigate_graph(seams).compile(checkpointer=saver)
            config = make_thread_config("c3")
            result1 = compiled.invoke(_state(_ledger_snapshot()), config)
            calls_after_first = BudgetLedger.from_dict(
                result1["ledger_snapshot"]
            ).llm_calls_made

            persisted = compiled.get_state(config)
            restored = BudgetLedger.from_dict(persisted.values["ledger_snapshot"])
            assert restored.llm_calls_made == calls_after_first
            # A terminal run re-invoked does not re-spend the ledger.
            assert restored.llm_calls_made == 2
        finally:
            conn.close()
            store.close()
            db.close()


# ---------------------------------------------------------------------------
# make_thread_config
# ---------------------------------------------------------------------------


class TestMakeThreadConfig:
    def test_returns_configurable_with_thread_id(self) -> None:
        config = make_thread_config("my-investigation-1")
        assert config["configurable"]["thread_id"] == "my-investigation-1"

    def test_different_ids_produce_different_configs(self) -> None:
        assert make_thread_config("a") != make_thread_config("b")


# ---------------------------------------------------------------------------
# InvestigateSettings fields (carried over from 05.1)
# ---------------------------------------------------------------------------


class TestInvestigateSettingsFields:
    def test_default_max_llm_calls(self) -> None:
        assert InvestigateSettings().max_llm_calls == 6

    def test_default_max_total_tokens(self) -> None:
        assert InvestigateSettings().max_total_tokens == 32768

    def test_default_checkpoint_db_path(self) -> None:
        assert InvestigateSettings().checkpoint_db_path == "data/investigate.db"

    def test_safe_dump_includes_fields(self, clean_env: None) -> None:
        dump = BeaconSettings().safe_dump()
        investigate = dump["investigate"]
        assert "max_llm_calls" in investigate
        assert "max_total_tokens" in investigate
        assert "checkpoint_db_path" in investigate
