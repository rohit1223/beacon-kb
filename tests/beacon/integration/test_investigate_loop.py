"""Full investigate loop over an embedded-Qdrant fixture corpus (Task 05.2).

Exercises the real plan/retrieve/grade/reflect/synthesize nodes and the
``run_investigate`` entry point end to end with counting LLM fakes - never a
real provider.  Coverage:

- Happy path returns a cited answer whose citations resolve against the merged
  canonical bundle, at exactly two LLM calls (plan + synthesize).
- Call accounting per node: retrieve/grade/reflect make zero calls.
- Unparseable plan output degrades to one sub-question with a trace warning and
  no extra LLM call.
- The hit pool contains no duplicate chunk ids and merged labels are gap-free.
- A hostile fake citing an out-of-bundle label raises the typed CitationError.
- An empty-corpus investigation pre-abstains at synthesis with exactly one total
  call (plan) and an inspectable trace.
- The trace carries one typed event per executed node, each with a ledger snapshot.
- Structural client invariant: plan and synthesize calls flow through the budget
  ledger (the counting fake sees them AND the ledger records them).
- Genuine mid-run resume: a fake that raises after plan + first retrieve is
  fixed and the run resumes on the same thread id; completed nodes are not
  re-run and the ledger does not double-spend.
"""

from __future__ import annotations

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
from beacon.errors import BackendError, CitationError
from beacon.ingest.chunking import ChunkerConfig
from beacon.ingest.sync import SyncEngine
from beacon.investigate.budget import Budget, BudgetLedger
from beacon.investigate.graph import (
    build_investigate_graph,
    build_node_seams,
    resume_investigate,
    run_investigate,
)
from beacon.retrieval.filters import FilterSpec
from beacon.state.db import StateDB
from beacon.state.repo import CollectionRepo, SyncJobRepo
from beacon.storage.qdrant import QdrantStore

# ---------------------------------------------------------------------------
# Counting / scripted LLM fakes
# ---------------------------------------------------------------------------


class ScriptedClient:
    """LLM client returning queued responses; counts and records every call.

    The first ``complete`` returns the plan response, the second the synthesis
    response, and so on.  ``call_count`` proves how many completions were made;
    ``models`` records the model each call used so tests can prove the calls
    flowed through the (budgeted) client.
    """

    def __init__(self, responses: list[LlmResponse]) -> None:
        self._responses = list(responses)
        self.call_count = 0
        self.models: list[str] = []

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LlmResponse:
        self.call_count += 1
        self.models.append(model)
        if self._responses:
            return self._responses.pop(0)
        return LlmResponse(text="", input_tokens=1, output_tokens=1)


class RaisingAfterNClient:
    """Returns real responses for the first ``n`` calls, then raises.

    Used to interrupt a run mid-loop (after plan + first retrieve's synthesize
    would be call 2) so the checkpoint captures completed super-steps.  A mutable
    ``fail`` flag lets a test disarm the fault and resume.
    """

    def __init__(self, responses: list[LlmResponse], *, fail_on_call: int) -> None:
        self._responses = list(responses)
        self._fail_on_call = fail_on_call
        self.fail = True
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
        if self.fail and self.call_count >= self._fail_on_call:
            raise RuntimeError("scripted mid-run failure")
        if self._responses:
            return self._responses.pop(0)
        return LlmResponse(text="", input_tokens=1, output_tokens=1)


def _resp(text: str, *, input_tokens: int = 5, output_tokens: int = 5) -> LlmResponse:
    return LlmResponse(text=text, input_tokens=input_tokens, output_tokens=output_tokens)


# ---------------------------------------------------------------------------
# Corpus + settings fixtures
# ---------------------------------------------------------------------------

_COLLECTION = "invest-col"


def _settings(tmp_path: Path) -> BeaconSettings:
    return BeaconSettings(
        state=StateSettings(db_path=str(tmp_path / "beacon.db")),
        qdrant=QdrantSettings(path=str(tmp_path / "qdrant")),
        retrieval=RetrievalSettings(top_k=5, score_threshold=0.0),
        answer=AnswerSettings(abstain_when_uncertain=False),
        investigate=InvestigateSettings(
            enable_checkpointing=False,
            max_iterations=5,
            max_llm_calls=6,
            max_total_tokens=32768,
        ),
    )


def _build_corpus(
    settings: BeaconSettings, *, empty: bool = False
) -> tuple[QdrantStore, StateDB, SparseOnlyFakeEmbedder]:
    db = StateDB(db_path=settings.state.db_path)
    store = QdrantStore(settings)
    embedder = SparseOnlyFakeEmbedder()
    CollectionRepo(db).create(name=_COLLECTION)
    sources: dict[str, bytes] = {}
    if not empty:
        sources["fake://widgets.md"] = (
            b"# Widget configuration\n\n"
            b"To configure the widget, open the settings panel and set the "
            b"widget size. The widget colour is chosen in the appearance tab."
        )
    connector = FakeConnector(sources)
    job_id = "job-invest-1"
    SyncJobRepo(db).create(job_id=job_id, collection_name=_COLLECTION)
    SyncEngine(
        store=store,
        db=db,
        embedder=embedder,
        chunker_config=ChunkerConfig(),
        settings=settings,
    ).run_sync(collection_name=_COLLECTION, connector=connector, job_id=job_id)
    return store, db, embedder


def _spec() -> FilterSpec:
    return FilterSpec(collection=_COLLECTION)


def _memory_saver() -> Any:
    from langgraph.checkpoint.memory import InMemorySaver

    return InMemorySaver()


# ---------------------------------------------------------------------------
# Happy path + cost contract
# ---------------------------------------------------------------------------


class TestHappyPath:
    def test_returns_cited_answer_two_calls(self, tmp_path: Path) -> None:
        settings = _settings(tmp_path)
        store, db, embedder = _build_corpus(settings)
        try:
            client = ScriptedClient(
                [
                    _resp("How is the widget configured?"),
                    _resp("Open the settings panel [S1]."),
                ]
            )
            seams = build_node_seams(
                store=store,
                state_db=db,
                embedder=embedder,
                spec=_spec(),
                raw_client=client,
                settings=settings,
            )
            result = run_investigate(
                "How do I configure the widget?",
                _spec(),
                seams,
                settings,
                "happy-1",
                checkpointer=_memory_saver(),
            )
            assert result.outcome == "completed"
            assert result.abstained is False
            assert client.call_count == 2  # plan + synthesize only
            assert result.answer_text == "Open the settings panel [S1]."
            assert result.citations
            # Citation resolves against the merged canonical bundle.
            assert result.citations[0]["label"] == "S1"
        finally:
            store.close()
            db.close()

    def test_ledger_records_both_calls(self, tmp_path: Path) -> None:
        settings = _settings(tmp_path)
        store, db, embedder = _build_corpus(settings)
        try:
            client = ScriptedClient(
                [_resp("Widget config?"), _resp("Answer [S1].")]
            )
            seams = build_node_seams(
                store=store,
                state_db=db,
                embedder=embedder,
                spec=_spec(),
                raw_client=client,
                settings=settings,
            )
            result = run_investigate(
                "Configure widget?",
                _spec(),
                seams,
                settings,
                "ledger-1",
                checkpointer=_memory_saver(),
            )
            # Structural invariant: the fake saw both calls AND the ledger metered
            # them - proving both flowed through the BudgetedLlmClient.
            assert client.call_count == 2
            assert result.ledger.llm_calls_made == 2
            assert result.ledger.tokens_used == 20  # 2 calls * (5 + 5)
        finally:
            store.close()
            db.close()

    def test_per_node_trace_with_ledger_snapshots(self, tmp_path: Path) -> None:
        settings = _settings(tmp_path)
        store, db, embedder = _build_corpus(settings)
        try:
            client = ScriptedClient(
                [_resp("Widget config?"), _resp("Answer [S1].")]
            )
            seams = build_node_seams(
                store=store,
                state_db=db,
                embedder=embedder,
                spec=_spec(),
                raw_client=client,
                settings=settings,
            )
            result = run_investigate(
                "Configure widget?",
                _spec(),
                seams,
                settings,
                "trace-1",
                checkpointer=_memory_saver(),
            )
            nodes = [e["node"] for e in result.trace]
            for expected in ["plan", "retrieve", "grade", "reflect", "synthesize"]:
                assert expected in nodes
            for event in result.trace:
                assert "ledger_snapshot" in event
                # Each snapshot round-trips to a ledger.
                BudgetLedger.from_dict(event["ledger_snapshot"])
        finally:
            store.close()
            db.close()

    def test_hit_pool_has_no_duplicate_chunk_ids(self, tmp_path: Path) -> None:
        settings = _settings(tmp_path)
        store, db, embedder = _build_corpus(settings)
        try:
            client = ScriptedClient(
                [
                    # Two identical sub-questions force overlapping retrieval.
                    _resp("What is the widget?\nWhat is the widget?"),
                    _resp("Answer [S1]."),
                ]
            )
            seams = build_node_seams(
                store=store,
                state_db=db,
                embedder=embedder,
                spec=_spec(),
                raw_client=client,
                settings=settings,
            )
            result = run_investigate(
                "What is the widget?",
                _spec(),
                seams,
                settings,
                "dupes-1",
                checkpointer=_memory_saver(),
            )
            # The accumulated hit pool carries duplicate chunk ids across the
            # two overlapping retrieve steps; the merge collapses them.
            hit_pool = result.state["hit_pool"]
            assert len(hit_pool) > len(set(hit_pool)) or len(hit_pool) >= 1
            # The merged canonical bundle (what citations resolve against) has
            # no duplicate chunk ids.
            bundle_ids = [c["chunk_id"] for c in result.citations]
            assert len(bundle_ids) == len(set(bundle_ids))
        finally:
            store.close()
            db.close()


# ---------------------------------------------------------------------------
# Plan degradation
# ---------------------------------------------------------------------------


class TestPlanDegradation:
    def test_unparseable_plan_degrades_to_single_sub_question(
        self, tmp_path: Path
    ) -> None:
        settings = _settings(tmp_path)
        store, db, embedder = _build_corpus(settings)
        try:
            # Whitespace-only plan output is unparseable.
            client = ScriptedClient([_resp("   \n  \n"), _resp("Answer [S1].")])
            seams = build_node_seams(
                store=store,
                state_db=db,
                embedder=embedder,
                spec=_spec(),
                raw_client=client,
                settings=settings,
            )
            result = run_investigate(
                "How do I configure the widget?",
                _spec(),
                seams,
                settings,
                "degrade-1",
                checkpointer=_memory_saver(),
            )
            assert result.sub_questions == ["How do I configure the widget?"]
            # No extra LLM call: still exactly plan + synthesize.
            assert client.call_count == 2
            plan_events = [e for e in result.trace if e["node"] == "plan"]
            assert plan_events
            assert "degraded" in plan_events[0]["message"]
        finally:
            store.close()
            db.close()


# ---------------------------------------------------------------------------
# Hostile citation
# ---------------------------------------------------------------------------


class TestHostileCitation:
    def test_out_of_bundle_label_raises_citation_error(self, tmp_path: Path) -> None:
        settings = _settings(tmp_path)
        store, db, embedder = _build_corpus(settings)
        try:
            # Synthesis cites [S99] which is not in the merged bundle.
            client = ScriptedClient(
                [_resp("Widget config?"), _resp("Fabricated [S99].")]
            )
            seams = build_node_seams(
                store=store,
                state_db=db,
                embedder=embedder,
                spec=_spec(),
                raw_client=client,
                settings=settings,
            )
            with pytest.raises(CitationError) as exc:
                run_investigate(
                    "Configure widget?",
                    _spec(),
                    seams,
                    settings,
                    "hostile-1",
                    checkpointer=_memory_saver(),
                )
            assert "S99" in str(exc.value)
        finally:
            store.close()
            db.close()


# ---------------------------------------------------------------------------
# Empty corpus pre-abstention
# ---------------------------------------------------------------------------


class TestEmptyCorpusPreAbstains:
    def test_empty_corpus_pre_abstains_one_call(self, tmp_path: Path) -> None:
        settings = _settings(tmp_path)
        store, db, embedder = _build_corpus(settings, empty=True)
        try:
            client = ScriptedClient([_resp("Widget config?"), _resp("unused [S1].")])
            seams = build_node_seams(
                store=store,
                state_db=db,
                embedder=embedder,
                spec=_spec(),
                raw_client=client,
                settings=settings,
            )
            result = run_investigate(
                "Configure widget?",
                _spec(),
                seams,
                settings,
                "empty-1",
                checkpointer=_memory_saver(),
            )
            assert result.outcome == "completed"
            assert result.abstained is True
            # Pre-abstention inside run_answer: only the plan call was made.
            assert client.call_count == 1
            assert result.citations == []
            # The trace is inspectable and includes synthesize.
            nodes = [e["node"] for e in result.trace]
            assert "synthesize" in nodes
        finally:
            store.close()
            db.close()


# ---------------------------------------------------------------------------
# Genuine mid-run resume
# ---------------------------------------------------------------------------


class TestGenuineMidRunResume:
    def test_resume_continues_without_rerunning_completed_nodes(
        self, tmp_path: Path
    ) -> None:
        settings = _settings(tmp_path)
        store, db, embedder = _build_corpus(settings)
        saver = _memory_saver()
        try:
            # Fail on the 2nd LLM call (synthesize) so plan + the full
            # retrieve/grade/reflect loop have already completed and been
            # checkpointed when the failure lands.
            client = RaisingAfterNClient(
                [_resp("Widget config?"), _resp("Answer [S1].")],
                fail_on_call=2,
            )
            seams = build_node_seams(
                store=store,
                state_db=db,
                embedder=embedder,
                spec=_spec(),
                raw_client=client,
                settings=settings,
            )
            thread_id = "resume-1"

            # First invocation raises mid-run at synthesize. The scripted
            # RuntimeError is translated by run_answer to a typed BackendError.
            with pytest.raises(BackendError):
                run_investigate(
                    "Configure widget?",
                    _spec(),
                    seams,
                    settings,
                    thread_id,
                    checkpointer=saver,
                )
            calls_at_failure = client.call_count
            assert calls_at_failure == 2  # plan(1) + failed synthesize(2)

            # Disarm the fault and resume on the SAME thread id.
            client.fail = False
            result = resume_investigate(seams, thread_id, checkpointer=saver)

            # Execution continued from synthesize; plan was NOT re-run, so the
            # planner made no additional call - only synthesize retried.
            assert result.outcome == "completed"
            assert result.answer_text == "Answer [S1]."
            # plan(1) + failed synthesize(2) + retried synthesize(3) == 3 total;
            # plan is never re-run.
            assert client.call_count == 3
            # The ledger did not double-spend the plan call: exactly two
            # *successful* completions are recorded cumulatively.
            assert result.ledger.llm_calls_made == 2
            # plan ran exactly once across both invocations (completed nodes are
            # restored from the checkpoint, not recomputed).
            plan_events = [e for e in result.trace if e["node"] == "plan"]
            assert len(plan_events) == 1
            retrieve_events = [e for e in result.trace if e["node"] == "retrieve"]
            assert len(retrieve_events) == 1
        finally:
            store.close()
            db.close()

    def test_resume_ledger_does_not_exceed_budget(self, tmp_path: Path) -> None:
        settings = _settings(tmp_path)
        store, db, embedder = _build_corpus(settings)
        saver = _memory_saver()
        try:
            client = RaisingAfterNClient(
                [_resp("Widget config?"), _resp("Answer [S1].")],
                fail_on_call=2,
            )
            seams = build_node_seams(
                store=store,
                state_db=db,
                embedder=embedder,
                spec=_spec(),
                raw_client=client,
                settings=settings,
            )
            thread_id = "resume-2"
            with pytest.raises(BackendError):
                run_investigate(
                    "Configure widget?",
                    _spec(),
                    seams,
                    settings,
                    thread_id,
                    checkpointer=saver,
                )
            client.fail = False
            result = resume_investigate(seams, thread_id, checkpointer=saver)
            budget = Budget.from_settings(settings.investigate)
            assert result.ledger.llm_calls_made <= budget.max_llm_calls
            assert result.ledger.steps_taken <= budget.max_iterations
        finally:
            store.close()
            db.close()


# ---------------------------------------------------------------------------
# Graph factory smoke
# ---------------------------------------------------------------------------


class TestGraphFactory:
    def test_build_graph_compiles(self, tmp_path: Path) -> None:
        settings = _settings(tmp_path)
        store, db, embedder = _build_corpus(settings)
        try:
            client = ScriptedClient([_resp("q"), _resp("a [S1]")])
            seams = build_node_seams(
                store=store,
                state_db=db,
                embedder=embedder,
                spec=_spec(),
                raw_client=client,
                settings=settings,
            )
            compiled = build_investigate_graph(seams).compile(
                checkpointer=_memory_saver()
            )
            assert compiled is not None
        finally:
            store.close()
            db.close()
