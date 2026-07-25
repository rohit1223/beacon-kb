"""Unit tests for Task 06.2: budget config, input-token gate, cost, rerank knob.

Covers, all offline with deterministic fakes:

- ``RetrievalSettings.token_budget`` / ``rerank`` and
  ``AnswerSettings.max_input_tokens`` defaults, env overrides, and threading
  through both routes and the transport-free pipeline.
- Behavior-preserving defaults: the config defaults reproduce the historical
  behavior exactly (8192 budget, gate off, rerank stage skipped).
- The pre-call input-token gate: typed BudgetError with ZERO provider calls
  on breach, reading the BudgetRecap totals assembly already computed.
- Deterministic best-effort cost capture: real cost for known models, 0.0 for
  unknown models, never an exception path.
- The rerank knob: FakeScorer-driven reordering of only the fused candidates,
  with no sentence-transformers import and zero LLM calls.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from tests.beacon.fakes import FakeConnector, SparseOnlyFakeEmbedder

from beacon.answer.generate import LlmResponse, estimate_cost_usd, run_answer
from beacon.config import (
    AnswerSettings,
    BeaconSettings,
    QdrantSettings,
    RetrievalSettings,
    StateSettings,
)
from beacon.errors import BudgetError
from beacon.ingest.chunking import ChunkerConfig
from beacon.ingest.sync import SyncEngine
from beacon.models import (
    BudgetRecap,
    Evidence,
    EvidenceBundle,
    EvidenceRole,
)
from beacon.retrieval.filters import FilterSpec
from beacon.retrieval.pipeline import TOKEN_BUDGET, run_search_pipeline
from beacon.server.app import create_app
from beacon.state.db import StateDB
from beacon.state.repo import CollectionRepo, SyncJobRepo
from beacon.storage.qdrant import QdrantStore

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


@dataclass
class CountingLlmClient:
    """LLM client that counts calls and returns a canned cited answer."""

    call_count: int = field(default=0, init=False)
    canned_text: str = field(default="Grounded answer [S1].")

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LlmResponse:
        self.call_count += 1
        return LlmResponse(text=self.canned_text, input_tokens=10, output_tokens=20)


class KeywordScorer:
    """Deterministic scorer: pairs whose text contains the keyword win."""

    def __init__(self, keyword: str) -> None:
        self._keyword = keyword
        self.calls: list[list[tuple[str, str]]] = []

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.calls.append(pairs)
        return [1.0 if self._keyword in text else 0.0 for _, text in pairs]


def _bundle(tokens_packed: int) -> EvidenceBundle:
    """Build a one-HIT bundle whose recap reports *tokens_packed* tokens."""
    evidence = Evidence(
        chunk_id="c" * 64,
        label="S1",
        role=EvidenceRole.HIT,
        score=0.5,
        text="The widget settings live in the panel.",
    )
    recap = BudgetRecap(
        requested=1,
        packed=1,
        skipped=0,
        tokens_packed=tokens_packed,
        token_budget=8192,
    )
    return EvidenceBundle(evidence=[evidence], recap=recap)


# ---------------------------------------------------------------------------
# Corpus helpers (embedded Qdrant, deterministic sparse-only fake embedder)
# ---------------------------------------------------------------------------

_TWO_DOCS: dict[str, bytes] = {
    "fake://alpha.md": (
        b"# Widget alpha\n\nThe alpha widget panel controls the blue settings."
    ),
    "fake://beta.md": (
        b"# Widget beta\n\nThe beta widget panel controls the red settings."
    ),
}


def _settings(
    tmp_path: Path,
    *,
    retrieval: RetrievalSettings | None = None,
    answer: AnswerSettings | None = None,
) -> BeaconSettings:
    settings = BeaconSettings(
        state=StateSettings(db_path=str(tmp_path / "beacon.db")),
        qdrant=QdrantSettings(path=str(tmp_path / "qdrant")),
    )
    if retrieval is not None:
        settings.retrieval = retrieval
    if answer is not None:
        settings.answer = answer
    return settings


def _build_corpus(
    settings: BeaconSettings,
    docs: dict[str, bytes],
    collection: str = "test-col",
) -> None:
    """Sync *docs* into *collection* so it reaches READY state."""
    db = StateDB(db_path=settings.state.db_path)
    store = QdrantStore(settings)
    try:
        CollectionRepo(db).create(name=collection)
        job_id = f"job-{collection}-1"
        SyncJobRepo(db).create(job_id=job_id, collection_name=collection)
        SyncEngine(
            store=store,
            db=db,
            embedder=SparseOnlyFakeEmbedder(),
            chunker_config=ChunkerConfig(),
            settings=settings,
        ).run_sync(
            collection_name=collection,
            connector=FakeConnector(docs),
            job_id=job_id,
        )
    finally:
        db.close()
        store.close()


def _search_bundle(
    settings: BeaconSettings,
    *,
    rerank: bool = False,
    rerank_scorer: KeywordScorer | None = None,
    token_budget: int = TOKEN_BUDGET,
) -> EvidenceBundle:
    """Run the transport-free pipeline against the synced corpus."""
    db = StateDB(db_path=settings.state.db_path)
    store = QdrantStore(settings)
    try:
        return run_search_pipeline(
            state_db=db,
            store=store,
            embedder=SparseOnlyFakeEmbedder(),
            spec=FilterSpec(collection="test-col"),
            query_text="widget panel settings",
            top_k=5,
            token_budget=token_budget,
            rerank=rerank,
            rerank_scorer=rerank_scorer,
        )
    finally:
        db.close()
        store.close()


# ---------------------------------------------------------------------------
# Config fields: defaults, env overrides, safe_dump
# ---------------------------------------------------------------------------


class TestBudgetConfigFields:
    def test_token_budget_default_matches_historical_constant(self) -> None:
        """The config default must reproduce the TOKEN_BUDGET constant exactly."""
        assert RetrievalSettings().token_budget == 8192
        assert RetrievalSettings().token_budget == TOKEN_BUDGET

    def test_max_input_tokens_default_is_unlimited(self) -> None:
        assert AnswerSettings().max_input_tokens == 0

    def test_rerank_default_is_off(self) -> None:
        assert RetrievalSettings().rerank is False

    def test_env_overrides(
        self, clean_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BEACON_RETRIEVAL__TOKEN_BUDGET", "1234")
        monkeypatch.setenv("BEACON_RETRIEVAL__RERANK", "true")
        monkeypatch.setenv("BEACON_ANSWER__MAX_INPUT_TOKENS", "777")
        settings = BeaconSettings()
        assert settings.retrieval.token_budget == 1234
        assert settings.retrieval.rerank is True
        assert settings.answer.max_input_tokens == 777

    def test_safe_dump_carries_new_fields(self) -> None:
        dump = BeaconSettings().safe_dump()
        assert dump["retrieval"]["token_budget"] == 8192
        assert dump["retrieval"]["rerank"] is False
        assert dump["answer"]["max_input_tokens"] == 0


# ---------------------------------------------------------------------------
# Input-token gate
# ---------------------------------------------------------------------------


class TestInputTokenGate:
    def test_breach_raises_budget_error_with_zero_calls(self) -> None:
        client = CountingLlmClient()
        with pytest.raises(BudgetError) as excinfo:
            run_answer(
                _bundle(tokens_packed=100),
                "widget?",
                client,
                model="fake-answer-model",
                max_input_tokens=50,
            )
        assert excinfo.value.kind.value == "budget"
        assert client.call_count == 0, "The gate must fire before ANY provider call"

    def test_exact_fit_is_not_a_breach(self) -> None:
        """The gate breaches only when the bundle strictly exceeds the ceiling."""
        client = CountingLlmClient()
        result = run_answer(
            _bundle(tokens_packed=100),
            "widget?",
            client,
            model="fake-answer-model",
            max_input_tokens=100,
        )
        assert client.call_count == 1
        assert result.abstained is False

    def test_default_zero_is_a_no_op(self) -> None:
        """max_input_tokens=0 (the default) changes nothing, however large the bundle."""
        client = CountingLlmClient()
        result = run_answer(
            _bundle(tokens_packed=10_000_000),
            "widget?",
            client,
            model="fake-answer-model",
        )
        assert client.call_count == 1
        assert result.abstained is False

    def test_gate_uses_recap_not_retokenization(self) -> None:
        """The gate reads BudgetRecap.tokens_packed, not the evidence text."""
        client = CountingLlmClient()
        # Tiny text but a recap claiming a huge total: the recap must win.
        with pytest.raises(BudgetError):
            run_answer(
                _bundle(tokens_packed=99_999),
                "widget?",
                client,
                model="fake-answer-model",
                max_input_tokens=10,
            )
        assert client.call_count == 0


# ---------------------------------------------------------------------------
# Cost capture
# ---------------------------------------------------------------------------


class TestCostCapture:
    def test_known_model_yields_positive_cost(self) -> None:
        cost = estimate_cost_usd(
            model="gpt-4o-mini", input_tokens=1000, output_tokens=500
        )
        assert cost > 0.0

    def test_unknown_model_yields_zero_without_error(self) -> None:
        cost = estimate_cost_usd(
            model="fake-model-that-does-not-exist", input_tokens=1000, output_tokens=500
        )
        assert cost == 0.0

    def test_cost_is_deterministic(self) -> None:
        first = estimate_cost_usd(model="gpt-4o-mini", input_tokens=123, output_tokens=45)
        second = estimate_cost_usd(model="gpt-4o-mini", input_tokens=123, output_tokens=45)
        assert first == second

    def test_answer_diagnostics_carry_cost_for_known_model(self) -> None:
        client = CountingLlmClient()
        result = run_answer(
            _bundle(tokens_packed=10), "widget?", client, model="gpt-4o-mini"
        )
        assert result.abstained is False
        assert result.diagnostics.input_tokens == 10
        assert result.diagnostics.output_tokens == 20
        assert result.diagnostics.cost_usd > 0.0

    def test_answer_diagnostics_cost_is_zero_for_unknown_model(self) -> None:
        client = CountingLlmClient()
        result = run_answer(
            _bundle(tokens_packed=10), "widget?", client, model="fake-answer-model"
        )
        assert result.abstained is False
        assert result.diagnostics.cost_usd == 0.0

    def test_pre_abstention_cost_is_zero(self) -> None:
        """Zero provider calls means zero cost."""
        client = CountingLlmClient()
        empty = EvidenceBundle(
            evidence=[],
            recap=BudgetRecap(
                requested=0, packed=0, skipped=0, tokens_packed=0, token_budget=8192
            ),
        )
        result = run_answer(empty, "widget?", client, model="gpt-4o-mini")
        assert result.abstained is True
        assert client.call_count == 0
        assert result.diagnostics.cost_usd == 0.0

    def test_post_abstention_carries_real_call_cost(self) -> None:
        """A declined call still consumed tokens; its cost is recorded."""
        from beacon.answer.abstention import ABSTAIN_SENTINEL

        client = CountingLlmClient(canned_text=ABSTAIN_SENTINEL)
        result = run_answer(
            _bundle(tokens_packed=10), "widget?", client, model="gpt-4o-mini"
        )
        assert result.abstained is True
        assert client.call_count == 1
        assert result.diagnostics.cost_usd > 0.0


# ---------------------------------------------------------------------------
# Rerank knob (transport-free pipeline)
# ---------------------------------------------------------------------------


class TestRerankKnobPipeline:
    def test_disabled_rerank_never_touches_the_scorer(self, tmp_path: Path) -> None:
        settings = _settings(tmp_path)
        _build_corpus(settings, _TWO_DOCS)
        scorer = KeywordScorer("beta")

        bundle = _search_bundle(settings, rerank=False, rerank_scorer=scorer)

        assert bundle.evidence, "Expected hits for a matching query"
        assert scorer.calls == [], "rerank=False must skip the stage entirely"

    def test_enabled_rerank_reorders_only_the_fused_candidates(
        self, tmp_path: Path
    ) -> None:
        settings = _settings(tmp_path)
        _build_corpus(settings, _TWO_DOCS)

        fused = _search_bundle(settings, rerank=False)
        fused_hit_ids = [
            ev.chunk_id for ev in fused.evidence if ev.role is EvidenceRole.HIT
        ]
        assert len(fused_hit_ids) == 2, "Both docs must match the query"

        # Favor whichever document fused ranking placed SECOND, so the
        # reorder is observable and independent of the fused tie-breaks.
        second_uri = next(
            ev.snippet.source_uri
            for ev in fused.evidence
            if ev.role is EvidenceRole.HIT and ev.chunk_id == fused_hit_ids[1]
            and ev.snippet is not None
        )
        keyword = "beta" if "beta" in second_uri else "alpha"
        scorer = KeywordScorer(keyword)

        reranked = _search_bundle(settings, rerank=True, rerank_scorer=scorer)
        reranked_hits = [
            ev for ev in reranked.evidence if ev.role is EvidenceRole.HIT
        ]

        # Bounded: a permutation of the same candidates, nothing added/dropped.
        assert {ev.chunk_id for ev in reranked_hits} == set(fused_hit_ids)
        # Reordered: the scorer's favorite is now first.
        first_snippet = reranked_hits[0].snippet
        assert first_snippet is not None
        assert keyword in first_snippet.source_uri
        # The scorer saw exactly one batch of (query, chunk_text) pairs.
        assert len(scorer.calls) == 1
        assert len(scorer.calls[0]) == len(fused_hit_ids)

    def test_rerank_with_fake_scorer_never_imports_sentence_transformers(
        self, tmp_path: Path
    ) -> None:
        settings = _settings(tmp_path)
        _build_corpus(settings, _TWO_DOCS)

        _search_bundle(settings, rerank=True, rerank_scorer=KeywordScorer("beta"))

        assert "sentence_transformers" not in sys.modules


# ---------------------------------------------------------------------------
# End-to-end threading through the routes
# ---------------------------------------------------------------------------


class TestRouteThreading:
    def test_env_token_budget_reaches_the_search_recap(
        self,
        tmp_path: Path,
        clean_env: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """BEACON_RETRIEVAL__TOKEN_BUDGET changes the assembly budget end to end."""
        monkeypatch.setenv("BEACON_RETRIEVAL__TOKEN_BUDGET", "1234")
        settings = _settings(tmp_path)
        assert settings.retrieval.token_budget == 1234
        _build_corpus(settings, _TWO_DOCS)

        app = create_app(settings)
        with TestClient(app, raise_server_exceptions=False) as c:
            app.state.embedder = SparseOnlyFakeEmbedder()
            r = c.post(
                "/search",
                json={"collection": "test-col", "query": "widget panel settings"},
            )
        assert r.status_code == 200
        assert r.json()["recap"]["token_budget"] == 1234

    def test_default_token_budget_reproduces_current_behavior(
        self, tmp_path: Path, clean_env: None
    ) -> None:
        """With no override the recap reports the historical 8192 budget."""
        settings = _settings(tmp_path)
        _build_corpus(settings, _TWO_DOCS)

        app = create_app(settings)
        with TestClient(app, raise_server_exceptions=False) as c:
            app.state.embedder = SparseOnlyFakeEmbedder()
            r = c.post(
                "/search",
                json={"collection": "test-col", "query": "widget panel settings"},
            )
        assert r.status_code == 200
        assert r.json()["recap"]["token_budget"] == 8192

    def test_answer_route_budget_breach_is_a_402_problem_with_zero_calls(
        self, tmp_path: Path, clean_env: None
    ) -> None:
        settings = _settings(
            tmp_path, answer=AnswerSettings(max_input_tokens=1)
        )
        _build_corpus(settings, _TWO_DOCS)

        app = create_app(settings)
        counting = CountingLlmClient()
        with TestClient(app, raise_server_exceptions=False) as c:
            app.state.llm_client = counting
            app.state.embedder = SparseOnlyFakeEmbedder()
            r = c.post(
                "/answer",
                json={"collection": "test-col", "query": "widget panel settings"},
            )

        assert r.status_code == 402
        body = r.json()
        assert body.get("kind") == "budget"
        assert r.headers["content-type"].startswith("application/problem+json")
        assert counting.call_count == 0

    def test_answer_route_default_budget_is_a_no_op(
        self, tmp_path: Path, clean_env: None
    ) -> None:
        """Default max_input_tokens=0 answers normally with exactly one call."""
        settings = _settings(tmp_path)
        _build_corpus(settings, _TWO_DOCS)

        app = create_app(settings)
        counting = CountingLlmClient()
        with TestClient(app, raise_server_exceptions=False) as c:
            app.state.llm_client = counting
            app.state.embedder = SparseOnlyFakeEmbedder()
            r = c.post(
                "/answer",
                json={"collection": "test-col", "query": "widget panel settings"},
            )

        assert r.status_code == 200
        assert r.json()["abstained"] is False
        assert counting.call_count == 1

    def test_answer_response_serializes_cost_usd(
        self, tmp_path: Path, clean_env: None
    ) -> None:
        """AnswerDiagnostics.cost_usd reaches the wire (0.0 for the fake model)."""
        settings = _settings(tmp_path)
        _build_corpus(settings, _TWO_DOCS)

        app = create_app(settings)
        with TestClient(app, raise_server_exceptions=False) as c:
            app.state.llm_client = CountingLlmClient()
            app.state.embedder = SparseOnlyFakeEmbedder()
            r = c.post(
                "/answer",
                json={"collection": "test-col", "query": "widget panel settings"},
            )

        assert r.status_code == 200
        diagnostics = r.json()["diagnostics"]
        assert "cost_usd" in diagnostics
        assert diagnostics["cost_usd"] >= 0.0
        assert diagnostics["input_tokens"] == 10
        assert diagnostics["output_tokens"] == 20

    def test_rerank_knob_threads_through_the_search_route(
        self, tmp_path: Path, clean_env: None
    ) -> None:
        """retrieval.rerank=True drives the injected scorer via app.state."""
        settings = _settings(tmp_path, retrieval=RetrievalSettings(rerank=True))
        _build_corpus(settings, _TWO_DOCS)

        app = create_app(settings)
        scorer = KeywordScorer("beta")
        with TestClient(app, raise_server_exceptions=False) as c:
            app.state.embedder = SparseOnlyFakeEmbedder()
            app.state.rerank_scorer = scorer
            r = c.post(
                "/search",
                json={"collection": "test-col", "query": "widget panel settings"},
            )

        assert r.status_code == 200
        assert len(scorer.calls) == 1, "The route must thread the rerank knob"
        assert "sentence_transformers" not in sys.modules
