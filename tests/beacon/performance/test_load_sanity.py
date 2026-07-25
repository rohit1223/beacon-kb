"""Bounded in-process load sanity for /search and /answer (Task 06.3).

These are not benchmarks.  They catch leaks and quadratic regressions and hold
the /answer one-call contract under repetition, using only the in-process
``TestClient`` against a synced fixture corpus - no external load infrastructure.

The ceilings are deliberately generous.  Embedded Qdrant on a shared CI runner
is jittery, so the latency ceiling is loose and the memory bound coarse (a wide
``tracemalloc`` margin): the goal is to fail on a leak or an O(n^2) blow-up, not
to flake on a slow runner.  All I/O uses offline fakes.
"""

from __future__ import annotations

import time
import tracemalloc
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.beacon.fakes import FakeConnector, SparseOnlyFakeEmbedder

from beacon.answer.generate import LlmResponse
from beacon.config import BeaconSettings, QdrantSettings, StateSettings
from beacon.ingest.chunking import ChunkerConfig
from beacon.ingest.sync import SyncEngine
from beacon.server.app import create_app
from beacon.state.db import StateDB
from beacon.state.repo import CollectionRepo, SyncJobRepo
from beacon.storage.qdrant import QdrantStore

pytestmark = pytest.mark.performance

# Iteration counts (bounded, in-process).
_SEARCH_ITERATIONS = 200
_ANSWER_ITERATIONS = 50

# Generous ceilings: catch pathological regressions only, never flake CI.
_MAX_MEAN_LATENCY_S = 2.0
_MAX_TRACEMALLOC_GROWTH_BYTES = 64 * 1024 * 1024  # 64 MiB wide margin.


class _CountingLlmClient:
    """LLM client that returns a canned cited answer and counts calls."""

    def __init__(self) -> None:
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
        return LlmResponse(
            text="Based on the evidence [S1].", input_tokens=10, output_tokens=20
        )


def _build_ready_corpus(settings: BeaconSettings, collection: str) -> None:
    """Sync a small fixture corpus so the collection reaches READY."""
    docs = {
        f"fake://doc{i}.md": (
            f"# Topic {i}\n\nContent about widgets and settings number {i}."
        ).encode()
        for i in range(8)
    }
    db = StateDB(db_path=settings.state.db_path)
    store = QdrantStore(settings)
    try:
        CollectionRepo(db).create(name=collection)
        connector = FakeConnector(docs)
        job_id = f"job-{collection}"
        SyncJobRepo(db).create(job_id=job_id, collection_name=collection)
        SyncEngine(
            store=store,
            db=db,
            embedder=SparseOnlyFakeEmbedder(),
            chunker_config=ChunkerConfig(),
            settings=settings,
        ).run_sync(collection_name=collection, connector=connector, job_id=job_id)
    finally:
        db.close()
        store.close()


def _settings(tmp_path: Any) -> BeaconSettings:
    (tmp_path / "qdrant").mkdir(exist_ok=True)
    return BeaconSettings(
        state=StateSettings(db_path=str(tmp_path / "beacon.db")),
        qdrant=QdrantSettings(path=str(tmp_path / "qdrant")),
    )


def test_search_load_bounded_latency_and_memory(tmp_path: Any) -> None:
    """200 sequential /search requests all succeed within loose bounds.

    Asserts every response is 200, the mean latency stays under a generous
    ceiling, and heap growth (tracemalloc) after warm-up stays within a wide
    margin - a leak or quadratic accumulation would blow past it.
    """
    collection = "load-search"
    settings = _settings(tmp_path)
    _build_ready_corpus(settings, collection)

    app = create_app(settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        app.state.embedder = SparseOnlyFakeEmbedder()
        payload = {"collection": collection, "query": "widget settings"}

        # Warm up so first-call allocations (lazy imports, caches) do not count
        # against the leak bound.
        for _ in range(5):
            assert client.post("/search", json=payload).status_code == 200

        tracemalloc.start()
        baseline = tracemalloc.get_traced_memory()[0]
        start = time.perf_counter()
        for _ in range(_SEARCH_ITERATIONS):
            resp = client.post("/search", json=payload)
            assert resp.status_code == 200
        elapsed = time.perf_counter() - start
        growth = tracemalloc.get_traced_memory()[0] - baseline
        tracemalloc.stop()

    mean_latency = elapsed / _SEARCH_ITERATIONS
    assert mean_latency < _MAX_MEAN_LATENCY_S, (
        f"Mean /search latency {mean_latency:.3f}s exceeded the generous ceiling"
        f" {_MAX_MEAN_LATENCY_S}s over {_SEARCH_ITERATIONS} requests"
    )
    assert growth < _MAX_TRACEMALLOC_GROWTH_BYTES, (
        f"Heap grew {growth} bytes over {_SEARCH_ITERATIONS} searches, past the"
        f" {_MAX_TRACEMALLOC_GROWTH_BYTES}-byte leak margin"
    )


def test_answer_load_holds_one_call_contract(tmp_path: Any) -> None:
    """50 /answer requests each invoke the LLM exactly once (50 total).

    The counting fake proves the one-call-per-answer contract holds under
    repetition: no accumulating extra calls, no dropped calls.
    """
    collection = "load-answer"
    settings = _settings(tmp_path)
    _build_ready_corpus(settings, collection)

    app = create_app(settings)
    counting = _CountingLlmClient()
    with TestClient(app, raise_server_exceptions=False) as client:
        app.state.llm_client = counting
        app.state.embedder = SparseOnlyFakeEmbedder()
        payload = {"collection": collection, "query": "widget settings"}

        for i in range(_ANSWER_ITERATIONS):
            resp = client.post("/answer", json=payload)
            assert resp.status_code == 200
            assert counting.call_count == i + 1, (
                f"After {i + 1} answers expected {i + 1} LLM calls,"
                f" got {counting.call_count}"
            )

    assert counting.call_count == _ANSWER_ITERATIONS
