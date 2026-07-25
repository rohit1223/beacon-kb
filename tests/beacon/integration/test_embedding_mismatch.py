"""Exact embedding-mode mismatch detection at query time (Task 06.3).

A revision now records the embedder's ``fingerprint_model_id`` (mode plus model
name) on its row.  ``HybridRetriever`` compares that stored id against the query
embedder's id exactly, so a same-dimension different-model swap - invisible to
the dense-dimension check - is rejected with a typed ``BackendError`` naming both
model ids.  A pre-0006 revision row (no stored id) degrades to the dimension-only
check with a logged warning instead of failing.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from tests.beacon.fakes import FakeConnector, FakeEmbedder

from beacon.config import BeaconSettings, QdrantSettings, StateSettings
from beacon.errors import BackendError
from beacon.ingest.chunking import ChunkerConfig
from beacon.ingest.sync import SyncEngine
from beacon.retrieval.filters import FilterSpec
from beacon.retrieval.hybrid import HybridRetriever
from beacon.state.db import StateDB
from beacon.state.repo import CollectionRepo, RevisionRepo, SyncJobRepo
from beacon.storage.qdrant import QdrantStore


def _make_everything(tmp_path: Path) -> tuple[QdrantStore, StateDB, BeaconSettings]:
    qdrant_path = tmp_path / "qdrant"
    qdrant_path.mkdir()
    settings = BeaconSettings(
        qdrant=QdrantSettings(path=str(qdrant_path)),
        state=StateSettings(db_path=str(tmp_path / "state.db")),
    )
    store = QdrantStore(settings)
    db = StateDB(db_path=str(tmp_path / "state.db"))
    return store, db, settings


def _sync_with(
    store: QdrantStore,
    db: StateDB,
    settings: BeaconSettings,
    collection: str,
    embedder: FakeEmbedder,
) -> None:
    CollectionRepo(db).create(name=collection)
    connector = FakeConnector(
        {"fake://doc1": b"# Widget\n\nConfigure the widget in the settings panel."}
    )
    job_id = f"job-{collection}"
    SyncJobRepo(db).create(job_id=job_id, collection_name=collection)
    engine = SyncEngine(
        store=store,
        db=db,
        embedder=embedder,
        chunker_config=ChunkerConfig(),
        settings=settings,
    )
    engine.run_sync(collection_name=collection, connector=connector, job_id=job_id)


def test_same_dimension_different_model_is_rejected(tmp_path: Path) -> None:
    """A same-dimension different-model query embedder raises a typed error.

    Both embedders share dimension 8, so the dense-dimension check passes; only
    the exact model-id comparison catches the mismatch.  The error names both
    model ids.
    """
    store, db, settings = _make_everything(tmp_path)
    try:
        collection = "mismatch-col"
        synced = FakeEmbedder(dimension=8, model_name="model-A")
        _sync_with(store, db, settings, collection, synced)

        # Query with a different model of the SAME dimension.
        query_embedder = FakeEmbedder(dimension=8, model_name="model-B")
        retriever = HybridRetriever(store=store, db=db, embedder=query_embedder)

        with pytest.raises(BackendError) as excinfo:
            retriever.search("widget", FilterSpec(collection=collection))

        message = str(excinfo.value)
        assert synced.fingerprint_model_id in message
        assert query_embedder.fingerprint_model_id in message
    finally:
        store.close()
        db.close()


def test_matching_model_query_succeeds(tmp_path: Path) -> None:
    """A query embedder with the same identity searches normally."""
    store, db, settings = _make_everything(tmp_path)
    try:
        collection = "match-col"
        _sync_with(store, db, settings, collection, FakeEmbedder(dimension=8, model_name="model-A"))

        query_embedder = FakeEmbedder(dimension=8, model_name="model-A")
        retriever = HybridRetriever(store=store, db=db, embedder=query_embedder)

        # Must not raise; returns a (possibly empty) hit list.
        hits = retriever.search("widget", FilterSpec(collection=collection))
        assert isinstance(hits, list)
    finally:
        store.close()
        db.close()


def test_legacy_revision_without_model_id_degrades_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A pre-0006 revision (NULL model id) falls back to the dimension check.

    The stored ``fingerprint_model_id`` is cleared to simulate a revision
    synced before migration 0006.  A same-dimension query then succeeds (the
    exact check is skipped) and a single warning is logged.
    """
    store, db, settings = _make_everything(tmp_path)
    try:
        collection = "legacy-col"
        _sync_with(store, db, settings, collection, FakeEmbedder(dimension=8, model_name="model-A"))

        # Simulate a pre-0006 revision: NULL out the stored model id.
        live_rev = RevisionRepo(db).get_live(collection_name=collection)
        assert live_rev is not None
        db.connection().execute(
            "UPDATE revisions SET fingerprint_model_id = NULL WHERE revision_id = ?",
            (live_rev["revision_id"],),
        )

        # Query with a different-model, same-dimension embedder: because the
        # stored id is NULL the exact check is skipped and the dimension-only
        # check governs (dimension matches), so the search does not raise.
        query_embedder = FakeEmbedder(dimension=8, model_name="model-B")
        retriever = HybridRetriever(store=store, db=db, embedder=query_embedder)

        with caplog.at_level(logging.WARNING, logger="beacon.retrieval.hybrid"):
            hits = retriever.search("widget", FilterSpec(collection=collection))

        assert isinstance(hits, list)
        assert any(
            "without a stored fingerprint_model_id" in rec.message
            for rec in caplog.records
        ), "expected a legacy-fallback warning"
    finally:
        store.close()
        db.close()
