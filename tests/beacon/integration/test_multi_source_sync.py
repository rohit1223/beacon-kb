"""Multi-source collections via the composite connector (Task 06.3).

A collection with several connector definitions syncs every source into ONE
staged revision through ``CompositeConnector``.  These tests assert the union
enumeration, per-child fetch dispatch, the load-bearing per-child isolation of
transient-versus-deleted outcomes (a transient failure in one child never
retires another child's sources), and the typed ``IngestionError`` on duplicate
canonical URIs across definitions.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.beacon.fakes import FakeConnector, FakeEmbedder

from beacon.config import BeaconSettings, QdrantSettings, StateSettings
from beacon.errors import IngestionError
from beacon.ingest.chunking import ChunkerConfig
from beacon.ingest.connectors.composite import CompositeConnector
from beacon.ingest.sync import SyncEngine
from beacon.state.db import StateDB
from beacon.state.repo import CollectionRepo, SourceRepo, SyncJobRepo, SyncJobState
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


def _engine(
    store: QdrantStore, db: StateDB, settings: BeaconSettings
) -> SyncEngine:
    return SyncEngine(
        store=store,
        db=db,
        embedder=FakeEmbedder(dimension=8),
        chunker_config=ChunkerConfig(),
        settings=settings,
    )


def test_two_children_sync_into_one_revision(tmp_path: Path) -> None:
    """Two child connectors both index into a single staged revision."""
    store, db, settings = _make_everything(tmp_path)
    try:
        collection = "multi-col"
        CollectionRepo(db).create(name=collection)

        child_a = FakeConnector({"a://doc1": b"# A\n\nSource A content one."})
        child_b = FakeConnector({"b://doc1": b"# B\n\nSource B content one."})
        composite = CompositeConnector([child_a, child_b])

        job_id = "job-multi-1"
        SyncJobRepo(db).create(job_id=job_id, collection_name=collection)
        report = _engine(store, db, settings).run_sync(
            collection_name=collection, connector=composite, job_id=job_id
        )

        assert report.sources_added == 2
        # Both sources are active in one revision.
        for uri in ("a://doc1", "b://doc1"):
            row = SourceRepo(db).get(collection_name=collection, canonical_uri=uri)
            assert row is not None
            assert row["status"] == "active"

        job_row = SyncJobRepo(db).get(job_id)
        assert job_row is not None
        assert job_row["state"] == SyncJobState.SUCCEEDED
    finally:
        store.close()
        db.close()


def test_transient_in_one_child_never_retires_the_other(tmp_path: Path) -> None:
    """A transient failure in child A must not retire child B's source.

    This is the per-child isolation invariant: the composite routes each URI's
    fetch to its owning child, so a ``TransientFailure`` from A can never be
    read as evidence that B's source is gone.
    """
    store, db, settings = _make_everything(tmp_path)
    try:
        collection = "multi-isolation"
        CollectionRepo(db).create(name=collection)

        child_a = FakeConnector({"a://doc1": b"# A\n\nChild A source content."})
        child_b = FakeConnector({"b://doc1": b"# B\n\nChild B source content."})
        composite = CompositeConnector([child_a, child_b])

        # Initial sync indexes both.
        job0 = "job-iso-0"
        SyncJobRepo(db).create(job_id=job0, collection_name=collection)
        _engine(store, db, settings).run_sync(
            collection_name=collection, connector=composite, job_id=job0
        )

        # Child A's source becomes transiently unavailable; child B is unchanged.
        child_a.set_transient("a://doc1")

        job1 = "job-iso-1"
        SyncJobRepo(db).create(job_id=job1, collection_name=collection)
        report = _engine(store, db, settings).run_sync(
            collection_name=collection, connector=composite, job_id=job1
        )

        assert report.transient_failures == 1

        # A stays active (transient, not retired).
        row_a = SourceRepo(db).get(collection_name=collection, canonical_uri="a://doc1")
        assert row_a is not None
        assert row_a["status"] == "active", "transient source A must stay active"

        # B stays active and unaffected.
        row_b = SourceRepo(db).get(collection_name=collection, canonical_uri="b://doc1")
        assert row_b is not None
        assert row_b["status"] == "active", "B must never be retired by A's transient"

        # B's points still serve.
        live_physical = store.resolve_alias(collection)
        assert live_physical is not None
        assert store.scroll_by_source_uri(live_physical, "b://doc1")
    finally:
        store.close()
        db.close()


def test_deletion_in_one_child_retires_only_that_child(tmp_path: Path) -> None:
    """A confirmed deletion in child A retires A's source but not B's."""
    store, db, settings = _make_everything(tmp_path)
    try:
        collection = "multi-delete"
        CollectionRepo(db).create(name=collection)

        child_a = FakeConnector({"a://doc1": b"# A\n\nChild A content."})
        child_b = FakeConnector({"b://doc1": b"# B\n\nChild B content."})
        composite = CompositeConnector([child_a, child_b])

        job0 = "job-del-0"
        SyncJobRepo(db).create(job_id=job0, collection_name=collection)
        _engine(store, db, settings).run_sync(
            collection_name=collection, connector=composite, job_id=job0
        )

        # Remove A's source (confirmed deletion); B unchanged.
        child_a.remove_source("a://doc1")

        job1 = "job-del-1"
        SyncJobRepo(db).create(job_id=job1, collection_name=collection)
        report = _engine(store, db, settings).run_sync(
            collection_name=collection, connector=composite, job_id=job1
        )

        assert report.sources_deleted == 1
        row_a = SourceRepo(db).get(collection_name=collection, canonical_uri="a://doc1")
        assert row_a is not None
        assert row_a["status"] == "retired"

        row_b = SourceRepo(db).get(collection_name=collection, canonical_uri="b://doc1")
        assert row_b is not None
        assert row_b["status"] == "active"
    finally:
        store.close()
        db.close()


def test_duplicate_uri_across_definitions_raises_ingestion_error(
    tmp_path: Path,
) -> None:
    """Two definitions claiming the same canonical URI fail before staging."""
    child_a = FakeConnector({"shared://doc": b"# A\n\nA."})
    child_b = FakeConnector({"shared://doc": b"# B\n\nB."})
    composite = CompositeConnector([child_a, child_b])

    with pytest.raises(IngestionError, match=r"Duplicate canonical URI"):
        composite.enumerate()


def test_unrouted_fetch_transient_in_any_child_blocks_retirement(
    tmp_path: Path,
) -> None:
    """A transient outcome in any child blocks retirement of an unrouted URI.

    When a DB-active source vanishes from enumeration, the planner fetches it to
    confirm.  If any child reports the URI transiently unavailable, the composite
    must return ``TransientFailure`` (never ``ConfirmedDeletion``) so the source
    is not retired on a transient hiccup - the per-child isolation invariant.
    """
    from beacon.ingest.connectors.base import ConfirmedDeletion, TransientFailure

    # Child A would confirm deletion (URI absent); child B is transiently down.
    child_a = FakeConnector({"a://other": b"x"})
    child_b = FakeConnector({"b://other": b"y"})
    child_b.set_transient("vanished://doc")
    composite = CompositeConnector([child_a, child_b])
    composite.enumerate()

    # The URI is unrouted (not enumerated).  B's transient outcome wins.
    result = composite.fetch("vanished://doc")
    assert isinstance(result, TransientFailure)

    # When every child confirms the source gone, the composite confirms deletion.
    child_b.clear_transient("vanished://doc")
    deletion = composite.fetch("vanished://doc")
    assert isinstance(deletion, ConfirmedDeletion)
