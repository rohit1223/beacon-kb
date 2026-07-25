"""Exactly-once fetch per changed source (Task 06.3).

The planner retains each source's ``FetchSuccess`` bytes on the change plan;
``SyncEngine._process_source`` reuses them after a content-hash recheck instead
of issuing a second fetch.  The web connector's mock transport request log is
the assertion instrument: a changed source's content URL is requested exactly
once per sync, and an unchanged source is not refetched at process time.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import httpx
from tests.beacon.fakes import FakeEmbedder

from beacon.config import BeaconSettings, QdrantSettings, StateSettings
from beacon.ingest.chunking import ChunkerConfig
from beacon.ingest.connectors.web import WebConnector
from beacon.ingest.sync import SyncEngine
from beacon.state.db import StateDB
from beacon.state.repo import CollectionRepo, SyncJobRepo, SyncJobState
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


class _LoggingTransport(httpx.BaseTransport):
    """Mock transport that logs every requested path and serves fixed pages.

    ``page_body`` is mutable so a test can change a page's content between
    syncs to drive the changed-source path.
    """

    def __init__(self) -> None:
        self.request_paths: Counter[str] = Counter()
        self.page_body = b"<html><body><h1>Doc</h1><p>Original page body text.</p></body></html>"

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.request_paths[path] += 1
        if path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        if path in ("/", ""):
            return httpx.Response(
                200, content=self.page_body, headers={"content-type": "text/html"}
            )
        return httpx.Response(404, text="Not found")


def _connector(transport: httpx.BaseTransport) -> WebConnector:
    return WebConnector(
        start_urls=["http://cache.test/"],
        max_depth=0,
        max_pages=5,
        transport=transport,
    )


def _run(
    store: QdrantStore,
    db: StateDB,
    settings: BeaconSettings,
    connector: WebConnector,
    collection: str,
    job_id: str,
) -> object:
    SyncJobRepo(db).create(job_id=job_id, collection_name=collection)
    engine = SyncEngine(
        store=store,
        db=db,
        embedder=FakeEmbedder(dimension=8),
        chunker_config=ChunkerConfig(),
        settings=settings,
    )
    return engine.run_sync(collection_name=collection, connector=connector, job_id=job_id)


#: The page path is requested twice per sync by design: once by ``enumerate``
#: (BFS emits the SourceEntry) and once by ``plan_sync`` (to compute the content
#: hash).  Before the fetch cache, ``_process_source`` issued a THIRD request for
#: the bytes; the cache eliminates it, so an exactly-once-at-process sync leaves
#: the page-path count at 2.  A count of 3 would mean the process refetch
#: regressed.
_EXPECTED_PAGE_FETCHES_PER_SYNC = 2


def test_changed_source_fetched_once_at_process_time(tmp_path: Path) -> None:
    """Processing a new source issues no extra fetch beyond planning.

    Enumeration and planning each fetch the page once; processing must reuse the
    planner-retained bytes rather than issuing a third content fetch.  The
    request log for the page path ("/") therefore stays at
    ``_EXPECTED_PAGE_FETCHES_PER_SYNC`` (2), not 3.
    """
    store, db, settings = _make_everything(tmp_path)
    try:
        collection = "web-cache"
        CollectionRepo(db).create(name=collection)

        transport = _LoggingTransport()

        # Cold sync: the page is new -> sources_to_process.
        with _connector(transport) as conn:
            report = _run(store, db, settings, conn, collection, "job-cache-1")
        assert report.sources_added == 1  # type: ignore[attr-defined]

        assert transport.request_paths["/"] == _EXPECTED_PAGE_FETCHES_PER_SYNC, (
            f"Expected {_EXPECTED_PAGE_FETCHES_PER_SYNC} page fetches (enumerate +"
            f" plan) with zero process refetch, got {transport.request_paths['/']};"
            f" processing must reuse the planner's retained bytes"
        )

        job = SyncJobRepo(db).get("job-cache-1")
        assert job is not None
        assert job["state"] == SyncJobState.SUCCEEDED
    finally:
        store.close()
        db.close()


def test_unchanged_source_not_refetched_at_process_time(tmp_path: Path) -> None:
    """An unchanged source on a second sync is carried over, not re-processed.

    The second sync still enumerates (one page fetch to compute the hash), but
    the source classifies UNCHANGED so no process-time fetch happens.  The page
    path is requested exactly once for the second sync.
    """
    store, db, settings = _make_everything(tmp_path)
    try:
        collection = "web-cache-unchanged"
        CollectionRepo(db).create(name=collection)

        transport = _LoggingTransport()

        with _connector(transport) as conn:
            _run(store, db, settings, conn, collection, "job-uc-1")

        # Reset the log; the second sync must fetch the page at most once.
        transport.request_paths.clear()

        with _connector(transport) as conn2:
            report2 = _run(store, db, settings, conn2, collection, "job-uc-2")

        assert report2.sources_unchanged == 1  # type: ignore[attr-defined]
        assert report2.sources_added == 0  # type: ignore[attr-defined]
        # Enumerate + plan fetch the page; an UNCHANGED source is carried over
        # verbatim, so there is no process-time fetch at all.
        assert transport.request_paths["/"] == _EXPECTED_PAGE_FETCHES_PER_SYNC, (
            f"Unchanged source must not be refetched at process time; expected"
            f" {_EXPECTED_PAGE_FETCHES_PER_SYNC}, got {transport.request_paths['/']}"
        )
    finally:
        store.close()
        db.close()


def test_changed_content_refetched_after_hash_change(tmp_path: Path) -> None:
    """Genuinely changed content re-indexes; still exactly-once per sync.

    The page body changes between syncs.  The second sync sees a changed hash,
    re-indexes the source, and still fetches the page exactly once (enumeration
    fetch reused at process time).
    """
    store, db, settings = _make_everything(tmp_path)
    try:
        collection = "web-cache-changed"
        CollectionRepo(db).create(name=collection)

        transport = _LoggingTransport()

        with _connector(transport) as conn:
            _run(store, db, settings, conn, collection, "job-ch-1")

        # Change the page content, then sync again.
        transport.page_body = (
            b"<html><body><h1>Doc</h1><p>Completely new body text now.</p></body></html>"
        )
        transport.request_paths.clear()

        with _connector(transport) as conn2:
            report2 = _run(store, db, settings, conn2, collection, "job-ch-2")

        assert report2.sources_changed == 1  # type: ignore[attr-defined]
        assert transport.request_paths["/"] == _EXPECTED_PAGE_FETCHES_PER_SYNC, (
            f"Changed source must issue no process refetch beyond planning;"
            f" expected {_EXPECTED_PAGE_FETCHES_PER_SYNC},"
            f" got {transport.request_paths['/']}"
        )
    finally:
        store.close()
        db.close()
