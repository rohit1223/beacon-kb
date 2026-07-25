"""Integration tests for the FastMCP tool surface (Task 04.1).

Tests verify:
- Tool listing: exactly four tools are exposed (kb_search, kb_answer,
  kb_sync_status, kb_list_collections).
- Search/answer parity: kb_search returns the same evidence as POST /search for
  the same query and collection.
- Cost contracts: kb_search makes ZERO LLM calls; kb_answer makes exactly ONE
  (zero on pre-abstention), verified via the counting fake injected on
  app.state.llm_client - both directly against the MCP server and through the
  full create_app -> app.state injection -> MCP tool call chain.
- Abstention as data: kb_answer abstention returns abstained=True with a reason
  in the result dict, never as a tool error.
- Error typing: a not-ready collection surfaces as a ToolError carrying
  kind=readiness; unexpected exceptions surface as a generic ToolError with no
  stack trace.
- HTTP mounting: /mcp responds over streamable HTTP in the same process.

All tests use the in-process fastmcp Client with FastMCPTransport (no sockets
or subprocesses) for the tool-level assertions, and the FastAPI TestClient for
the HTTP-mount assertion.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from fastapi.testclient import TestClient
from fastmcp.client import Client
from fastmcp.exceptions import ToolError
from tests.beacon.fakes import FakeConnector, FakeEmbedder, SparseOnlyFakeEmbedder

from beacon.answer.generate import LlmResponse
from beacon.config import BeaconSettings, QdrantSettings, ServerSettings, StateSettings
from beacon.ingest.chunking import ChunkerConfig
from beacon.ingest.sync import SyncEngine
from beacon.server.app import create_app
from beacon.server.mcp import McpContext, create_mcp_server
from beacon.state.db import StateDB
from beacon.state.repo import CollectionRepo, SyncJobRepo
from beacon.storage.qdrant import QdrantStore

# ---------------------------------------------------------------------------
# Counting LLM fake
# ---------------------------------------------------------------------------


@dataclass
class CountingLlmClient:
    """Deterministic LLM client that counts calls and returns a canned response."""

    call_count: int = field(default=0, init=False)
    canned_text: str = field(default="Based on the evidence [S1].")

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LlmResponse:
        """Record one call and return the canned text."""
        self.call_count += 1
        return LlmResponse(text=self.canned_text, input_tokens=10, output_tokens=20)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_COLLECTION = "test-mcp-col"
_DOCS: dict[str, bytes] = {
    "fake://widgets.md": (
        b"# Widget configuration\n\n"
        b"To configure the widget, open the settings panel."
    ),
}


def _settings(tmp_path: Any) -> BeaconSettings:
    return BeaconSettings(
        server=ServerSettings(),
        state=StateSettings(db_path=str(tmp_path / "beacon.db")),
        qdrant=QdrantSettings(path=str(tmp_path / "qdrant")),
    )


def _build_ready_corpus(
    settings: BeaconSettings,
    collection: str = _COLLECTION,
    docs: dict[str, bytes] | None = None,
    embedder: Any = None,
) -> None:
    """Sync docs into a collection and reach READY state."""
    if docs is None:
        docs = _DOCS
    if embedder is None:
        embedder = FakeEmbedder(dimension=8)

    db = StateDB(db_path=settings.state.db_path)
    store = QdrantStore(settings)
    try:
        CollectionRepo(db).create(name=collection)
        connector = FakeConnector(docs)
        job_id = f"job-{collection}-1"
        SyncJobRepo(db).create(job_id=job_id, collection_name=collection)
        engine = SyncEngine(
            store=store,
            db=db,
            embedder=embedder,
            chunker_config=ChunkerConfig(),
            settings=settings,
        )
        engine.run_sync(collection_name=collection, connector=connector, job_id=job_id)
    finally:
        db.close()
        store.close()


def _make_mcp_context(
    settings: BeaconSettings,
    *,
    embedder: Any = None,
    llm_client: Any = None,
) -> tuple[McpContext, StateDB, QdrantStore]:
    """Build a live McpContext pointing at a ready corpus.

    Returns the context and the open DB/store so the caller can close them.
    """
    db = StateDB(db_path=settings.state.db_path)
    store = QdrantStore(settings)

    _embedder: Any = embedder if embedder is not None else SparseOnlyFakeEmbedder()
    _llm_client: Any = llm_client

    ctx = McpContext(
        get_settings=lambda: settings,
        get_state_db=lambda: db,
        get_store=lambda: store,
        get_embedder=lambda: _embedder,
        get_llm_client=lambda: _llm_client,
    )
    return ctx, db, store


# ---------------------------------------------------------------------------
# Tool listing
# ---------------------------------------------------------------------------


class TestToolListing:
    """The server must expose exactly the four kb_ tools."""

    def test_lists_exactly_four_kb_tools(self, tmp_path: Any) -> None:
        settings = _settings(tmp_path)
        _build_ready_corpus(settings)

        ctx, db, store = _make_mcp_context(settings)
        try:
            mcp = create_mcp_server(ctx)

            async def _run() -> list[str]:
                async with Client(mcp) as client:
                    tools = await client.list_tools()
                    return [t.name for t in tools]

            names = asyncio.run(_run())
        finally:
            db.close()
            store.close()

        assert sorted(names) == sorted([
            "kb_search",
            "kb_answer",
            "kb_sync_status",
            "kb_list_collections",
        ]), f"Unexpected tool list: {names}"


# ---------------------------------------------------------------------------
# kb_search: zero LLM calls and evidence parity
# ---------------------------------------------------------------------------


class TestKbSearch:
    """kb_search must return evidence and make zero LLM calls."""

    def test_search_returns_evidence(self, tmp_path: Any) -> None:
        settings = _settings(tmp_path)
        _build_ready_corpus(settings)

        counting = CountingLlmClient()
        ctx, db, store = _make_mcp_context(settings, llm_client=counting)
        try:
            mcp = create_mcp_server(ctx)

            async def _run() -> dict[str, Any]:
                async with Client(mcp) as client:
                    result = await client.call_tool(
                        "kb_search",
                        {"collection": _COLLECTION, "query": "widget configuration"},
                    )
                    return result.data  # type: ignore[no-any-return]

            data = asyncio.run(_run())
        finally:
            db.close()
            store.close()

        assert isinstance(data, dict), f"Expected dict, got {type(data)}"
        assert "evidence" in data, "EvidenceBundle missing 'evidence' key"
        assert counting.call_count == 0, (
            f"kb_search made {counting.call_count} LLM calls (expected 0)"
        )

    def test_search_zero_llm_calls(self, tmp_path: Any) -> None:
        """kb_search must never call the LLM even when evidence is present."""
        settings = _settings(tmp_path)
        _build_ready_corpus(settings)

        counting = CountingLlmClient()
        ctx, db, store = _make_mcp_context(settings, llm_client=counting)
        try:
            mcp = create_mcp_server(ctx)

            async def _run() -> None:
                async with Client(mcp) as client:
                    await client.call_tool(
                        "kb_search",
                        {"collection": _COLLECTION, "query": "settings panel"},
                    )

            asyncio.run(_run())
        finally:
            db.close()
            store.close()

        assert counting.call_count == 0, (
            f"kb_search made {counting.call_count} LLM calls (expected 0)"
        )

    def test_search_parity_with_rest_route(self, tmp_path: Any) -> None:
        """kb_search returns the same evidence as POST /search for the same query."""
        settings = _settings(tmp_path)
        _build_ready_corpus(settings)

        # MCP path
        ctx, db, store = _make_mcp_context(settings)
        try:
            mcp = create_mcp_server(ctx)

            async def _run() -> dict[str, Any]:
                async with Client(mcp) as client:
                    result = await client.call_tool(
                        "kb_search",
                        {"collection": _COLLECTION, "query": "widget configuration"},
                    )
                    return result.data  # type: ignore[no-any-return]

            mcp_data = asyncio.run(_run())
        finally:
            db.close()
            store.close()

        # REST path
        app = create_app(settings)
        with TestClient(app) as c:
            app.state.embedder = SparseOnlyFakeEmbedder()
            rest_r = c.post(
                "/search",
                json={"collection": _COLLECTION, "query": "widget configuration"},
            )
        assert rest_r.status_code == 200
        rest_data = rest_r.json()

        # Both should return non-empty evidence with the same structure.
        assert len(mcp_data["evidence"]) > 0
        assert len(rest_data["evidence"]) > 0
        # Labels must match as ordered lists: same labels, same ranking order.
        mcp_labels = [ev["label"] for ev in mcp_data["evidence"]]
        rest_labels = [ev["label"] for ev in rest_data["evidence"]]
        assert mcp_labels == rest_labels, (
            f"Ordered label mismatch: MCP={mcp_labels} REST={rest_labels}"
        )


# ---------------------------------------------------------------------------
# kb_answer: exactly one LLM call, zero on pre-abstention
# ---------------------------------------------------------------------------


class TestKbAnswer:
    """kb_answer must make exactly one LLM call (zero on pre-abstention)."""

    def test_answer_exactly_one_llm_call(self, tmp_path: Any) -> None:
        settings = _settings(tmp_path)
        _build_ready_corpus(settings)

        counting = CountingLlmClient()
        ctx, db, store = _make_mcp_context(settings, llm_client=counting)
        try:
            mcp = create_mcp_server(ctx)

            async def _run() -> dict[str, Any]:
                async with Client(mcp) as client:
                    result = await client.call_tool(
                        "kb_answer",
                        {"collection": _COLLECTION, "query": "widget configuration"},
                    )
                    return result.data  # type: ignore[no-any-return]

            data = asyncio.run(_run())
        finally:
            db.close()
            store.close()

        assert counting.call_count == 1, (
            f"kb_answer made {counting.call_count} LLM calls (expected exactly 1)"
        )
        assert isinstance(data, dict), f"Expected dict, got {type(data)}"
        assert "abstained" in data

    def test_answer_abstention_is_data_not_error(self, tmp_path: Any) -> None:
        """Abstention must surface as data (abstained=True) not as a ToolError.

        Uses settings with a very high score_threshold so all retrieved hits fall
        below it and the pre-abstention gate fires with zero LLM calls.
        """
        from beacon.config import AnswerSettings, RetrievalSettings

        # Build corpus in a dedicated subdirectory.
        sub = tmp_path / "abstain"
        sub.mkdir()
        abstaining_settings = BeaconSettings(
            server=ServerSettings(),
            state=StateSettings(db_path=str(sub / "beacon.db")),
            qdrant=QdrantSettings(path=str(sub / "qdrant")),
            retrieval=RetrievalSettings(score_threshold=9999.0),
            answer=AnswerSettings(abstain_when_uncertain=True),
        )
        _build_ready_corpus(abstaining_settings)

        counting = CountingLlmClient()
        ctx, db, store = _make_mcp_context(abstaining_settings, llm_client=counting)
        try:
            mcp = create_mcp_server(ctx)

            async def _run() -> dict[str, Any]:
                async with Client(mcp) as client:
                    result = await client.call_tool(
                        "kb_answer",
                        {"collection": _COLLECTION, "query": "widget configuration"},
                    )
                    return result.data  # type: ignore[no-any-return]

            data = asyncio.run(_run())
        finally:
            db.close()
            store.close()

        assert data["abstained"] is True, f"Expected abstained=True, got: {data}"
        assert data["reason"] is not None, "Abstained result must carry a reason"
        assert counting.call_count == 0, (
            f"kb_answer made {counting.call_count} LLM calls on pre-abstention (expected 0)"
        )

    def test_answer_abstention_zero_llm_calls_empty_bundle(self, tmp_path: Any) -> None:
        """Zero LLM calls when all scores are below the abstain threshold."""
        from beacon.config import AnswerSettings, RetrievalSettings

        sub = tmp_path / "empty"
        sub.mkdir()
        abstaining_settings = BeaconSettings(
            server=ServerSettings(),
            state=StateSettings(db_path=str(sub / "beacon.db")),
            qdrant=QdrantSettings(path=str(sub / "qdrant")),
            retrieval=RetrievalSettings(score_threshold=9999.0),
            answer=AnswerSettings(abstain_when_uncertain=True),
        )
        _build_ready_corpus(abstaining_settings)

        counting = CountingLlmClient()
        ctx, db, store = _make_mcp_context(abstaining_settings, llm_client=counting)
        try:
            mcp = create_mcp_server(ctx)

            async def _run() -> dict[str, Any]:
                async with Client(mcp) as client:
                    result = await client.call_tool(
                        "kb_answer",
                        {"collection": _COLLECTION, "query": "widget configuration"},
                    )
                    return result.data  # type: ignore[no-any-return]

            data = asyncio.run(_run())
        finally:
            db.close()
            store.close()

        assert data["abstained"] is True
        assert counting.call_count == 0, (
            f"Expected 0 LLM calls on pre-abstention, got {counting.call_count}"
        )


# ---------------------------------------------------------------------------
# Error typing: readiness and unexpected errors
# ---------------------------------------------------------------------------


class TestErrorTyping:
    """BeaconErrors must surface as typed ToolErrors; unexpected errors as generic."""

    def test_not_ready_collection_raises_readiness_tool_error(
        self, tmp_path: Any
    ) -> None:
        """Searching an unsynced collection raises ToolError with kind=readiness."""
        settings = _settings(tmp_path)

        # Register but do NOT sync the collection (stays EMPTY/not ready).
        db = StateDB(db_path=settings.state.db_path)
        try:
            CollectionRepo(db).create(name=_COLLECTION)
        finally:
            db.close()

        counting = CountingLlmClient()
        ctx, db2, store = _make_mcp_context(settings, llm_client=counting)
        try:
            mcp = create_mcp_server(ctx)

            async def _run() -> str:
                async with Client(mcp) as client:
                    try:
                        await client.call_tool(
                            "kb_search",
                            {"collection": _COLLECTION, "query": "widget"},
                        )
                    except ToolError as exc:
                        return str(exc)
                    return ""

            error_msg = asyncio.run(_run())
        finally:
            db2.close()
            store.close()

        assert "readiness" in error_msg, (
            f"Expected 'readiness' in ToolError message, got: {error_msg!r}"
        )

    def test_unexpected_exception_surfaces_as_generic_tool_error(
        self, tmp_path: Any
    ) -> None:
        """Unexpected exceptions must become generic ToolErrors with no internals."""
        settings = _settings(tmp_path)

        # Build a real context but inject a broken embedder to force an error.
        class BrokenEmbedder:
            dimension = 8
            model_name = "broken"
            mode: Any = None
            fingerprint_model_id = "broken:model"

            def embed(self, texts: list[str]) -> list[Any]:
                raise RuntimeError("Simulated internal crash with secret=abc123")

        _build_ready_corpus(settings)

        db = StateDB(db_path=settings.state.db_path)
        store = QdrantStore(settings)
        ctx = McpContext(
            get_settings=lambda: settings,
            get_state_db=lambda: db,
            get_store=lambda: store,
            get_embedder=BrokenEmbedder,
            get_llm_client=lambda: CountingLlmClient(),
        )
        try:
            mcp = create_mcp_server(ctx)

            async def _run() -> tuple[str, bool]:
                async with Client(mcp) as client:
                    try:
                        await client.call_tool(
                            "kb_search",
                            {"collection": _COLLECTION, "query": "widget"},
                        )
                    except ToolError as exc:
                        msg = str(exc)
                        return msg, "secret" not in msg
                    return "", False

            error_msg, no_secret = asyncio.run(_run())
        finally:
            db.close()
            store.close()

        assert error_msg, "Expected a ToolError to be raised"
        assert no_secret, (
            f"Generic tool error must not contain internal details; got: {error_msg!r}"
        )


# ---------------------------------------------------------------------------
# kb_sync_status and kb_list_collections
# ---------------------------------------------------------------------------


class TestSyncStatusAndListCollections:
    """kb_sync_status and kb_list_collections must report corpus state correctly."""

    def test_sync_status_returns_ready_after_sync(self, tmp_path: Any) -> None:
        settings = _settings(tmp_path)
        _build_ready_corpus(settings)

        ctx, db, store = _make_mcp_context(settings)
        try:
            mcp = create_mcp_server(ctx)

            # Read the canonical created_at straight from the collection row so
            # the tool response can be checked against the real DB value.
            row = CollectionRepo(db).get(_COLLECTION)
            assert row is not None
            expected_created_at = str(row["created_at"])

            async def _run() -> list[dict[str, Any]]:
                async with Client(mcp) as client:
                    result = await client.call_tool(
                        "kb_sync_status",
                        {"collection": _COLLECTION},
                    )
                    return result.data  # type: ignore[no-any-return]

            data = asyncio.run(_run())
        finally:
            db.close()
            store.close()

        assert isinstance(data, list) and len(data) == 1
        assert data[0]["corpus_state"] == "ready", f"Expected 'ready', got: {data[0]}"
        assert data[0]["name"] == _COLLECTION
        assert data[0]["created_at"] == expected_created_at, (
            f"Expected created_at={expected_created_at!r}, got: {data[0]['created_at']!r}"
        )
        assert data[0]["created_at"] != "", "created_at must not be empty"

    def test_list_collections_returns_all(self, tmp_path: Any) -> None:
        settings = _settings(tmp_path)
        _build_ready_corpus(settings, collection="col-a")
        _build_ready_corpus(settings, collection="col-b")

        ctx, db, store = _make_mcp_context(settings)
        try:
            mcp = create_mcp_server(ctx)

            async def _run() -> list[dict[str, Any]]:
                async with Client(mcp) as client:
                    result = await client.call_tool("kb_list_collections", {})
                    return result.data  # type: ignore[no-any-return]

            data = asyncio.run(_run())
        finally:
            db.close()
            store.close()

        assert isinstance(data, list)
        names = {d["name"] for d in data}
        assert "col-a" in names and "col-b" in names, (
            f"Expected both collections, got: {names}"
        )


# ---------------------------------------------------------------------------
# HTTP mount: /mcp responds over streamable HTTP
# ---------------------------------------------------------------------------


class TestHttpMount:
    """/mcp must be reachable via ASGI TestClient in the same process."""

    def test_mcp_endpoint_reachable_via_testclient(self, tmp_path: Any) -> None:
        """GET /mcp returns a non-404 status (MCP protocol rejection is expected)."""
        settings = _settings(tmp_path)
        _build_ready_corpus(settings)

        app = create_app(settings)
        with TestClient(app, raise_server_exceptions=False) as c:
            # Streamable HTTP endpoint at /mcp accepts GET (SSE stream) and POST.
            # A bare GET without MCP headers will get a 406 (Not Acceptable) from
            # the streamable-HTTP session manager, which is correct behavior and
            # proves the endpoint is live.
            r = c.get("/mcp")
            assert r.status_code != 404, (
                f"Expected /mcp to be mounted (got {r.status_code})"
            )

    def test_rest_routes_still_work_after_mcp_mount(self, tmp_path: Any) -> None:
        """REST routes must be unaffected by the MCP mount."""
        settings = _settings(tmp_path)
        _build_ready_corpus(settings)

        app = create_app(settings)
        with TestClient(app, raise_server_exceptions=False) as c:
            app.state.embedder = SparseOnlyFakeEmbedder()
            r = c.post(
                "/search",
                json={"collection": _COLLECTION, "query": "widget"},
            )
            assert r.status_code == 200, f"/search failed after MCP mount: {r.status_code}"


# ---------------------------------------------------------------------------
# Cost contract with app.state injection
# ---------------------------------------------------------------------------


class TestRestCostContractViaAppState:
    """REST /search and /answer must honour app.state fake injection (parity baseline)."""

    def test_rest_search_zero_calls_via_app_state_seam(self, tmp_path: Any) -> None:
        """POST /search via create_app makes zero LLM calls."""
        settings = _settings(tmp_path)
        _build_ready_corpus(settings)

        app = create_app(settings)
        counting = CountingLlmClient()

        with TestClient(app, raise_server_exceptions=False) as c:
            # Inject fakes after startup - the routes resolve llm_client at call time.
            app.state.llm_client = counting
            app.state.embedder = SparseOnlyFakeEmbedder()

            r = c.post(
                "/search",
                json={"collection": _COLLECTION, "query": "widget configuration"},
            )
            assert r.status_code == 200

        # LLM was not called by search.
        assert counting.call_count == 0, (
            f"Expected 0 LLM calls from REST search, got {counting.call_count}"
        )

    def test_rest_answer_one_call_via_app_state_seam(self, tmp_path: Any) -> None:
        """POST /answer via create_app makes exactly one LLM call."""
        settings = _settings(tmp_path)
        _build_ready_corpus(settings)

        app = create_app(settings)
        counting = CountingLlmClient()

        with TestClient(app, raise_server_exceptions=False) as c:
            app.state.llm_client = counting
            app.state.embedder = SparseOnlyFakeEmbedder()

            r = c.post(
                "/answer",
                json={"collection": _COLLECTION, "query": "widget configuration"},
            )
            assert r.status_code == 200

        assert counting.call_count == 1, (
            f"Expected 1 LLM call from REST answer, got {counting.call_count}"
        )


class TestMcpCostContractViaAppState:
    """MCP tool calls through create_app must honour app.state fake injection.

    These tests drive the full chain the review asked for: an app built by
    ``create_app``, its real lifespan started, counting fakes injected via
    ``app.state`` AFTER startup, and then genuine MCP tool calls issued against
    ``app.state.mcp_server`` (the same FastMCP instance mounted at /mcp).  The
    lifespan and the tool calls run inside one ``asyncio.run`` so the SQLite
    connection stays on its creating thread.
    """

    def test_kb_search_zero_calls_through_app_state_seam(self, tmp_path: Any) -> None:
        """kb_search via create_app + app.state injection makes zero LLM calls."""
        settings = _settings(tmp_path)
        _build_ready_corpus(settings)

        app = create_app(settings)
        counting = CountingLlmClient()

        async def _run() -> dict[str, Any]:
            async with app.router.lifespan_context(app):
                # Inject fakes after startup - the MCP context closures resolve
                # app.state seams at call time, so this must be honoured.
                app.state.llm_client = counting
                app.state.embedder = SparseOnlyFakeEmbedder()
                async with Client(app.state.mcp_server) as client:
                    result = await client.call_tool(
                        "kb_search",
                        {"collection": _COLLECTION, "query": "widget configuration"},
                    )
                    return result.data  # type: ignore[no-any-return]

        data = asyncio.run(_run())

        assert len(data["evidence"]) > 0, "kb_search must return evidence"
        assert counting.call_count == 0, (
            f"kb_search via app.state seam made {counting.call_count} LLM calls "
            f"(expected 0)"
        )

    def test_kb_answer_one_call_through_app_state_seam(self, tmp_path: Any) -> None:
        """kb_answer via create_app + app.state injection makes exactly one LLM call."""
        settings = _settings(tmp_path)
        _build_ready_corpus(settings)

        app = create_app(settings)
        counting = CountingLlmClient()

        async def _run() -> dict[str, Any]:
            async with app.router.lifespan_context(app):
                app.state.llm_client = counting
                app.state.embedder = SparseOnlyFakeEmbedder()
                async with Client(app.state.mcp_server) as client:
                    result = await client.call_tool(
                        "kb_answer",
                        {"collection": _COLLECTION, "query": "widget configuration"},
                    )
                    return result.data  # type: ignore[no-any-return]

        data = asyncio.run(_run())

        assert data["abstained"] is False, f"Expected a grounded answer, got: {data}"
        assert counting.call_count == 1, (
            f"kb_answer via app.state seam made {counting.call_count} LLM calls "
            f"(expected exactly 1)"
        )


# ---------------------------------------------------------------------------
# Module-level import guard
# ---------------------------------------------------------------------------


class TestNoHttpImports:
    """Verify src/beacon/server/mcp.py does not import httpx or REST route modules."""

    def test_mcp_module_imports_no_httpx(self) -> None:
        """beacon.server.mcp must not import httpx (no HTTP round-trips to REST)."""
        import importlib

        # Re-import with a clean module state to verify top-level imports.
        # The module is already loaded; check its source does not reference httpx.
        spec = importlib.util.find_spec("beacon.server.mcp")
        assert spec is not None
        assert spec.origin is not None
        with open(spec.origin) as f:
            source = f.read()
        # httpx would indicate HTTP round-trips to REST routes.
        assert "import httpx" not in source, "beacon.server.mcp must not import httpx"
        assert "from httpx" not in source, "beacon.server.mcp must not import from httpx"

    def test_mcp_module_imports_no_rest_route_modules(self) -> None:
        """beacon.server.mcp must not import the REST route modules."""
        import importlib

        spec = importlib.util.find_spec("beacon.server.mcp")
        assert spec is not None
        assert spec.origin is not None
        with open(spec.origin) as f:
            source = f.read()
        forbidden = [
            "beacon.server.routes",
            "from beacon.server.routes",
        ]
        for pattern in forbidden:
            assert pattern not in source, (
                f"beacon.server.mcp must not import {pattern!r}"
            )
