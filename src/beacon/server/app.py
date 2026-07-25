"""App factory for the Beacon FastAPI server (Task 01.4).

``create_app(settings)`` is the single entry point for creating an isolated
FastAPI application instance.  Nothing is created at module import time: all
per-instance state (StateDB, settings) is constructed inside the factory and
stored on ``app.state`` via the lifespan context.

Isolation guarantee: two calls to ``create_app`` with different settings
produce two independent applications that share no store or DB state.

MCP surface (Task 04.1)
-----------------------
``create_mcp_server`` is called inside ``create_app`` to build the FastMCP
server and mount it at ``/mcp`` (streamable HTTP transport).  The MCP server's
lifespan is composed inside ``_lifespan`` so both surfaces start and stop
together in the same process and event loop.

Usage::

    from beacon.config import BeaconSettings
    from beacon.server.app import create_app

    settings = BeaconSettings()
    app = create_app(settings)
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from beacon.config import BeaconSettings
from beacon.server.error_handlers import register_error_handlers
from beacon.server.routes.answer import router as answer_router
from beacon.server.routes.collections import router as collections_router
from beacon.server.routes.documents import router as documents_router
from beacon.server.routes.health import router as health_router
from beacon.server.routes.search import router as search_router
from beacon.server.routes.sync import router as sync_router
from beacon.server.telemetry import instrument_app


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan context that initialises and tears down per-instance resources.

    Opens the state DB and QdrantStore on startup and closes them on shutdown
    so that tests using ``TestClient`` get clean teardown without leaking file
    handles or Qdrant embedded connections.

    The MCP sub-app lifespan (session manager for streamable HTTP) is composed
    here so that both surfaces start and stop in the same lifespan cycle.  The
    MCP sub-app is stored on ``app.state.mcp_asgi`` by ``create_app`` before
    this lifespan runs.

    The settings object is stored on ``app.state.settings`` by ``create_app``
    before the lifespan runs, so the lifespan can read it directly.

    Args:
        app: The FastAPI application being started.

    Yields:
        Control while the server is running.
    """
    from beacon.state.db import StateDB
    from beacon.storage.qdrant import QdrantStore

    settings: BeaconSettings = app.state.settings

    # Ensure the parent directory for the state DB exists.
    db_path = settings.state.db_path
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    state_db = StateDB(db_path=db_path)
    app.state.state_db = state_db

    # Reap any RUNNING or PENDING jobs left over from a previous process.
    # Both states are stale by definition at startup: the background worker
    # that owned them is no longer alive.  This unblocks the 409 guard so
    # the collection's sync endpoint can accept new requests immediately.
    from beacon.state.repo import SyncJobRepo as _SyncJobRepo

    _SyncJobRepo(state_db).fail_stale_running()  # all collections, no filter

    # Ensure the Qdrant storage path exists (embedded mode only).
    qdrant_path = settings.qdrant.path
    if settings.qdrant.url is None:
        Path(qdrant_path).mkdir(parents=True, exist_ok=True)

    qdrant_store = QdrantStore(settings)
    app.state.qdrant_store = qdrant_store

    # LLM client seam: None means the answer route will create a LiteLlmClient
    # lazily per request.  Tests may replace this with a fake after startup.
    # Only set if not already set (allows pre-startup injection in tests).
    if not hasattr(app.state, "llm_client"):
        app.state.llm_client = None

    # Embedder seam: None means the search/answer routes will create an
    # EmbedderProvider lazily.  Tests may inject a sparse-only fake here.
    if not hasattr(app.state, "embedder"):
        app.state.embedder = None

    # Compose the MCP sub-app lifespan so both surfaces start and stop together.
    # ``app.state.mcp_asgi`` is set by ``create_app`` before this lifespan runs.
    mcp_asgi: Any = app.state.mcp_asgi

    try:
        async with mcp_asgi.lifespan(mcp_asgi):
            yield
    finally:
        state_db.close()
        qdrant_store.close()


def create_app(settings: BeaconSettings | None = None) -> FastAPI:
    """Create an isolated FastAPI application with full Beacon middleware.

    This factory:
    1. Constructs a fresh FastAPI app with the lifespan context.
    2. Stores *settings* on ``app.state`` so routes can read it via request.
    3. Registers all exception handlers (problem-details for every error type).
    4. Installs the optional API-key middleware (when key is configured).
    5. Mounts all route routers.
    6. Builds the MCP server and mounts it at ``/mcp`` (streamable HTTP).
    7. Stores the MCP ASGI sub-app on ``app.state.mcp_asgi`` so the lifespan
       can compose its session-manager lifecycle, and the ``FastMCP`` instance
       on ``app.state.mcp_server`` so in-process MCP clients (tests, embedded
       hosts) can call tools without going over HTTP.
    8. Hooks in OTel instrumentation (no-op when not configured).

    Args:
        settings: Configuration for this app instance.  If ``None``, a default
            ``BeaconSettings()`` is constructed (reads from environment /
            ``.env``).

    Returns:
        A configured FastAPI application.  The lifespan has not yet been
        entered; call ``app`` from ``TestClient`` or ``uvicorn`` to start it.
    """
    from beacon.server.mcp import build_mcp_context_from_app_state, create_mcp_server

    if settings is None:
        settings = BeaconSettings()

    app = FastAPI(
        title="Beacon",
        description="Self-hosted knowledge-base RAG server",
        version="0.1.0",
        lifespan=_lifespan,
        # Disable the default 422 validation-error handler shape: we register
        # our own handler that emits problem+json.
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Store settings on app.state so the lifespan and routes can access them.
    app.state.settings = settings

    # Register exception handlers.
    register_error_handlers(app)

    # Install optional API-key middleware.
    if settings.server.api_key is not None:
        _install_auth_middleware(app, settings)

    # Mount route routers.
    app.include_router(health_router)
    app.include_router(collections_router)
    app.include_router(documents_router)
    app.include_router(sync_router)
    app.include_router(search_router)
    app.include_router(answer_router)

    # Build the MCP server and mount it at /mcp (streamable HTTP transport).
    # The context callables close over app.state so that post-startup fake
    # injection (e.g. app.state.llm_client = counting_fake) is honoured by
    # MCP tool calls exactly as it is by REST route requests.
    mcp_ctx = build_mcp_context_from_app_state(app.state)
    mcp_server = create_mcp_server(mcp_ctx)
    mcp_asgi = mcp_server.http_app(path="/")
    # Expose the FastMCP instance itself so in-process MCP clients can call
    # tools through the same app.state seams without an HTTP round-trip.
    app.state.mcp_server = mcp_server
    app.state.mcp_asgi = mcp_asgi
    app.mount("/mcp", mcp_asgi)

    # Wire up OTel instrumentation (no-op when OTel not configured).
    instrument_app(app, settings=settings)

    return app


def _install_auth_middleware(app: FastAPI, settings: BeaconSettings) -> None:
    """Add the ApiKeyMiddleware to *app* using the configured key.

    Args:
        app: The FastAPI application.
        settings: The server settings containing the API key.
    """
    from beacon.server.auth import ApiKeyMiddleware

    api_key = settings.server.api_key
    if api_key is None:
        return

    plain_key = api_key.get_secret_value()
    app.add_middleware(ApiKeyMiddleware, api_key=plain_key)
