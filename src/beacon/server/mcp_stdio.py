"""Stdio entry point for the Beacon MCP server.

``python -m beacon.server.mcp_stdio`` serves the four ``kb_`` tools over the
MCP stdio transport, which is how local agent hosts (Claude Desktop, Claude
Code) typically spawn MCP servers: one subprocess per client, JSON-RPC frames
on stdin/stdout, until the client closes the stream.

Design decisions
----------------
Resources are wired directly - ``BeaconSettings`` from the environment, then
``StateDB``, ``QdrantStore``, and the lazy embedder / LLM client seams - with
NO FastAPI app in the process.  The FastAPI stack exists for the HTTP surface;
a stdio subprocess needs none of it, and building it would drag in middleware,
route modules, and a second lifespan for nothing.  The seams are the same ones
``create_mcp_server`` uses under FastAPI (via
``build_mcp_context_from_app_state`` over a plain namespace), so tool behavior
and cost contracts are identical on both transports.

Unlike the FastAPI lifespan, this entry point does NOT reap stale RUNNING sync
jobs at startup: the stdio server owns no background workers, and a stdio
subprocess may run alongside a live ``beacon serve`` process that legitimately
owns a RUNNING job on the shared state DB.

Stdout discipline
-----------------
In stdio mode stdout is the protocol channel; a single stray ``print`` or a
logging handler bound to stdout corrupts the MCP framing.  ``main`` therefore
configures the root logger to stderr (``force=True`` evicts any handler a
library may have attached to stdout) BEFORE any resource is constructed, and
the FastMCP banner is disabled so nothing but protocol frames reaches stdout.
The integration test in ``tests/beacon/integration/test_mcp_stdio.py`` captures
both streams of the real subprocess and asserts this invariant.

Configuration
-------------
All configuration comes from ``BEACON_``-prefixed environment variables with
``__`` as the nesting delimiter (see ``beacon.config.BeaconSettings``), e.g.
``BEACON_STATE__DB_PATH`` and ``BEACON_QDRANT__PATH``.  Embedded Qdrant
(``BEACON_QDRANT__URL`` unset) takes an exclusive lock on its storage path, so
a stdio server sharing data with a running HTTP server must point at a Qdrant
URL instead.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import SimpleNamespace

from beacon.config import BeaconSettings
from beacon.server.mcp import build_mcp_context_from_app_state, create_mcp_server
from beacon.state.db import StateDB
from beacon.storage.qdrant import QdrantStore

__all__ = ["main"]

logger = logging.getLogger(__name__)


def _configure_stderr_logging(level: int = logging.INFO) -> None:
    """Route ALL root-logger output to stderr, evicting stdout handlers.

    Must run before any resource construction so that no library logging
    (qdrant-client, fastembed, litellm) can reach stdout and corrupt the MCP
    protocol framing.  ``force=True`` removes handlers already attached to the
    root logger by earlier imports.

    Args:
        level: Root logger level; INFO keeps startup diagnostics visible in
            the host's server log without flooding it.
    """
    logging.basicConfig(
        stream=sys.stderr,
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )


def main() -> None:
    """Serve the Beacon MCP tools over stdio until the client closes the stream.

    Builds ``BeaconSettings`` from the environment, opens the StateDB and
    QdrantStore directly (no FastAPI app), constructs the server via
    ``create_mcp_server``, and runs FastMCP's stdio transport.  Returns (exit
    code 0) after clean teardown when stdin reaches EOF.

    Raises:
        BackendError: If the state DB or Qdrant store cannot be opened.
    """
    _configure_stderr_logging()

    settings = BeaconSettings()

    # Ensure storage directories exist (same rules as the FastAPI lifespan).
    Path(settings.state.db_path).parent.mkdir(parents=True, exist_ok=True)
    if settings.qdrant.url is None:
        Path(settings.qdrant.path).mkdir(parents=True, exist_ok=True)

    state_db = StateDB(db_path=settings.state.db_path)
    try:
        qdrant_store = QdrantStore(settings)
        try:
            # A plain namespace stands in for FastAPI's app.state: the context
            # builder only needs attribute access, and the None seams give the
            # same lazy embedder / LLM construction as the HTTP surface.
            seams = SimpleNamespace(
                settings=settings,
                state_db=state_db,
                qdrant_store=qdrant_store,
                embedder=None,
                llm_client=None,
            )
            server = create_mcp_server(build_mcp_context_from_app_state(seams))

            logger.info(
                "Beacon MCP stdio server starting (state db: %s)",
                settings.state.db_path,
            )
            # show_banner=False: the banner is decorative, may attempt a
            # version check over the network, and stdio mode must emit nothing
            # that is not a protocol frame.
            server.run(transport="stdio", show_banner=False)
            logger.info("Beacon MCP stdio server stopped (stdin closed)")
        finally:
            qdrant_store.close()
    finally:
        state_db.close()


if __name__ == "__main__":  # pragma: no cover - exercised via subprocess test
    main()
