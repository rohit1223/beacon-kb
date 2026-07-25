"""FastMCP server exposing Beacon knowledge-base tools over the MCP protocol.

Design decisions
----------------
The four tools (``kb_search``, ``kb_answer``, ``kb_sync_status``,
``kb_list_collections``) are thin adapters over the same transport-free pipeline
functions used by the REST routes.  They never import FastAPI, httpx, or any
REST route module; all retrieval logic lives in ``beacon.retrieval.pipeline``
and ``beacon.answer.generate``.

``McpContext`` is a plain dataclass of callables.  Each callable resolves one
live seam at call time so that post-startup fake injection on ``app.state``
reaches both REST and MCP paths identically.  The closures capture ``app.state``
references, not the objects themselves, so a test can replace
``app.state.llm_client`` after startup and the next MCP tool call will see the
updated value.

Error taxonomy
--------------
Every ``BeaconError`` is converted to a typed ``ToolError`` whose message
carries the ``kind`` field of the error so the caller can dispatch on it
without inspecting class names.  The kind-to-title mapping is one explicit
table (``KIND_TO_TOOL_ERROR_TITLE``, mirroring ``KIND_TO_STATUS`` in
``beacon.problems``) so that adding a new ``BeaconErrorKind`` without an MCP
mapping is caught by the totality test rather than silently falling through
to a generic error.  Unexpected exceptions become a generic ``ToolError``
with a safe, secret-free message - no stack trace or internal detail leaks
across the tool boundary.

Cost contracts (preserved from the REST layer)
----------------------------------------------
- ``kb_search`` makes ZERO LLM provider calls.
- ``kb_answer`` makes EXACTLY ONE provider call (zero on pre-abstention).
- ``kb_sync_status`` and ``kb_list_collections`` make ZERO LLM calls.

MCP mounting
------------
``create_mcp_server`` returns a ``FastMCP`` instance.  The caller (``app.py``)
calls ``server.http_app(path='/')`` to obtain a Starlette ASGI sub-app, mounts
it at ``/mcp`` on the FastAPI parent, and composes the sub-app lifespan inside
the parent lifespan context so both surfaces start and stop cleanly together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from beacon.answer.generate import DEFAULT_ABSTAIN_THRESHOLD, LiteLlmClient, LlmClient, run_answer
from beacon.config import BeaconSettings
from beacon.errors import BeaconError, BeaconErrorKind, NotFoundError
from beacon.ingest.embeddings import Embedder, EmbedderProvider
from beacon.models import (
    AnswerResult,
    CollectionResponse,
    EvidenceBundle,
    LastJobSummary,
)
from beacon.retrieval.filters import FilterSpec
from beacon.retrieval.pipeline import TOKEN_BUDGET, run_search_pipeline
from beacon.state.db import StateDB
from beacon.state.repo import (
    CollectionRepo,
    RevisionRepo,
    SyncJobRepo,
    derive_corpus_state,
)
from beacon.storage.qdrant import QdrantStore

__all__ = [
    "KIND_TO_TOOL_ERROR_TITLE",
    "McpContext",
    "create_mcp_server",
]


# ---------------------------------------------------------------------------
# Context seam
# ---------------------------------------------------------------------------


@dataclass
class McpContext:
    """Callables that resolve the live app-state seams at tool call time.

    Each callable is a zero-argument factory that returns the current value of
    the corresponding ``app.state`` attribute.  Closures over ``app.state``
    rather than the concrete objects mean that tests can replace
    ``app.state.llm_client`` (or ``embedder``) after the lifespan starts and
    the next tool call picks up the updated value - exactly the same seam used
    by the REST routes.

    Attributes:
        get_settings: Returns the ``BeaconSettings`` for this app instance.
        get_state_db: Returns the open ``StateDB`` for this app instance.
        get_store:    Returns the open ``QdrantStore`` for this app instance.
        get_embedder: Returns the active ``Embedder``, constructing the default
                      ``EmbedderProvider`` lazily on first call when the seam
                      holds ``None`` (same logic as ``_resolve_embedder`` in the
                      search route).
        get_llm_client: Returns the active ``LlmClient``, constructing a
                        ``LiteLlmClient`` lazily when the seam holds ``None``
                        (same logic as the answer route).
    """

    get_settings: Any  # () -> BeaconSettings
    get_state_db: Any  # () -> StateDB
    get_store: Any  # () -> QdrantStore
    get_embedder: Any  # () -> Embedder
    get_llm_client: Any  # () -> LlmClient


# ---------------------------------------------------------------------------
# Error translation
#
# One explicit table: every BeaconErrorKind member must have an entry here.
# This mirrors KIND_TO_STATUS in beacon.problems for the REST surface.  The
# totality test in tests/beacon/integration/test_mcp_stdio.py iterates
# BeaconErrorKind and fails when a kind is added without a mapping, so a new
# kind can never silently fall through to a generic tool error.
# ---------------------------------------------------------------------------

KIND_TO_TOOL_ERROR_TITLE: dict[BeaconErrorKind, str] = {
    BeaconErrorKind.READINESS: "Service Not Ready",
    BeaconErrorKind.BACKEND: "Backend Error",
    BeaconErrorKind.INGESTION: "Ingestion Error",
    BeaconErrorKind.CITATION: "Citation Error",
    BeaconErrorKind.BUDGET: "Budget Exceeded",
    BeaconErrorKind.CONFLICT: "Conflict",
    BeaconErrorKind.NOT_FOUND: "Not Found",
}


def _beacon_error_to_tool_error(exc: BeaconError) -> ToolError:
    """Translate a typed BeaconError to a ToolError carrying the error kind.

    The message format ``kind=<kind>: <title>: <message>`` lets callers
    dispatch on the kind field (everything before the first colon) without
    inspecting class names.  The title comes from the explicit
    ``KIND_TO_TOOL_ERROR_TITLE`` table; an unmapped kind raises ``KeyError``
    here and is caught by the totality test, never shipped.

    Args:
        exc: The BeaconError to translate.

    Returns:
        A ToolError with a kind-prefixed message.
    """
    title = KIND_TO_TOOL_ERROR_TITLE[exc.kind]
    return ToolError(f"kind={exc.kind.value}: {title}: {exc.message}")


# ---------------------------------------------------------------------------
# Server factory
# ---------------------------------------------------------------------------


def create_mcp_server(ctx: McpContext) -> FastMCP:
    """Create and configure the Beacon FastMCP server with the four kb_ tools.

    The returned server exposes:
    - ``kb_search``           - hybrid retrieval (zero LLM calls).
    - ``kb_answer``           - retrieval + answer (one LLM call, or zero on abstention).
    - ``kb_sync_status``      - per-collection corpus state and latest job.
    - ``kb_list_collections`` - all collections with corpus states.

    Args:
        ctx: Context providing callables to resolve live app-state seams.

    Returns:
        A configured ``FastMCP`` instance ready for ``http_app()`` mounting.
    """
    mcp = FastMCP(name="beacon-kb")

    # -----------------------------------------------------------------------
    # kb_search
    # -----------------------------------------------------------------------

    @mcp.tool(description=(
        "Search the Beacon knowledge base and return an EvidenceBundle. "
        "Performs hybrid retrieval (dense + sparse) with zero LLM calls."
    ))
    async def kb_search(
        collection: str,
        query: str,
        top_k: int = 10,
        sources: list[str] | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Search a Beacon collection and return ranked evidence.

        Declared async so FastMCP runs it on the event-loop thread rather than
        the thread pool, keeping SQLite connection access thread-safe.

        Args:
            collection: Logical collection name.
            query:      Natural-language query string.
            top_k:      Maximum number of primary evidence items to return.
            sources:    Restrict to these source URIs (OR semantics; empty means no filter).
            tags:       Restrict to chunks carrying any of these tags (empty means no filter).

        Returns:
            Serialized EvidenceBundle (evidence list + token-budget recap).

        Raises:
            ToolError: With kind prefix on BeaconError; generic on unexpected error.
        """
        try:
            settings: BeaconSettings = ctx.get_settings()
            resolved_top_k = top_k if top_k > 0 else settings.retrieval.top_k
            state_db: StateDB = ctx.get_state_db()
            store: QdrantStore = ctx.get_store()
            embedder: Embedder = ctx.get_embedder()

            spec = FilterSpec(
                collection=collection,
                source_uris=tuple(sources) if sources else (),
                tags=tuple(tags) if tags else (),
            )

            bundle: EvidenceBundle = run_search_pipeline(
                state_db=state_db,
                store=store,
                embedder=embedder,
                spec=spec,
                query_text=query,
                top_k=resolved_top_k,
                token_budget=TOKEN_BUDGET,
            )
            return bundle.model_dump()
        except BeaconError as exc:
            raise _beacon_error_to_tool_error(exc) from exc
        except Exception as exc:
            raise ToolError("Search failed due to an unexpected internal error.") from exc

    # -----------------------------------------------------------------------
    # kb_answer
    # -----------------------------------------------------------------------

    @mcp.tool(description=(
        "Retrieve evidence and generate a grounded answer. "
        "Makes exactly one LLM call (zero on abstention). "
        "Abstention is returned as data (abstained=true), never as a tool error."
    ))
    async def kb_answer(
        collection: str,
        query: str,
        top_k: int = 10,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Generate a grounded answer from the Beacon knowledge base.

        Declared async so FastMCP runs it on the event-loop thread rather than
        the thread pool, keeping SQLite connection access thread-safe.

        Args:
            collection: Logical collection name.
            query:      Natural-language question.
            top_k:      Maximum number of evidence items for context.
            model:      LLM model override (uses configured default when None).

        Returns:
            Serialized AnswerResult. When abstained, ``abstained=true`` and
            ``reason`` carry the machine-readable abstention reason.

        Raises:
            ToolError: With kind prefix on BeaconError; generic on unexpected error.
        """
        try:
            settings: BeaconSettings = ctx.get_settings()
            resolved_top_k = top_k if top_k > 0 else settings.retrieval.top_k
            state_db: StateDB = ctx.get_state_db()
            store: QdrantStore = ctx.get_store()
            embedder: Embedder = ctx.get_embedder()
            llm_client: LlmClient = ctx.get_llm_client()

            spec = FilterSpec(
                collection=collection,
                source_uris=(),
                tags=(),
            )

            bundle: EvidenceBundle = run_search_pipeline(
                state_db=state_db,
                store=store,
                embedder=embedder,
                spec=spec,
                query_text=query,
                top_k=resolved_top_k,
                token_budget=TOKEN_BUDGET,
            )

            resolved_model = model if model is not None else settings.models.llm_model

            abstain_threshold: float = (
                settings.retrieval.score_threshold
                if settings.answer.abstain_when_uncertain
                else DEFAULT_ABSTAIN_THRESHOLD
            )

            result: AnswerResult = run_answer(
                bundle,
                query,
                llm_client,
                model=resolved_model,
                temperature=settings.answer.temperature,
                max_tokens=settings.answer.max_tokens,
                abstain_threshold=abstain_threshold,
            )
            return result.model_dump()
        except BeaconError as exc:
            raise _beacon_error_to_tool_error(exc) from exc
        except Exception as exc:
            raise ToolError("Answer failed due to an unexpected internal error.") from exc

    # -----------------------------------------------------------------------
    # kb_sync_status
    # -----------------------------------------------------------------------

    @mcp.tool(description=(
        "Report per-collection corpus state and latest sync job summary. "
        "When collection is None, reports all collections."
    ))
    async def kb_sync_status(
        collection: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return corpus state and latest sync job for one or all collections.

        Declared async so FastMCP runs it on the event-loop thread rather than
        the thread pool, keeping SQLite connection access thread-safe.

        Args:
            collection: Logical collection name, or None for all collections.

        Returns:
            List of serialized CollectionResponse objects (one per collection).

        Raises:
            ToolError: With kind=not-found when *collection* is not registered;
                with kind prefix on other BeaconErrors; generic on unexpected
                error.
        """
        try:
            state_db: StateDB = ctx.get_state_db()
            col_repo = CollectionRepo(state_db)

            if collection is not None:
                row = col_repo.get(collection)
                if row is None:
                    raise NotFoundError(f"Collection {collection!r} does not exist.")
                rows = [row]
            else:
                rows = col_repo.list()

            results: list[dict[str, Any]] = []
            rev_repo = RevisionRepo(state_db)
            job_repo = SyncJobRepo(state_db)

            for row in rows:
                name = str(row["name"])
                created_at = str(row["created_at"])
                corpus_state = derive_corpus_state(state_db, collection_name=name)

                live_row = rev_repo.get_live(collection_name=name)
                live_revision: str | None = (
                    str(live_row["revision_id"]) if live_row is not None else None
                )

                jobs = job_repo.list_by_collection(name)
                last_job: LastJobSummary | None = None
                if jobs:
                    j = jobs[0]
                    last_job = LastJobSummary(
                        job_id=str(j["job_id"]),
                        state=str(j["state"]),
                        created_at=str(j["created_at"]),
                        finished_at=(
                            str(j["finished_at"]) if j["finished_at"] is not None else None
                        ),
                    )

                response = CollectionResponse(
                    name=name,
                    corpus_state=corpus_state.value,
                    created_at=created_at,
                    live_revision=live_revision,
                    last_job=last_job,
                )
                results.append(response.model_dump())

            return results
        except BeaconError as exc:
            raise _beacon_error_to_tool_error(exc) from exc
        except Exception as exc:
            raise ToolError(
                "Sync status failed due to an unexpected internal error."
            ) from exc

    # -----------------------------------------------------------------------
    # kb_list_collections
    # -----------------------------------------------------------------------

    @mcp.tool(description=(
        "List all registered Beacon collections with their corpus states."
    ))
    async def kb_list_collections() -> list[dict[str, Any]]:
        """List all registered collections with corpus states.

        Declared async so FastMCP runs it on the event-loop thread rather than
        the thread pool, keeping SQLite connection access thread-safe.

        Returns:
            List of serialized CollectionResponse objects.

        Raises:
            ToolError: With kind prefix on BeaconError; generic on unexpected error.
        """
        try:
            state_db: StateDB = ctx.get_state_db()
            col_repo = CollectionRepo(state_db)
            rows = col_repo.list()

            results: list[dict[str, Any]] = []
            for row in rows:
                name = str(row["name"])
                created_at = str(row["created_at"])
                corpus_state = derive_corpus_state(state_db, collection_name=name)
                response = CollectionResponse(
                    name=name,
                    corpus_state=corpus_state.value,
                    created_at=created_at,
                )
                results.append(response.model_dump())

            return results
        except BeaconError as exc:
            raise _beacon_error_to_tool_error(exc) from exc
        except Exception as exc:
            raise ToolError(
                "List collections failed due to an unexpected internal error."
            ) from exc

    return mcp


# ---------------------------------------------------------------------------
# App-state context builder (convenience for the app factory)
# ---------------------------------------------------------------------------


def build_mcp_context_from_app_state(app_state: Any) -> McpContext:
    """Build an McpContext from an ASGI ``app.state`` object.

    Each callable captures a reference to ``app_state`` (not to the concrete
    object) so that tests replacing ``app_state.llm_client`` or
    ``app_state.embedder`` after startup are visible to the next tool call.

    The embedder and LLM client are resolved lazily using the same rules as the
    REST routes: ``None`` on ``app_state`` triggers construction of the default
    ``EmbedderProvider`` / ``LiteLlmClient`` and caches the result on
    ``app_state``.

    Args:
        app_state: The FastAPI ``app.state`` object (supports attribute access).

    Returns:
        A configured McpContext.
    """

    def get_settings() -> BeaconSettings:
        return app_state.settings  # type: ignore[no-any-return]

    def get_state_db() -> StateDB:
        return app_state.state_db  # type: ignore[no-any-return]

    def get_store() -> QdrantStore:
        return app_state.qdrant_store  # type: ignore[no-any-return]

    def get_embedder() -> Embedder:
        embedder: Embedder | None = getattr(app_state, "embedder", None)
        if embedder is None:
            settings: BeaconSettings = app_state.settings
            embedder = EmbedderProvider(
                model_name=settings.models.embedding_model,
                dimension=settings.models.embedding_dimension,
            )
            app_state.embedder = embedder
        return embedder

    def get_llm_client() -> LlmClient:
        llm_client: LlmClient | None = getattr(app_state, "llm_client", None)
        if llm_client is None:
            settings: BeaconSettings = app_state.settings
            llm_client = LiteLlmClient(timeout=settings.answer.llm_timeout_s)
            app_state.llm_client = llm_client
        return llm_client

    return McpContext(
        get_settings=get_settings,
        get_state_db=get_state_db,
        get_store=get_store,
        get_embedder=get_embedder,
        get_llm_client=get_llm_client,
    )
