"""Typer CLI for Beacon: ``serve``, ``sync``, ``search``, ``ask``, and ``mcp``.

Rationale
---------
The CLI is a first-class, local-first surface, not a thin wrapper around a
running HTTP server.  ``search`` and ``ask`` run the SAME transport-free
pipeline functions the REST routes wrap (``run_search_pipeline`` and
``run_answer``), so an operator gets answers with ZERO servers running.  A
remote mode (``--url``) is offered for every stateful command; it speaks the
documented REST surface over ``httpx`` and decodes ``application/problem+json``
error bodies into the SAME renderer the in-process path uses for typed
``BeaconError`` values, so both modes present identical messages.

Cost contracts
--------------
``search`` performs zero LLM provider calls; ``ask`` performs exactly one (zero
when the pre-abstention gate fires).  These are structural properties of the
reused pipeline functions, and the CLI never introduces an extra call.

Exit codes (stable, tested)
---------------------------
``0`` success, INCLUDING abstention - an abstained answer is a correct outcome,
not a failure.  ``1`` for any typed ``BeaconError`` (rendered humanely with its
kind, detail, and a fix hint where one is known).  ``2`` for usage errors -
these are produced by Typer/Click for missing arguments or bad option values
and are not caught here.

Rendering discipline
--------------------
Each command has exactly ONE renderer with a ``--json`` switch; rendering never
interleaves with logging.  In ``--json`` mode the raw bundle / result is emitted
as JSON so agents can consume the CLI the same way they consume the REST API.

Test seam
---------
``llm_client_factory`` is a module-level attribute (default ``None``) that tests
replace to inject a counting fake into in-process ``ask``.  When ``None`` the
production ``LiteLlmClient`` is constructed lazily, so importing this module has
no provider dependency.

Configuration comes from ``BEACON_``-prefixed environment variables with ``__``
as the nesting delimiter (see :mod:`beacon.config`).
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Annotated, Any

import httpx
import typer

from beacon.answer.generate import LiteLlmClient, LlmClient, run_answer
from beacon.config import BeaconSettings
from beacon.errors import BeaconError, BeaconErrorKind
from beacon.ingest.chunking import ChunkerConfig
from beacon.ingest.embeddings import EmbedderProvider
from beacon.ingest.sync import SyncEngine, SyncReport
from beacon.models import AnswerResult, EvidenceBundle
from beacon.retrieval.filters import FilterSpec
from beacon.retrieval.pipeline import TOKEN_BUDGET, run_search_pipeline
from beacon.server.routes.sync import _instantiate_connector, _resolve_connector_definition
from beacon.state.db import StateDB
from beacon.state.repo import CollectionRepo, SyncJobRepo
from beacon.storage.qdrant import QdrantStore

__all__ = ["app", "llm_client_factory", "main"]

# ---------------------------------------------------------------------------
# Test seam
# ---------------------------------------------------------------------------

llm_client_factory: type[LlmClient] | None = None
"""Documented test seam for in-process ``ask``.

When ``None`` (production), ``ask`` constructs a ``LiteLlmClient`` lazily so the
answer path has no import-time provider dependency.  Tests set this attribute to
a zero-argument callable returning a fake ``LlmClient`` (e.g. a counting fake)
so the exactly-one-call cost contract can be asserted without a real provider.
"""

# ---------------------------------------------------------------------------
# Exit-code policy
# ---------------------------------------------------------------------------

_EXIT_OK = 0
_EXIT_BEACON_ERROR = 1
# Usage errors (exit 2) are emitted by Typer/Click, never constructed here.

# Fix hints keyed by error kind.  Absent kinds render without a hint line.
_FIX_HINTS: dict[BeaconErrorKind, str] = {
    BeaconErrorKind.NOT_FOUND: (
        "Check the collection name with 'beacon' (or create and sync it first)."
    ),
    BeaconErrorKind.READINESS: (
        "The collection has no live revision yet. Run 'beacon sync <collection>' "
        "and wait for it to succeed before searching."
    ),
    BeaconErrorKind.CONFLICT: (
        "A sync is already in progress for this collection. Wait for it to finish."
    ),
    BeaconErrorKind.BACKEND: (
        "A backend (Qdrant, state DB, or LLM provider) failed. Check the server logs."
    ),
    BeaconErrorKind.INGESTION: (
        "A source document could not be parsed. Check the source_uri in the message."
    ),
    BeaconErrorKind.CITATION: (
        "The model cited evidence that is not in the bundle. This is a model fault; retry."
    ),
    BeaconErrorKind.BUDGET: (
        "A cost or token budget was exceeded. Raise the budget or narrow the query."
    ),
}


app = typer.Typer(
    name="beacon",
    help="Beacon: self-hosted knowledge-base RAG server and client.",
    no_args_is_help=True,
    add_completion=False,
)


# ---------------------------------------------------------------------------
# Rendering helpers (one BeaconError renderer shared by both modes)
# ---------------------------------------------------------------------------


def _render_beacon_error(kind: str, detail: str, *, as_json: bool) -> None:
    """Render a typed error to stderr, then raise ``typer.Exit(1)``.

    This is the single error renderer used by BOTH the in-process path (a raised
    ``BeaconError``) and the remote path (a decoded ``problem+json`` body), so
    the two modes present identical messages.

    Args:
        kind:    Machine-readable error kind (e.g. ``not-found``).
        detail:  Human-readable explanation of this occurrence.
        as_json: When True, emit a compact JSON object instead of prose.

    Raises:
        typer.Exit: Always, with code 1.
    """
    try:
        kind_enum = BeaconErrorKind(kind)
    except ValueError:
        kind_enum = None
    hint = _FIX_HINTS.get(kind_enum) if kind_enum is not None else None

    if as_json:
        payload: dict[str, Any] = {"kind": kind, "detail": detail}
        if hint is not None:
            payload["fix"] = hint
        typer.echo(json.dumps(payload), err=True)
    else:
        typer.echo(f"Error [{kind}]: {detail}", err=True)
        if hint is not None:
            typer.echo(f"  fix: {hint}", err=True)
    raise typer.Exit(code=_EXIT_BEACON_ERROR)


def _problem_to_kind_detail(body: dict[str, Any]) -> tuple[str, str]:
    """Extract ``(kind, detail)`` from a decoded problem+json body.

    Beacon problem bodies carry a ``kind`` extension member; HTTPException-derived
    bodies (e.g. a 404 from a missing collection) do not, so the kind is inferred
    from the status code when absent.

    Args:
        body: Parsed problem+json object.

    Returns:
        Tuple of (kind string, detail string).
    """
    kind = body.get("kind")
    if not isinstance(kind, str):
        status = body.get("status")
        kind = _STATUS_TO_KIND.get(int(status) if isinstance(status, int) else 0, "backend")
    detail = body.get("detail")
    if not isinstance(detail, str) or not detail:
        detail = body.get("title", "The remote server returned an error.")
    return kind, str(detail)


# Inverse of KIND_TO_STATUS for problem bodies lacking a ``kind`` extension.
_STATUS_TO_KIND: dict[int, str] = {
    404: BeaconErrorKind.NOT_FOUND.value,
    409: BeaconErrorKind.CONFLICT.value,
    422: BeaconErrorKind.INGESTION.value,
    402: BeaconErrorKind.BUDGET.value,
    502: BeaconErrorKind.BACKEND.value,
    503: BeaconErrorKind.READINESS.value,
}


def _render_remote_problem(response: httpx.Response, *, as_json: bool) -> None:
    """Decode an httpx error response as problem+json and render it.

    Args:
        response: An ``httpx.Response`` with a non-2xx status.
        as_json:  Whether the caller requested JSON output.

    Raises:
        typer.Exit: Always, with code 1 (through ``_render_beacon_error``).
    """
    try:
        body = response.json()
    except (ValueError, json.JSONDecodeError):
        body = {}
    if not isinstance(body, dict):
        body = {}
    kind, detail = _problem_to_kind_detail(body)
    _render_beacon_error(kind, detail, as_json=as_json)


# ---------------------------------------------------------------------------
# In-process resource helpers
# ---------------------------------------------------------------------------


def _open_resources(settings: BeaconSettings) -> tuple[StateDB, QdrantStore]:
    """Open the StateDB and QdrantStore directly (no FastAPI app).

    Mirrors the resource wiring the FastAPI lifespan and the MCP stdio entry
    point use, but without any HTTP stack: local-first commands must run with
    zero servers.  The caller owns teardown of both resources.

    Args:
        settings: Configuration for this invocation.

    Returns:
        Tuple of an open StateDB and QdrantStore.
    """
    db = StateDB(db_path=settings.state.db_path)
    store = QdrantStore(settings)
    return db, store


def _build_embedder(settings: BeaconSettings) -> EmbedderProvider:
    """Construct the production embedder from settings.

    Args:
        settings: Configuration providing the embedding model and dimension.

    Returns:
        A lazily-loading ``EmbedderProvider``.
    """
    return EmbedderProvider(
        model_name=settings.models.embedding_model,
        dimension=settings.models.embedding_dimension,
    )


def _resolve_llm_client(settings: BeaconSettings) -> LlmClient:
    """Resolve the LLM client for in-process ``ask``, honouring the test seam.

    Args:
        settings: Configuration providing the LLM timeout.

    Returns:
        The fake client from ``llm_client_factory`` when set, else a lazily
        constructed ``LiteLlmClient``.
    """
    if llm_client_factory is not None:
        return llm_client_factory()
    return LiteLlmClient(timeout=settings.answer.llm_timeout_s)


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------


@app.command()
def serve(
    host: Annotated[
        str | None,
        typer.Option(help="Bind host (overrides BEACON_SERVER__HOST)."),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(help="Bind port (overrides BEACON_SERVER__PORT)."),
    ] = None,
) -> None:
    """Run the Beacon HTTP server with uvicorn.

    The app is built from configuration via ``create_app(settings)``.  ``--host``
    and ``--port`` override the configured values for this invocation only.

    Args:
        host: Optional bind-host override.
        port: Optional bind-port override.
    """
    import uvicorn

    from beacon.server.app import create_app

    settings = BeaconSettings()
    bind_host = host if host is not None else settings.server.host
    bind_port = port if port is not None else settings.server.port

    app_instance = create_app(settings)
    uvicorn.run(app_instance, host=bind_host, port=bind_port)


# ---------------------------------------------------------------------------
# sync
# ---------------------------------------------------------------------------


def _sync_in_process(collection: str, settings: BeaconSettings) -> SyncReport:
    """Run a sync in-process and return the report.

    Resolves the stored connector definition exactly as ``routes/sync.py`` does,
    creates a PENDING job record, and drives ``SyncEngine.run_sync`` with that
    pre-created job id.

    Args:
        collection: Logical collection name.
        settings:   Configuration for this invocation.

    Returns:
        The completed ``SyncReport``.

    Raises:
        NotFoundError: When the collection is not registered.
        BeaconError:   On any pipeline failure surfaced by the engine.
    """
    from beacon.errors import NotFoundError

    db, store = _open_resources(settings)
    try:
        collection_row = CollectionRepo(db).get(collection)
        if collection_row is None:
            raise NotFoundError(f"Collection {collection!r} not found")

        try:
            connector_kind, connector_config = _resolve_connector_definition(
                db=db,
                collection_name=collection,
                collection_row=collection_row,
            )
        except Exception as exc:  # HTTPException from the shared resolver.
            _reraise_as_beacon(exc, collection)
            raise  # unreachable; keeps mypy's control flow honest.

        connector = _instantiate_connector(connector_kind, connector_config)

        job_id = uuid.uuid4().hex
        SyncJobRepo(db).create(job_id=job_id, collection_name=collection)

        engine = SyncEngine(
            store=store,
            db=db,
            embedder=_build_embedder(settings),
            chunker_config=ChunkerConfig(),
            settings=settings,
        )
        return engine.run_sync(
            collection_name=collection,
            connector=connector,
            job_id=job_id,
        )
    finally:
        db.close()
        store.close()


def _reraise_as_beacon(exc: Exception, collection: str) -> None:
    """Translate a shared-resolver ``HTTPException`` into a typed ``BeaconError``.

    The connector-resolution helper in ``routes/sync.py`` raises FastAPI
    ``HTTPException`` (422) when no connector is configured.  The CLI never
    speaks HTTP status codes, so this maps that failure onto the ingestion kind
    with a message the shared renderer can present.

    Args:
        exc:        The exception raised by the shared resolver.
        collection: Collection name for the message.

    Raises:
        IngestionError: Always, when *exc* is an HTTPException.
        Exception:      Re-raises unchanged for anything else.
    """
    from fastapi import HTTPException

    from beacon.errors import IngestionError

    if isinstance(exc, HTTPException):
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        raise IngestionError(detail) from exc
    raise exc


def _render_sync_report(report: SyncReport, *, as_json: bool) -> None:
    """Render a completed sync report to stdout.

    Args:
        report:  The ``SyncReport`` to render.
        as_json: Emit the raw report as JSON when True.
    """
    if as_json:
        typer.echo(json.dumps(_sync_report_dict(report)))
        return
    typer.echo(f"Sync complete for collection {report.collection_name!r} (job {report.job_id}):")
    typer.echo(f"  added:      {report.sources_added}")
    typer.echo(f"  changed:    {report.sources_changed}")
    typer.echo(f"  deleted:    {report.sources_deleted}")
    typer.echo(f"  unchanged:  {report.sources_unchanged}")
    typer.echo(f"  transient:  {report.transient_failures}")
    typer.echo(f"  chunks:     {report.chunks_written}")
    for warning in report.warnings:
        typer.echo(f"  warning: {warning}")


def _sync_report_dict(report: SyncReport) -> dict[str, Any]:
    """Serialize a ``SyncReport`` to a JSON-safe dict."""
    return {
        "job_id": report.job_id,
        "collection_name": report.collection_name,
        "sources_added": report.sources_added,
        "sources_changed": report.sources_changed,
        "sources_deleted": report.sources_deleted,
        "sources_unchanged": report.sources_unchanged,
        "transient_failures": report.transient_failures,
        "chunks_written": report.chunks_written,
        "fingerprint": report.fingerprint,
        "physical_collection": report.physical_collection,
        "warnings": report.warnings,
    }


def _sync_remote(collection: str, url: str, *, as_json: bool) -> None:
    """Trigger a remote sync and poll ``/jobs/{id}`` until a terminal state.

    Args:
        collection: Logical collection name.
        url:        Base URL of the remote Beacon server.
        as_json:    Whether to emit the final job record as JSON.
    """
    base = url.rstrip("/")
    with httpx.Client(base_url=base, timeout=30.0) as client:
        resp = client.post(f"/collections/{collection}/sync")
        if resp.status_code >= 400:
            _render_remote_problem(resp, as_json=as_json)
        job_id = resp.json()["job_id"]

        terminal = {"succeeded", "failed"}
        while True:
            job_resp = client.get(f"/jobs/{job_id}")
            if job_resp.status_code >= 400:
                _render_remote_problem(job_resp, as_json=as_json)
            job = job_resp.json()
            if job["state"] in terminal:
                break
            time.sleep(0.5)

    if as_json:
        typer.echo(json.dumps(job))
        return
    if job["state"] == "failed":
        detail = job.get("error_detail") or {}
        message = (
            detail.get("message", "sync failed")
            if isinstance(detail, dict)
            else "sync failed"
        )
        _render_beacon_error(BeaconErrorKind.BACKEND.value, str(message), as_json=as_json)
    typer.echo(f"Sync {job['state']} for collection {collection!r} (job {job_id}):")
    typer.echo(f"  added:     {job.get('sources_added')}")
    typer.echo(f"  removed:   {job.get('sources_removed')}")
    typer.echo(f"  unchanged: {job.get('sources_unchanged')}")


@app.command()
def sync(
    collection: Annotated[str, typer.Argument(help="Collection name to sync.")],
    url: Annotated[
        str | None,
        typer.Option(help="Sync against a remote server instead of running in-process."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the raw sync report as JSON."),
    ] = False,
) -> None:
    """Sync a collection's configured connector into the index.

    Defaults to running IN-PROCESS with zero servers: resolves the stored
    connector definition, creates a job record, runs the sync engine, and prints
    the report.  With ``--url`` it POSTs ``/collections/{c}/sync`` on the remote
    server and polls ``/jobs/{id}`` until the job reaches a terminal state.

    Args:
        collection:  Collection name to sync.
        url:         Optional remote-server base URL (enables remote mode).
        json_output: Emit the raw report/job record as JSON.
    """
    try:
        if url is not None:
            _sync_remote(collection, url, as_json=json_output)
            return
        settings = BeaconSettings()
        report = _sync_in_process(collection, settings)
        _render_sync_report(report, as_json=json_output)
    except BeaconError as exc:
        _render_beacon_error(exc.kind.value, exc.message, as_json=json_output)


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


def _render_search_bundle(bundle: EvidenceBundle, *, as_json: bool) -> None:
    """Render a search evidence bundle to stdout.

    Args:
        bundle:  The assembled ``EvidenceBundle``.
        as_json: Emit the raw bundle as JSON when True.
    """
    if as_json:
        typer.echo(bundle.model_dump_json())
        return
    if not bundle.evidence:
        typer.echo("No evidence found.")
        return
    for ev in bundle.evidence:
        snippet = ev.snippet
        source_uri = snippet.source_uri if snippet is not None else "(unknown)"
        text = snippet.text if snippet is not None else ""
        score = f"{ev.score:.4f}" if ev.score is not None else "-"
        typer.echo(f"[{ev.label}] score={score} {source_uri}")
        if text:
            typer.echo(f"    {text}")


@app.command()
def search(
    collection: Annotated[str, typer.Argument(help="Collection name to search.")],
    query: Annotated[str, typer.Argument(help="Natural-language query.")],
    top_k: Annotated[
        int | None,
        typer.Option(help="Maximum number of hits (defaults to configured top_k)."),
    ] = None,
    url: Annotated[
        str | None,
        typer.Option(help="Search a remote server instead of running in-process."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the raw evidence bundle as JSON."),
    ] = False,
) -> None:
    """Search a collection and render labeled evidence (zero LLM calls).

    Runs ``run_search_pipeline`` IN-PROCESS by default (no server required), or
    POSTs ``/search`` when ``--url`` is given.  Either way it renders labels,
    source URIs, snippets, and scores; ``--json`` emits the raw bundle.

    Args:
        collection:  Collection name to search.
        query:       Natural-language query string.
        top_k:       Optional per-invocation hit ceiling.
        url:         Optional remote-server base URL (enables remote mode).
        json_output: Emit the raw bundle as JSON.
    """
    try:
        if url is not None:
            bundle = _search_remote(collection, query, top_k, url, as_json=json_output)
        else:
            settings = BeaconSettings()
            resolved_top_k = top_k if top_k is not None else settings.retrieval.top_k
            db, store = _open_resources(settings)
            try:
                bundle = run_search_pipeline(
                    state_db=db,
                    store=store,
                    embedder=_build_embedder(settings),
                    spec=FilterSpec(collection=collection),
                    query_text=query,
                    top_k=resolved_top_k,
                    token_budget=TOKEN_BUDGET,
                )
            finally:
                db.close()
                store.close()
        _render_search_bundle(bundle, as_json=json_output)
    except BeaconError as exc:
        _render_beacon_error(exc.kind.value, exc.message, as_json=json_output)


def _search_remote(
    collection: str,
    query: str,
    top_k: int | None,
    url: str,
    *,
    as_json: bool,
) -> EvidenceBundle:
    """POST ``/search`` on a remote server and decode the bundle.

    Args:
        collection: Collection name.
        query:      Query string.
        top_k:      Optional hit ceiling.
        url:        Remote-server base URL.
        as_json:    Whether the caller requested JSON output (for error rendering).

    Returns:
        The decoded ``EvidenceBundle``.
    """
    body: dict[str, Any] = {"collection": collection, "query": query}
    if top_k is not None:
        body["top_k"] = top_k
    with httpx.Client(base_url=url.rstrip("/"), timeout=30.0) as client:
        resp = client.post("/search", json=body)
        if resp.status_code >= 400:
            _render_remote_problem(resp, as_json=as_json)
        return EvidenceBundle.model_validate(resp.json())


# ---------------------------------------------------------------------------
# ask
# ---------------------------------------------------------------------------


def _render_answer(result: AnswerResult, *, as_json: bool) -> None:
    """Render an answer result, treating abstention as a correct outcome.

    Args:
        result:  The ``AnswerResult`` to render.
        as_json: Emit the raw result as JSON when True.
    """
    if as_json:
        typer.echo(result.model_dump_json())
        return
    if result.abstained:
        reason = result.reason or "no reason recorded"
        typer.echo(f"Abstained: {reason}")
        return
    typer.echo(result.answer_text)
    if result.citations:
        typer.echo("")
        typer.echo("Sources:")
        for citation in result.citations:
            typer.echo(f"  [{citation.label}] {citation.source_uri}")


@app.command()
def ask(
    collection: Annotated[str, typer.Argument(help="Collection name to query.")],
    question: Annotated[str, typer.Argument(help="Natural-language question.")],
    top_k: Annotated[
        int | None,
        typer.Option(help="Maximum number of hits (defaults to configured top_k)."),
    ] = None,
    url: Annotated[
        str | None,
        typer.Option(help="Ask a remote server instead of running in-process."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the raw answer result as JSON."),
    ] = False,
) -> None:
    """Answer a question over a collection with a cited, grounded answer.

    Runs retrieval plus ``run_answer`` IN-PROCESS (exactly one LLM call, zero on
    pre-abstention), or POSTs ``/answer`` when ``--url`` is given.  A cited
    answer is printed on success; an abstention renders its reason clearly and
    STILL EXITS 0 because abstaining is a correct outcome.

    Args:
        collection:  Collection name to query.
        question:    Natural-language question.
        top_k:       Optional per-invocation hit ceiling.
        url:         Optional remote-server base URL (enables remote mode).
        json_output: Emit the raw result as JSON.
    """
    try:
        if url is not None:
            result = _ask_remote(collection, question, top_k, url, as_json=json_output)
        else:
            settings = BeaconSettings()
            resolved_top_k = top_k if top_k is not None else settings.retrieval.top_k
            db, store = _open_resources(settings)
            try:
                bundle = run_search_pipeline(
                    state_db=db,
                    store=store,
                    embedder=_build_embedder(settings),
                    spec=FilterSpec(collection=collection),
                    query_text=question,
                    top_k=resolved_top_k,
                    token_budget=TOKEN_BUDGET,
                )
                abstain_threshold = (
                    settings.retrieval.score_threshold
                    if settings.answer.abstain_when_uncertain
                    else 0.0
                )
                result = run_answer(
                    bundle,
                    question,
                    _resolve_llm_client(settings),
                    model=settings.models.llm_model,
                    temperature=settings.answer.temperature,
                    max_tokens=settings.answer.max_tokens,
                    abstain_threshold=abstain_threshold,
                )
            finally:
                db.close()
                store.close()
        _render_answer(result, as_json=json_output)
    except BeaconError as exc:
        _render_beacon_error(exc.kind.value, exc.message, as_json=json_output)


def _ask_remote(
    collection: str,
    question: str,
    top_k: int | None,
    url: str,
    *,
    as_json: bool,
) -> AnswerResult:
    """POST ``/answer`` on a remote server and decode the result.

    Args:
        collection: Collection name.
        question:   Question string.
        top_k:      Optional hit ceiling.
        url:        Remote-server base URL.
        as_json:    Whether the caller requested JSON output (for error rendering).

    Returns:
        The decoded ``AnswerResult``.
    """
    body: dict[str, Any] = {"collection": collection, "query": question}
    if top_k is not None:
        body["top_k"] = top_k
    with httpx.Client(base_url=url.rstrip("/"), timeout=120.0) as client:
        resp = client.post("/answer", json=body)
        if resp.status_code >= 400:
            _render_remote_problem(resp, as_json=as_json)
        return AnswerResult.model_validate(resp.json())


# ---------------------------------------------------------------------------
# mcp
# ---------------------------------------------------------------------------


@app.command()
def mcp() -> None:
    """Serve the Beacon MCP tools over stdio (delegates to mcp_stdio.main).

    This is a thin delegate: the stdio server owns all stdout discipline and
    resource wiring, so the CLI adds nothing but the entry point.
    """
    from beacon.server.mcp_stdio import main as mcp_main

    mcp_main()


def main() -> None:
    """Console-script entry point for the ``beacon`` command."""
    app()


if __name__ == "__main__":  # pragma: no cover - exercised via the console script.
    app()
