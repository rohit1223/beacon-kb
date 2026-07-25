# Beacon

Beacon is a retrieval-augmented generation server for your own documents.
It syncs sources into a hybrid search index, answers questions with citations, and refuses to guess when the evidence is not there.
You run it as an HTTP API, drive it from the command line, or wire it into an agent over the Model Context Protocol.

## Why Beacon

- Grounded answers or none.
  Every answer cites the evidence it used, and Beacon abstains rather than fabricate when retrieval finds no support.
- Search is LLM-free.
  The `/search` path performs zero model calls, so retrieval is cheap, fast, and deterministic; the LLM is only invoked on `/answer`, exactly once per question.
- Hybrid retrieval by default.
  Dense and sparse retrieval are fused with reciprocal-rank fusion, with an optional bounded reranking stage.
- Multi-source collections.
  A collection can span several connectors (a docs folder plus a web site, say); they all sync into one revision so a single search covers every source.
- Safe, staged syncs.
  Each sync builds a shadow index and flips atomically only after validation, so the live corpus keeps serving through any failure, and a transient fetch error never retires an indexed source.
- Offline-first.
  The default stack runs an embedded vector store with no external services and no model downloads on the search path.

## Interfaces

- HTTP server.
  A FastAPI application exposes collection management, sync, `/search`, and `/answer`.
- CLI.
  A command-line surface drives the same operations from your terminal (see the pipx quickstart for running the server today; a dedicated `beacon serve` command is planned).
- MCP.
  Beacon integrates with the Model Context Protocol so agents can search and ask against your corpus as a tool.

## Quickstarts

- [Docker Compose quickstart](docs/quickstart-docker.md) - bring up the server, Qdrant, and an optional local LLM, then get a cited answer.
- [pipx quickstart](docs/quickstart-pipx.md) - install with pipx, run the server, and walk the sync, search, and ask journey with no containers.
- MCP quickstart - forthcoming; wiring Beacon into an MCP-capable agent lands with the MCP surface.

## Guarantees at a glance

- `/search` makes zero LLM calls.
- `/answer` makes exactly one LLM call when evidence supports an answer, and zero when it abstains.
- A sync that changes nothing does no parse, embed, or index-write work.
- A same-dimension, different-model query embedder is rejected with a typed error rather than returning silently wrong neighbours.
- A changed source is fetched exactly once per sync.

## Configuration

Beacon is configured entirely through `BEACON_`-prefixed environment variables (for example `BEACON_STATE__DB_PATH`, `BEACON_QDRANT__PATH`, `BEACON_MODELS__LLM_MODEL`).
Secrets are referenced by environment variable name only; never inline a key.
See the quickstarts for the common variables.

## Observability

Each sync stage and each retrieval is wrapped in an OpenTelemetry span; with no exporter configured the spans are no-ops.
See [docs/observability.md](docs/observability.md) for the stage taxonomy and exporter setup.

## Legacy library (`beacon_kb`)

Beacon began as `beacon_kb`, a modular, plugin-driven Python library for assembling RAG pipelines stage by stage.
That library still ships in this repository and is documented below; it will be removed once the server, CLI, and MCP surfaces fully supersede it (task 08.1).

<details>
<summary>beacon-kb library reference</summary>

A modular, plugin-driven Python library for building agentic retrieval-augmented generation (RAG) pipelines.
beacon-kb ships a composable stage-by-stage pipeline - connectors, parsers, chunkers, embedders, stores, retrievers, re-rankers, generators, and graders - with every stage replaceable through a lightweight entry-point registry.

### Base install (offline, no model downloads)

```bash
pip install beacon-kb
```

The base install pulls only NumPy and uses SQLite FTS5 (bundled with CPython) for keyword retrieval.
No credentials, no network calls, and no model downloads are required at import time.

### Optional extras

| Extra | What it adds |
|-------|-------------|
| `html` | HTML parsing via BeautifulSoup4 and lxml |
| `pdf` | PDF extraction via pypdf |
| `web` | HTTP connector via httpx |
| `confluence` | Atlassian Confluence connector |
| `remote` | Generic remote/API connector (httpx) |
| `local` | Local filesystem connector (stdlib only) |
| `mcp` | Model Context Protocol integration |
| `dev` | Ruff, mypy, pytest, pytest-cov, build |

Install one or more extras together:

```bash
pip install "beacon-kb[html,pdf,web]"
```

### Five-minute offline quickstart

```python
import beacon_kb

print(beacon_kb.__version__)
```

No network access is needed.
The package is fully typed (PEP 561 `py.typed` marker is included).

### Console scripts

Two equivalent entry points are provided:

```bash
beacon-kb --help
bkb --help
```

Both resolve to `beacon_kb.cli:main`.

### Plugin system

Third-party plugins register themselves via Python entry-point groups:

- `beacon_kb.connectors`
- `beacon_kb.parsers`
- `beacon_kb.chunkers`
- `beacon_kb.embedders`
- `beacon_kb.stores`
- `beacon_kb.retrievers`
- `beacon_kb.fusion`
- `beacon_kb.rerankers`
- `beacon_kb.generators`
- `beacon_kb.token_counters`
- `beacon_kb.planners`
- `beacon_kb.graders`
- `beacon_kb.routers`

</details>

## License

MIT - see [LICENSE](LICENSE).
