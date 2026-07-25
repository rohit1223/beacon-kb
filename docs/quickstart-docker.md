# Quickstart: Docker Compose

This walks you from a clean checkout to a cited answer using Docker Compose.
The stack runs the Beacon API server, an embedded-free Qdrant vector store, and an optional Ollama local-LLM backend.
Every command below is copy-paste ready.

## Prerequisites

You need Docker with the Compose plugin (`docker compose version` should print a version).
No Python, model downloads, or cloud credentials are required for the base search path.

## 1. Bring up the core stack

From the repository root, start the API server and Qdrant:

```bash
docker compose up -d
```

This builds the `beacon` image from the local `Dockerfile` and starts two services.
The `beacon` service waits for Qdrant to report healthy before it accepts traffic.
The API listens on `http://localhost:8000`; Qdrant listens on `http://localhost:6333`.

Confirm the server is ready:

```bash
curl -sf http://localhost:8000/healthz
```

A `200` response means the server is up.

## 2. Create a collection and attach a source

Create a logical collection:

```bash
curl -s -X POST http://localhost:8000/collections \
  -H 'content-type: application/json' \
  -d '{"name": "docs"}'
```

Attach a folder connector.
The `root` path must be visible inside the container, so mount your documents into the `beacon` service (for example add `- ./mydocs:/data/mydocs:ro` under the `beacon` service `volumes` in `docker-compose.yml`) and point `root` at the in-container path:

```bash
curl -s -X POST http://localhost:8000/collections/docs/sources \
  -H 'content-type: application/json' \
  -d '{"connector_kind": "folder", "config": {"root": "/data/mydocs", "include_globs": "**/*.md"}}'
```

You can attach several sources to one collection (a folder plus a web site, say).
All attached sources sync into a single revision, so one search spans every source.

## 3. Sync the corpus

Trigger a sync and capture the job id:

```bash
JOB=$(curl -s -X POST http://localhost:8000/collections/docs/sync | python -c 'import sys,json; print(json.load(sys.stdin)["job_id"])')
```

Poll the job until it reports `succeeded`:

```bash
curl -s http://localhost:8000/jobs/$JOB
```

The response includes `state`, `sources_added`, and `sources_removed`.

## 4. Search

Search returns cited evidence with zero LLM calls:

```bash
curl -s -X POST http://localhost:8000/search \
  -H 'content-type: application/json' \
  -d '{"collection": "docs", "query": "how do I configure the widget", "top_k": 5}'
```

Each evidence item carries a label (`S1`, `S2`, ...), the source URI, and a snippet.

## 5. Ask for a cited answer (Ollama profile)

The base stack has no LLM configured, so `/answer` abstains rather than guessing.
To get a generated, cited answer with a fully local model, start the Ollama profile:

```bash
docker compose --profile ollama up -d
```

Pull a small instruction model into the running Ollama container:

```bash
docker compose exec ollama ollama pull llama3.2
```

Point the `beacon` service at Ollama by setting these environment variables under the `beacon` service in `docker-compose.yml`, then re-run `docker compose up -d`:

```yaml
BEACON_MODELS__LLM_MODEL: "ollama/llama3.2"
BEACON_MODELS__LLM_BASE_URL: "http://ollama:11434"
```

Now ask a question:

```bash
curl -s -X POST http://localhost:8000/answer \
  -H 'content-type: application/json' \
  -d '{"collection": "docs", "query": "how do I configure the widget"}'
```

The response carries `answer_text`, `citations` (the evidence labels the answer relies on), and `abstained`.
When the retrieved evidence does not support an answer, `abstained` is `true` and no ungrounded text is returned.

## Secrets

Reference secrets by environment variable name only; never inline a key in the compose file.
The commented lines in `docker-compose.yml` (`BEACON_SERVER__API_KEY`, `BEACON_QDRANT__API_KEY`, `BEACON_MODELS__LLM_API_KEY`) show where to wire them, for example `BEACON_MODELS__LLM_API_KEY: "${LLM_API_KEY}"` with `LLM_API_KEY` exported in your shell or a `.env` file.

## Tear down

```bash
docker compose --profile ollama down
```

Add `-v` to also remove the `beacon-data`, `qdrant-data`, and `ollama-data` volumes.

## PDF sources

The `folder` connector will index Markdown, HTML, and DOCX out of the box.
PDF extraction uses a layout model that downloads weights on first use, so it is opt-in and not exercised by the offline test suite; enable it only in an environment with model-cache access.
