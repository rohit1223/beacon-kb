# Quickstart: pipx

This walks you from a pipx install to a cited answer, running everything on your machine with no containers.
Beacon runs its vector store in embedded mode by default, so there is no separate database service to manage.
Every command below is copy-paste ready.

## Prerequisites

You need Python 3.12 or newer and [pipx](https://pipx.pypa.io/).
No cloud credentials are required for the search path; an LLM is only needed for the generated-answer step.

## 1. Install

Install Beacon into an isolated pipx environment, including the server extra:

```bash
pipx install "beacon-kb[server]"
```

The server stack (FastAPI and Uvicorn) ships in the base dependencies, so the API is runnable straight after install.
Add connector extras as you need them, for example `pipx install "beacon-kb[server,web,html]"` for the web connector and HTML parsing.

## 2. Start the server

Beacon exposes an ASGI application factory at `beacon.server.app:create_app`.
Run it with Uvicorn from the pipx environment.
State and the embedded vector store are written under paths you choose via environment variables:

```bash
export BEACON_STATE__DB_PATH="$HOME/.beacon/beacon.db"
export BEACON_QDRANT__PATH="$HOME/.beacon/qdrant"
mkdir -p "$HOME/.beacon"

pipx run --spec beacon-kb uvicorn beacon.server.app:create_app --factory --host 127.0.0.1 --port 8000
```

The server logs `Uvicorn running on http://127.0.0.1:8000` once it is ready.
In a second terminal, confirm it is healthy:

```bash
curl -sf http://127.0.0.1:8000/healthz
```

A `{"status":"ok"}` response means the server is up.

A dedicated `beacon serve` console command is planned; until it lands, the Uvicorn invocation above is the supported way to run the server.

## 3. Create a collection and attach a source

Point the folder connector at a directory of documents on your machine:

```bash
mkdir -p ~/mydocs
printf '# Widget guide\n\nTo configure the widget, open the settings panel and set the size.\n' > ~/mydocs/guide.md

curl -s -X POST http://127.0.0.1:8000/collections \
  -H 'content-type: application/json' \
  -d '{"name": "docs"}'

curl -s -X POST http://127.0.0.1:8000/collections/docs/sources \
  -H 'content-type: application/json' \
  -d "{\"connector_kind\": \"folder\", \"config\": {\"root\": \"$HOME/mydocs\", \"include_globs\": \"**/*.md\"}}"
```

You can attach several sources to one collection; they all sync into a single revision so one search spans every source.

## 4. Sync

Trigger a sync and poll the job to completion:

```bash
JOB=$(curl -s -X POST http://127.0.0.1:8000/collections/docs/sync | python -c 'import sys,json; print(json.load(sys.stdin)["job_id"])')
curl -s http://127.0.0.1:8000/jobs/$JOB
```

Wait for `"state": "succeeded"`.
The response also reports `sources_added`.

## 5. Search

Search returns cited evidence with zero LLM calls:

```bash
curl -s -X POST http://127.0.0.1:8000/search \
  -H 'content-type: application/json' \
  -d '{"collection": "docs", "query": "how do I configure the widget", "top_k": 5}'
```

Each evidence item carries a label (`S1`, `S2`, ...), the source URI, and a snippet.

## 6. Ask for a cited answer

The `/answer` endpoint needs an LLM.
With none configured, it declines rather than guessing.
Configure a model before asking; either a local Ollama model or a cloud provider works.

For a local model, install and run [Ollama](https://ollama.com/), pull a small instruction model, then restart the server with:

```bash
export BEACON_MODELS__LLM_MODEL="ollama/llama3.2"
export BEACON_MODELS__LLM_BASE_URL="http://127.0.0.1:11434"
```

For a cloud provider, export the provider key by name and set the model, for example:

```bash
export BEACON_MODELS__LLM_MODEL="gpt-4o-mini"
export OPENAI_API_KEY="$OPENAI_API_KEY"
```

Then ask:

```bash
curl -s -X POST http://127.0.0.1:8000/answer \
  -H 'content-type: application/json' \
  -d '{"collection": "docs", "query": "how do I configure the widget"}'
```

The response carries `answer_text`, `citations` (the evidence labels the answer relies on), and `abstained`.
When the evidence does not support an answer, `abstained` is `true` and no ungrounded text is returned.

## Secrets

Reference secrets by environment variable name only; never paste a key into a command that gets saved in shell history or a config file.
The examples above read `OPENAI_API_KEY` from the environment rather than embedding a literal key.

## PDF sources

The folder connector indexes Markdown, HTML, and DOCX with no extra setup.
PDF extraction uses a layout model that downloads weights on first use, so it is opt-in; enable it only where the model cache is reachable.
