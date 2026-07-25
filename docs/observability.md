# Observability

Beacon instruments its pipelines with OpenTelemetry spans, structured JSON logs, and per-answer cost accounting.
All instrumentation is opt-in and degrades to zero-overhead no-ops: without an OTel SDK and exporter configured, spans cost one context-manager entry and nothing is exported.

## Span-stage taxonomy

Every pipeline stage is wrapped in `pipeline_span(stage, **attributes)` from `beacon.server.telemetry`, producing spans named `beacon.<stage>`.
Span attributes are prefixed with `beacon.` (e.g. `beacon.collection`).

### Request pipelines (`/search`, `/answer`)

| Span | Emitted by | Attributes |
|------|------------|------------|
| `beacon.retrieval` | both routes | `beacon.collection` |
| `beacon.evidence_assembly` | both routes (child of retrieval) | `beacon.collection` |
| `beacon.answer_generation` | `/answer` only | `beacon.collection`, `beacon.model`, `beacon.input_tokens`, `beacon.output_tokens`, `beacon.cost_usd`, `beacon.abstained` |

### Sync engine (ingestion)

One staged sync emits the six engine-stage spans below (per source where noted).

| Span | Wraps | Attributes |
|------|-------|------------|
| `beacon.parse` | document parsing (per source) | `beacon.collection`, `beacon.source_uri` |
| `beacon.chunk` | chunking (per source) | `beacon.collection`, `beacon.source_uri` |
| `beacon.embed` | embedding (per source) | `beacon.collection`, `beacon.source_uri` |
| `beacon.stage_write` | shadow-collection writes (per source, including carry-over copies) | `beacon.collection`, `beacon.source_uri` |
| `beacon.validate` | pre-promotion stage validation | `beacon.collection` |
| `beacon.promote` | the atomic alias flip | `beacon.collection` |

A fully unchanged sync short-circuits after planning and emits no engine-stage spans.

## Enabling trace export

Install the OTel SDK and an OTLP exporter alongside the server extras:

```bash
pip install opentelemetry-sdk opentelemetry-exporter-otlp
```

Configure the exporter through the standard OpenTelemetry environment variables; Beacon reads no exporter configuration of its own.

| Variable | Purpose |
|----------|---------|
| `OTEL_SERVICE_NAME` | Logical service name attached to all spans (e.g. `beacon`). |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | OTLP collector endpoint URL. |
| `OTEL_EXPORTER_OTLP_HEADERS` | Comma-separated `key=value` auth headers for the collector. |
| `OTEL_TRACES_EXPORTER` | Exporter selection (`otlp`, `console`, `none`). |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | `http/protobuf` or `grpc`. |

## Langfuse-compatible OTLP export

Langfuse accepts standard OTLP traces, so Beacon spans (including the cost and token attributes on `beacon.answer_generation`) can be shipped to it without any Langfuse SDK.
Set the endpoint and auth headers strictly by environment variable; never place key material in config files or code.

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT="https://cloud.langfuse.com/api/public/otel"
export OTEL_EXPORTER_OTLP_PROTOCOL="http/protobuf"
# Basic auth from your Langfuse public/secret key pair.
# Populate LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in the environment;
# their values are intentionally not shown here.
LANGFUSE_BASIC=$(printf '%s:%s' "$LANGFUSE_PUBLIC_KEY" "$LANGFUSE_SECRET_KEY" | base64)
export OTEL_EXPORTER_OTLP_HEADERS="Authorization=Basic ${LANGFUSE_BASIC}"
```

Self-hosted Langfuse uses the same variables with your own host in `OTEL_EXPORTER_OTLP_ENDPOINT`.

## Cost accounting

Every non-abstained answer records best-effort cost and token figures in `AnswerDiagnostics` (serialized in the `/answer` response under `diagnostics`):

| Field | Meaning |
|-------|---------|
| `input_tokens` | Prompt token count reported by the provider (0 if unreported). |
| `output_tokens` | Completion token count reported by the provider (0 if unreported). |
| `cost_usd` | Best-effort USD cost derived from the model name and token counts via LiteLLM's bundled price map. |

`cost_usd` is strictly best-effort: unknown models, a missing price-map entry, or any lookup failure yield `0.0` and never fail the answer.
Pre-abstained answers carry `0.0` (zero provider calls); post-abstained answers carry the real cost of the declined call.
The same figures are attached to the `beacon.answer_generation` span and emitted as a structured log record (`event=answer_generation`).

Set `LITELLM_LOCAL_MODEL_COST_MAP=True` to pin LiteLLM to its bundled price map instead of refreshing it from GitHub at import time (recommended for air-gapped deployments).

## Budget knobs

| Setting | Env var | Default | Effect |
|---------|---------|---------|--------|
| `retrieval.token_budget` | `BEACON_RETRIEVAL__TOKEN_BUDGET` | `8192` | Evidence-assembly token budget for search and answer retrieval. |
| `answer.max_input_tokens` | `BEACON_ANSWER__MAX_INPUT_TOKENS` | `0` (unlimited) | When set, an answer whose bundle packs more tokens than this raises a typed budget problem (HTTP 402) with zero provider calls. |
| `retrieval.rerank` | `BEACON_RETRIEVAL__RERANK` | `false` | Enable bounded cross-encoder reranking of the fused candidates (zero LLM calls). |

## Structured JSON logs

`beacon.server.telemetry.JsonLogFormatter` renders each record as one JSON object per line using only the stdlib.
The payload always carries `timestamp` (UTC ISO 8601), `level`, `logger`, and `message`; any `extra` fields on the logging call become top-level keys (e.g. `cost_usd`, `input_tokens`, `model`).
Call `configure_json_logging()` at process start to install the formatter on the root logger.

Secrets never reach logs or spans: config secrets use pydantic `SecretStr` (redacted in `repr` and `safe_dump()`), provider errors are translated to fixed secret-free messages, and the telemetry test suite audits captured records and span attributes against every configured secret value.
