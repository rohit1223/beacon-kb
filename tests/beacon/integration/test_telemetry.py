"""Integration tests for Task 06.2 telemetry: spans, structured logs, secrets.

Uses the OpenTelemetry SDK's in-memory span exporter so span emission is
asserted deterministically with zero network and zero exporter processes.
The global tracer provider can be installed only once per Python process, so
this module installs it lazily on first use and every test clears the shared
exporter before and after running.

Covers:
- The six sync-engine stage spans (parse, chunk, embed, stage_write,
  validate, promote) emitted by one staged sync.
- The answer span carrying model, token, and cost attributes.
- The stdlib-only structured JSON log formatter shape.
- The secrets audit: with every secret config field set, no secret value
  reaches any captured log record or any span attribute.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path

import opentelemetry.trace as otel_trace
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from pydantic import SecretStr
from tests.beacon.fakes import FakeConnector, SparseOnlyFakeEmbedder

from beacon.answer.generate import LlmResponse
from beacon.config import (
    BeaconSettings,
    ModelsSettings,
    QdrantSettings,
    ServerSettings,
    StateSettings,
)
from beacon.ingest.chunking import ChunkerConfig
from beacon.ingest.sync import SyncEngine
from beacon.server.app import create_app
from beacon.server.telemetry import JsonLogFormatter, configure_json_logging
from beacon.state.db import StateDB
from beacon.state.repo import CollectionRepo, SyncJobRepo
from beacon.storage.qdrant import QdrantStore

# ---------------------------------------------------------------------------
# In-memory exporter (installed once per process, cleared per test)
# ---------------------------------------------------------------------------

_EXPORTER = InMemorySpanExporter()
_PROVIDER_INSTALLED = False


@pytest.fixture()
def span_exporter() -> Generator[InMemorySpanExporter, None, None]:
    """Install the in-memory exporter on the global provider and clear it."""
    global _PROVIDER_INSTALLED
    if not _PROVIDER_INSTALLED:
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(_EXPORTER))
        otel_trace.set_tracer_provider(provider)
        _PROVIDER_INSTALLED = True
    _EXPORTER.clear()
    yield _EXPORTER
    _EXPORTER.clear()


# ---------------------------------------------------------------------------
# Fakes and helpers
# ---------------------------------------------------------------------------


@dataclass
class CountingLlmClient:
    """LLM client returning a canned cited answer with fixed token counts."""

    call_count: int = field(default=0, init=False)
    canned_text: str = field(default="Grounded answer [S1].")

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LlmResponse:
        self.call_count += 1
        return LlmResponse(text=self.canned_text, input_tokens=10, output_tokens=20)


_DOCS: dict[str, bytes] = {
    "fake://widgets.md": (
        b"# Widget configuration\n\n"
        b"To configure the widget, open the settings panel."
    ),
}


def _settings(tmp_path: Path) -> BeaconSettings:
    return BeaconSettings(
        state=StateSettings(db_path=str(tmp_path / "beacon.db")),
        qdrant=QdrantSettings(path=str(tmp_path / "qdrant")),
    )


def _build_corpus(settings: BeaconSettings, collection: str = "test-col") -> None:
    """Sync the fixture docs into *collection* so it reaches READY state."""
    db = StateDB(db_path=settings.state.db_path)
    store = QdrantStore(settings)
    try:
        CollectionRepo(db).create(name=collection)
        job_id = f"job-{collection}-1"
        SyncJobRepo(db).create(job_id=job_id, collection_name=collection)
        SyncEngine(
            store=store,
            db=db,
            embedder=SparseOnlyFakeEmbedder(),
            chunker_config=ChunkerConfig(),
            settings=settings,
        ).run_sync(
            collection_name=collection,
            connector=FakeConnector(_DOCS),
            job_id=job_id,
        )
    finally:
        db.close()
        store.close()


# ---------------------------------------------------------------------------
# Sync stage spans
# ---------------------------------------------------------------------------


class TestSyncStageSpans:
    def test_sync_emits_the_six_stage_spans(
        self, tmp_path: Path, span_exporter: InMemorySpanExporter
    ) -> None:
        settings = _settings(tmp_path)
        _build_corpus(settings)

        names = [span.name for span in span_exporter.get_finished_spans()]
        for stage in ("parse", "chunk", "embed", "stage_write", "validate", "promote"):
            assert f"beacon.{stage}" in names, (
                f"Expected a beacon.{stage} span from the sync engine; got {names!r}"
            )

    def test_stage_spans_carry_collection_attribute(
        self, tmp_path: Path, span_exporter: InMemorySpanExporter
    ) -> None:
        settings = _settings(tmp_path)
        _build_corpus(settings)

        for span in span_exporter.get_finished_spans():
            attrs = dict(span.attributes or {})
            assert attrs.get("beacon.collection") == "test-col"


# ---------------------------------------------------------------------------
# Answer span attributes
# ---------------------------------------------------------------------------


class TestAnswerSpanAttributes:
    def test_answer_span_carries_model_token_and_cost_attributes(
        self, tmp_path: Path, span_exporter: InMemorySpanExporter
    ) -> None:
        settings = _settings(tmp_path)
        _build_corpus(settings)
        span_exporter.clear()  # drop the sync spans; assert on the request only

        app = create_app(settings)
        with TestClient(app, raise_server_exceptions=False) as c:
            app.state.llm_client = CountingLlmClient()
            app.state.embedder = SparseOnlyFakeEmbedder()
            r = c.post(
                "/answer",
                json={"collection": "test-col", "query": "widget configuration"},
            )
        assert r.status_code == 200
        reported_cost = r.json()["diagnostics"]["cost_usd"]

        answer_spans = [
            span
            for span in span_exporter.get_finished_spans()
            if span.name == "beacon.answer_generation"
        ]
        assert len(answer_spans) == 1
        attrs = dict(answer_spans[0].attributes or {})
        # The default configured model is gpt-4o-mini (known to the price map),
        # so the fixed 10/20 token counts produce a positive deterministic cost.
        assert attrs["beacon.model"] == "gpt-4o-mini"
        assert attrs["beacon.input_tokens"] == 10
        assert attrs["beacon.output_tokens"] == 20
        assert attrs["beacon.abstained"] is False
        cost = attrs["beacon.cost_usd"]
        assert isinstance(cost, float)
        assert cost > 0.0
        assert cost == reported_cost


# ---------------------------------------------------------------------------
# Structured JSON logs
# ---------------------------------------------------------------------------


def _format(record: logging.LogRecord) -> dict[str, object]:
    """Format *record* with the JSON formatter and parse it back."""
    parsed = json.loads(JsonLogFormatter().format(record))
    assert isinstance(parsed, dict)
    return parsed


class TestJsonLogFormatter:
    def test_basic_record_shape(self) -> None:
        logger = logging.getLogger("beacon.test.telemetry")
        record = logger.makeRecord(
            logger.name, logging.INFO, __file__, 1, "hello %s", ("world",), None
        )
        payload = _format(record)
        assert payload["message"] == "hello world"
        assert payload["level"] == "INFO"
        assert payload["logger"] == "beacon.test.telemetry"
        assert isinstance(payload["timestamp"], str)
        assert "+00:00" in payload["timestamp"], "Timestamps must be UTC ISO 8601"

    def test_extra_fields_are_lifted_to_top_level(self) -> None:
        logger = logging.getLogger("beacon.test.telemetry")
        record = logger.makeRecord(
            logger.name,
            logging.INFO,
            __file__,
            1,
            "answer provider call completed",
            (),
            None,
            extra={"model": "gpt-4o-mini", "cost_usd": 0.001, "input_tokens": 10},
        )
        payload = _format(record)
        assert payload["model"] == "gpt-4o-mini"
        assert payload["cost_usd"] == 0.001
        assert payload["input_tokens"] == 10

    def test_exception_is_rendered_into_a_string_field(self) -> None:
        logger = logging.getLogger("beacon.test.telemetry")
        try:
            raise ValueError("boom")
        except ValueError:
            import sys

            record = logger.makeRecord(
                logger.name, logging.ERROR, __file__, 1, "failed", (), sys.exc_info()
            )
        payload = _format(record)
        exception = payload["exception"]
        assert isinstance(exception, str)
        assert "ValueError" in exception

    def test_non_json_native_extras_are_stringified(self) -> None:
        logger = logging.getLogger("beacon.test.telemetry")
        record = logger.makeRecord(
            logger.name,
            logging.INFO,
            __file__,
            1,
            "msg",
            (),
            None,
            extra={"path": Path("/tmp/x")},
        )
        payload = _format(record)
        assert payload["path"] == str(Path("/tmp/x"))

    def test_configure_json_logging_installs_and_is_idempotent(self) -> None:
        root = logging.getLogger()
        saved_level = root.level
        saved_handlers = list(root.handlers)
        saved_formatters = [handler.formatter for handler in saved_handlers]
        try:
            configure_json_logging(level=logging.WARNING)
            configure_json_logging(level=logging.WARNING)
            stream_handlers = [
                handler
                for handler in root.handlers
                if isinstance(handler, logging.StreamHandler)
            ]
            assert stream_handlers, "A stream handler must exist after configuration"
            assert all(
                isinstance(handler.formatter, JsonLogFormatter)
                for handler in stream_handlers
            )
            # Idempotent: no handler added beyond at most one initial install.
            assert len(root.handlers) <= len(saved_handlers) + 1
        finally:
            root.setLevel(saved_level)
            root.handlers[:] = saved_handlers
            for handler, formatter in zip(saved_handlers, saved_formatters, strict=True):
                handler.setFormatter(formatter)


# ---------------------------------------------------------------------------
# Secrets audit
# ---------------------------------------------------------------------------

_SERVER_KEY = "SRV-SECRET-93b1f0e2"
_QDRANT_KEY = "QDR-SECRET-6c7aa851"
_LLM_KEY = "LLM-SECRET-40dd2b17"
_ALL_SECRETS = (_SERVER_KEY, _QDRANT_KEY, _LLM_KEY)


class TestSecretsAudit:
    def test_no_secret_reaches_logs_or_span_attributes(
        self,
        tmp_path: Path,
        span_exporter: InMemorySpanExporter,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Drive the app with every secret field set; audit logs and spans.

        Every captured log record is rendered through the JSON formatter (the
        production log shape) and every finished span attribute is checked, so
        a secret leaking through any message, extra field, or attribute fails
        the audit.
        """
        settings = BeaconSettings(
            server=ServerSettings(api_key=SecretStr(_SERVER_KEY)),
            models=ModelsSettings(llm_api_key=SecretStr(_LLM_KEY)),
            state=StateSettings(db_path=str(tmp_path / "beacon.db")),
            qdrant=QdrantSettings(
                path=str(tmp_path / "qdrant"), api_key=SecretStr(_QDRANT_KEY)
            ),
        )
        caplog.set_level(logging.DEBUG)
        _build_corpus(settings)

        app = create_app(settings)
        headers = {"Authorization": f"Bearer {_SERVER_KEY}"}
        with TestClient(app, raise_server_exceptions=False) as c:
            app.state.llm_client = CountingLlmClient()
            app.state.embedder = SparseOnlyFakeEmbedder()
            assert c.get("/healthz", headers=headers).status_code == 200
            assert (
                c.post(
                    "/search",
                    json={"collection": "test-col", "query": "widget configuration"},
                    headers=headers,
                ).status_code
                == 200
            )
            assert (
                c.post(
                    "/answer",
                    json={"collection": "test-col", "query": "widget configuration"},
                    headers=headers,
                ).status_code
                == 200
            )
            # An unauthorized request exercises the auth-rejection logging path.
            assert c.post("/search", json={}).status_code in (401, 422)

        formatter = JsonLogFormatter()
        for record in caplog.records:
            rendered = formatter.format(record)
            for secret in _ALL_SECRETS:
                assert secret not in rendered, (
                    f"Secret leaked into log record from {record.name!r}"
                )

        for span in span_exporter.get_finished_spans():
            for key, value in dict(span.attributes or {}).items():
                for secret in _ALL_SECRETS:
                    assert secret not in str(value), (
                        f"Secret leaked into span {span.name!r} attribute {key!r}"
                    )

    def test_settings_repr_and_safe_dump_redact_all_secrets(self) -> None:
        settings = BeaconSettings(
            server=ServerSettings(api_key=SecretStr(_SERVER_KEY)),
            qdrant=QdrantSettings(api_key=SecretStr(_QDRANT_KEY)),
            models=ModelsSettings(llm_api_key=SecretStr(_LLM_KEY)),
        )
        rendered = repr(settings) + json.dumps(settings.safe_dump())
        for secret in _ALL_SECRETS:
            assert secret not in rendered
        assert "**REDACTED**" in rendered
