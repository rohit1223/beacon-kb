"""Transport-free telemetry primitives: spans and structured logging.

Provides tracer acquisition, span helpers for pipeline stages, span-attribute
helpers, and a stdlib-only structured JSON log formatter (Tasks 01.4, 06.2).
All imports of the OTel SDK are guarded: when the SDK is not installed or
no exporter is configured the module falls back to the OTel no-op API,
producing zero overhead and zero warnings.

This module lives OUTSIDE the server package so transport-free modules (the
sync engine, the retrieval pipeline, Epic 04's MCP layer, Epic 05's agentic
loop) can emit spans without importing FastAPI or triggering the server
package's app-factory import graph.  ``beacon.server.telemetry`` re-exports
everything here for the HTTP layer, alongside the FastAPI-specific
``instrument_app``.

Design rules:
- ``get_tracer()`` always returns a usable tracer (no-op or real).
- ``pipeline_span()`` is a context manager that wraps a pipeline stage.
- ``set_span_attributes()`` attaches typed attributes to a span, never raising.
- ``JsonLogFormatter`` / ``configure_json_logging()`` emit one JSON object per
  log record using only the stdlib ``logging`` and ``json`` modules.
- No OTel exporter package is required at import time.

Importing this module performs no side effects.
"""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

__all__ = [
    "JsonLogFormatter",
    "configure_json_logging",
    "get_tracer",
    "pipeline_span",
    "set_span_attributes",
]

logger = logging.getLogger(__name__)


class _NoOpSpan:
    """A no-op span that does nothing but satisfies the OTel Span interface."""

    def set_attribute(self, key: str, value: Any) -> None:  # noqa: ANN401
        """No-op set_attribute."""

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        """No-op set_attributes."""

    def add_event(
        self, name: str, attributes: dict[str, Any] | None = None, timestamp: int | None = None
    ) -> None:
        """No-op add_event."""

    def add_link(self, context: Any, attributes: dict[str, Any] | None = None) -> None:  # noqa: ANN401
        """No-op add_link."""

    def set_status(self, status: Any) -> None:  # noqa: ANN401
        """No-op set_status."""

    def update_name(self, name: str) -> None:
        """No-op update_name."""

    def __enter__(self) -> _NoOpSpan:
        """Context manager entry."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:  # noqa: ANN401
        """Context manager exit (no-op)."""


class _NoOpTracer:
    """A no-op tracer that does nothing but satisfies the OTel Tracer interface."""

    def start_span(self, name: str, **kwargs: Any) -> _NoOpSpan:  # noqa: ANN401
        """Return a no-op span."""
        return _NoOpSpan()

    def start_as_current_span(self, name: str, **kwargs: Any) -> _NoOpSpan:  # noqa: ANN401
        """Return a no-op span as the current span."""
        return _NoOpSpan()


# Tracer name for all Beacon server spans.
_TRACER_NAME = "beacon.server"

# Flag indicating whether the OpenTelemetry SDK is available.
# When False, all instrumentation functions become no-ops.
_OTEL_AVAILABLE = False
_otel_trace: Any = None

try:
    import opentelemetry.trace as otel_trace_mod

    _otel_trace = otel_trace_mod
    _OTEL_AVAILABLE = True
except ImportError:
    # OpenTelemetry SDK not installed; fall back to no-op behavior.
    pass


def get_tracer(name: str = _TRACER_NAME) -> Any:  # noqa: ANN401
    """Return an OpenTelemetry tracer for the given *name*.

    Returns the global no-op tracer if no OTel SDK is configured.
    The returned object is always usable as a tracer (supports
    ``start_as_current_span`` and ``start_span``).

    Args:
        name: Instrumentation scope name (usually the module name).

    Returns:
        An ``opentelemetry.trace.Tracer`` instance (or no-op equivalent).
    """
    if _OTEL_AVAILABLE and _otel_trace is not None:
        return _otel_trace.get_tracer(name)
    # Fall back to global no-op tracer when SDK is not installed.
    try:
        import opentelemetry.trace

        return opentelemetry.trace.get_tracer(name)
    except ImportError:
        # Should not reach here, but provide a safe fallback.
        return _NoOpTracer()


@contextmanager
def pipeline_span(
    stage: str,
    **attributes: str,
) -> Generator[Any, None, None]:
    """Context manager that wraps a pipeline stage in an OTel span.

    The span is a child of the current active span (if any).  When no OTel
    exporter is configured the span is a no-op; there is zero overhead beyond
    the context-manager entry/exit.

    Args:
        stage: Human-readable stage name (e.g. ``"ingestion"``, ``"retrieval"``).
        **attributes: Additional span string attributes (e.g. ``collection="docs"``).

    Yields:
        The active span (real or no-op).
    """
    tracer = get_tracer(_TRACER_NAME)
    with tracer.start_as_current_span(f"beacon.{stage}") as span:
        for key, value in attributes.items():
            with contextlib.suppress(Exception):
                span.set_attribute(f"beacon.{key}", value)
        yield span


def set_span_attributes(
    span: Any,  # noqa: ANN401 - accepts real OTel spans and no-op fallbacks
    **attributes: str | int | float | bool,
) -> None:
    """Attach ``beacon.``-prefixed attributes to *span*, never raising.

    Companion to ``pipeline_span``: the span yielded by the context manager
    (real or no-op) can be enriched mid-stage with typed attribute values
    (e.g. model name, token counts, cost).  Keys are prefixed with
    ``beacon.`` for a consistent attribute namespace; failures are swallowed
    because telemetry must never break a request.

    Args:
        span: The active span (real OTel span or no-op fallback).
        **attributes: Attribute values (str, int, float, or bool).
    """
    for key, value in attributes.items():
        with contextlib.suppress(Exception):
            span.set_attribute(f"beacon.{key}", value)


# ---------------------------------------------------------------------------
# Structured JSON logging (stdlib only)
# ---------------------------------------------------------------------------

# Attribute names present on every stdlib LogRecord; anything else on the
# record is a caller-supplied ``extra`` field and is lifted into the JSON
# payload.  Computed at import time from a throwaway record so the set stays
# in sync with the running Python version (e.g. ``taskName`` on 3.12+).
_LOG_RECORD_BUILTIN_FIELDS = frozenset(
    vars(logging.LogRecord("", 0, "", 0, "", (), None)).keys()
) | {"message", "asctime"}


class JsonLogFormatter(logging.Formatter):
    """Format each log record as one JSON object per line (stdlib only).

    The payload always carries ``timestamp`` (UTC ISO 8601), ``level``,
    ``logger``, and ``message``; any ``extra`` fields passed to the logging
    call are lifted to top-level keys so log aggregators can index them
    (e.g. ``cost_usd``, ``input_tokens``).  Exception info is rendered into
    an ``exception`` string field.  Values that are not JSON-native are
    stringified rather than raising, so logging never fails.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Serialize *record* to a single-line JSON string."""
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key in _LOG_RECORD_BUILTIN_FIELDS or key in payload:
                continue
            if isinstance(value, str | int | float | bool) or value is None:
                payload[key] = value
            else:
                payload[key] = str(value)
        if record.exc_info and record.exc_info[1] is not None:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_json_logging(level: int = logging.INFO) -> None:
    """Install the JSON formatter on the root logger (idempotent).

    Replaces the formatter on existing root stream handlers, or adds one
    stream handler when none exist, so every record from every module is
    emitted as structured JSON.  Safe to call more than once.

    Args:
        level: Root logger level (default ``logging.INFO``).
    """
    root = logging.getLogger()
    root.setLevel(level)
    formatter = JsonLogFormatter()
    stream_handlers = [
        handler for handler in root.handlers if isinstance(handler, logging.StreamHandler)
    ]
    if not stream_handlers:
        handler = logging.StreamHandler()
        root.addHandler(handler)
        stream_handlers = [handler]
    for handler in stream_handlers:
        handler.setFormatter(formatter)
