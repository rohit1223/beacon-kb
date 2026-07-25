"""OpenTelemetry hooks for the Beacon HTTP layer (Tasks 01.4, 06.2).

The transport-free telemetry primitives (``get_tracer``, ``pipeline_span``,
``set_span_attributes``, ``JsonLogFormatter``, ``configure_json_logging``)
live in ``beacon.telemetry`` so non-HTTP modules (the sync engine, the
retrieval pipeline, the MCP layer, the agentic loop) can emit spans without
importing the server package.  This module re-exports them for the routes and
adds the single FastAPI-specific hook, ``instrument_app``.

Design rules:
- Importing this module requires FastAPI only lazily (type-checking only);
  no OTel exporter package is required at import time.
- ``instrument_app()`` installs FastAPI/ASGI middleware when an OTel SDK
  exporter is configured; it is a no-op otherwise.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from beacon.config import BeaconSettings
from beacon.telemetry import (
    JsonLogFormatter,
    configure_json_logging,
    get_tracer,
    pipeline_span,
    set_span_attributes,
)

if TYPE_CHECKING:
    from fastapi import FastAPI

__all__ = [
    "JsonLogFormatter",
    "configure_json_logging",
    "get_tracer",
    "instrument_app",
    "pipeline_span",
    "set_span_attributes",
]

logger = logging.getLogger(__name__)

# Flag indicating whether the OpenTelemetry API is importable in this process.
# Kept at module level (re-evaluated on reload) so tests can block the OTel
# import and assert that instrumentation degrades to a no-op.
_OTEL_AVAILABLE = False
try:
    import opentelemetry.trace  # noqa: F401

    _OTEL_AVAILABLE = True
except ImportError:
    # OpenTelemetry API not installed; instrument_app becomes a no-op.
    pass


def instrument_app(app: FastAPI, *, settings: BeaconSettings | None = None) -> None:
    """Install OTel FastAPI instrumentation if the SDK exporter is configured.

    This function is intentionally a no-op when the
    ``opentelemetry-instrumentation-fastapi`` package is absent or when the
    OpenTelemetry SDK is not installed.  Operators who want traces must install
    the required packages and configure an exporter via the standard OTel
    environment variables (``OTEL_EXPORTER_OTLP_ENDPOINT`` etc.).

    Args:
        app: The FastAPI application instance.
        settings: Optional BeaconSettings (reserved for future use).
    """
    if not _OTEL_AVAILABLE:
        # OpenTelemetry API not available; instrumentation is a no-op.
        return
    import opentelemetry.trace as otel_trace_mod

    try:
        # Guard imports: these packages are optional.
        import importlib

        fastapi_instrumentor_mod = importlib.import_module(
            "opentelemetry.instrumentation.fastapi"
        )
        otel_sdk_trace_mod = importlib.import_module("opentelemetry.sdk.trace")

        fastapi_instrumentor_cls = fastapi_instrumentor_mod.FastAPIInstrumentor
        tracer_provider_cls = otel_sdk_trace_mod.TracerProvider
        provider = otel_trace_mod.get_tracer_provider()

        # Only instrument if the provider is a real SDK provider (not the no-op
        # global default).  This avoids double-instrumentation in tests.
        if isinstance(provider, tracer_provider_cls):
            fastapi_instrumentor_cls.instrument_app(app)
    except (ImportError, ModuleNotFoundError):
        # OTel SDK or FastAPI instrumentor not installed - silently skip.
        pass
    except Exception as exc:
        # Log but never raise: telemetry must never break the server.
        logger.debug("OTel instrumentation skipped: %s", exc)
