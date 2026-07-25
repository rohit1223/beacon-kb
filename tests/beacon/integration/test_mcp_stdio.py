"""Integration tests for MCP stdio mode and the table-driven error mapping (Task 04.2).

Tests verify:
- Mapping totality: every ``BeaconErrorKind`` member has an explicit entry in
  ``KIND_TO_TOOL_ERROR_TITLE`` and translates to a ``kind=<kind>``-prefixed
  ToolError, so a future kind cannot silently fall through to a generic error.
- Error typing through the in-process client: readiness (unsynced collection),
  not-found (kb_sync_status on an unknown collection), and citation (LLM output
  citing a non-existent evidence label) all surface as ToolErrors carrying the
  mapped kind.
- Stdio transport: ``python -m beacon.server.mcp_stdio`` spawned as a REAL
  subprocess completes the MCP handshake and a ``kb_list_collections`` call
  through the fastmcp stdio client transport, fully offline against a temp
  data dir.
- Stdout purity: in a raw-pipe conversation every stdout line is a JSON-RPC
  protocol frame, all diagnostics arrive on stderr, and the process exits 0
  when stdin reaches EOF.

Every subprocess interaction has a hard timeout so a hung child can never
stall the suite.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from typing import Any

import pytest
from fastmcp.client import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.exceptions import ToolError
from tests.beacon.integration.test_mcp_tools import (
    _COLLECTION,
    CountingLlmClient,
    _build_ready_corpus,
    _make_mcp_context,
    _settings,
)

from beacon.errors import BeaconError, BeaconErrorKind
from beacon.server.mcp import KIND_TO_TOOL_ERROR_TITLE, create_mcp_server
from beacon.server.mcp import _beacon_error_to_tool_error as beacon_error_to_tool_error
from beacon.state.db import StateDB
from beacon.state.repo import CollectionRepo

# Hard ceiling for any single subprocess conversation. Generous because the
# child imports qdrant-client and pydantic from a cold start.
_SUBPROCESS_TIMEOUT_S = 120.0


# ---------------------------------------------------------------------------
# Mapping totality
# ---------------------------------------------------------------------------


class TestErrorMappingTotality:
    """Every BeaconErrorKind must have an explicit tool-error mapping."""

    def test_every_kind_has_a_mapping(self) -> None:
        """The table covers exactly the members of BeaconErrorKind.

        This test fails when a kind is added to the taxonomy without a
        corresponding entry in KIND_TO_TOOL_ERROR_TITLE, and when a stale
        entry survives a kind's removal.
        """
        assert set(KIND_TO_TOOL_ERROR_TITLE) == set(BeaconErrorKind), (
            "KIND_TO_TOOL_ERROR_TITLE must map every BeaconErrorKind member; "
            f"missing={set(BeaconErrorKind) - set(KIND_TO_TOOL_ERROR_TITLE)}, "
            f"stale={set(KIND_TO_TOOL_ERROR_TITLE) - set(BeaconErrorKind)}"
        )
        for kind, title in KIND_TO_TOOL_ERROR_TITLE.items():
            assert isinstance(title, str) and title, (
                f"Kind {kind.value!r} must map to a non-empty title, got {title!r}"
            )

    def test_every_kind_translates_with_kind_prefix(self) -> None:
        """Translation of each kind yields the kind=<kind>: prefix wire format."""
        for kind in BeaconErrorKind:
            err = BeaconError(f"synthetic {kind.value} failure")
            err.kind = kind
            tool_error = beacon_error_to_tool_error(err)
            msg = str(tool_error)
            assert msg.startswith(f"kind={kind.value}: "), (
                f"ToolError for kind {kind.value!r} must start with "
                f"'kind={kind.value}: ', got: {msg!r}"
            )
            assert f"synthetic {kind.value} failure" in msg, (
                f"ToolError must carry the original message, got: {msg!r}"
            )


# ---------------------------------------------------------------------------
# Taxonomy errors through the in-process client
# ---------------------------------------------------------------------------


async def _call_expecting_tool_error(
    mcp: Any, tool: str, args: dict[str, Any]
) -> str:
    """Call *tool* and return the ToolError message (fails if none raised)."""
    async with Client(mcp) as client:
        try:
            await client.call_tool(tool, args)
        except ToolError as exc:
            return str(exc)
    pytest.fail(f"Expected ToolError from {tool} with args {args}")


class TestTaxonomyErrorsReachClient:
    """readiness, not-found, and citation errors must carry the mapped kind."""

    def test_readiness_kind_reaches_client(self, tmp_path: Any) -> None:
        """kb_search on a registered but unsynced collection -> kind=readiness."""
        settings = _settings(tmp_path)
        db = StateDB(db_path=settings.state.db_path)
        try:
            CollectionRepo(db).create(name=_COLLECTION)
        finally:
            db.close()

        ctx, db2, store = _make_mcp_context(settings)
        try:
            mcp = create_mcp_server(ctx)
            msg = asyncio.run(
                _call_expecting_tool_error(
                    mcp, "kb_search", {"collection": _COLLECTION, "query": "widget"}
                )
            )
        finally:
            db2.close()
            store.close()

        assert "kind=readiness" in msg, f"Expected kind=readiness in: {msg!r}"

    def test_not_found_kind_for_unknown_collection_sync_status(
        self, tmp_path: Any
    ) -> None:
        """kb_sync_status on an unknown collection -> ToolError kind=not-found."""
        settings = _settings(tmp_path)
        _build_ready_corpus(settings)

        ctx, db, store = _make_mcp_context(settings)
        try:
            mcp = create_mcp_server(ctx)
            msg = asyncio.run(
                _call_expecting_tool_error(
                    mcp, "kb_sync_status", {"collection": "no-such-collection"}
                )
            )
        finally:
            db.close()
            store.close()

        assert "kind=not-found" in msg, f"Expected kind=not-found in: {msg!r}"
        assert "no-such-collection" in msg, (
            f"Not-found error should name the missing collection: {msg!r}"
        )

    def test_citation_kind_reaches_client(self, tmp_path: Any) -> None:
        """An LLM answer citing a non-existent label -> ToolError kind=citation."""
        settings = _settings(tmp_path)
        _build_ready_corpus(settings)

        # The corpus has a single small document, so label [S99] can never
        # exist in the canonical bundle and citation validation must fail.
        bad_citer = CountingLlmClient(canned_text="According to the docs [S99].")
        ctx, db, store = _make_mcp_context(settings, llm_client=bad_citer)
        try:
            mcp = create_mcp_server(ctx)
            msg = asyncio.run(
                _call_expecting_tool_error(
                    mcp,
                    "kb_answer",
                    {"collection": _COLLECTION, "query": "widget configuration"},
                )
            )
        finally:
            db.close()
            store.close()

        assert "kind=citation" in msg, f"Expected kind=citation in: {msg!r}"


# ---------------------------------------------------------------------------
# Stdio subprocess: handshake and kb_list_collections via the client transport
# ---------------------------------------------------------------------------


def _stdio_env(tmp_path: Any) -> dict[str, str]:
    """Subprocess environment pointing Beacon at an isolated temp data dir."""
    return {
        **os.environ,
        "BEACON_STATE__DB_PATH": str(tmp_path / "stdio" / "beacon.db"),
        "BEACON_QDRANT__PATH": str(tmp_path / "stdio" / "qdrant"),
    }


def _register_collection(env: dict[str, str], name: str) -> None:
    """Register *name* in the temp state DB the stdio subprocess will open."""
    db_path = env["BEACON_STATE__DB_PATH"]
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    db = StateDB(db_path=db_path)
    try:
        CollectionRepo(db).create(name=name)
    finally:
        db.close()


class TestStdioSubprocess:
    """The real subprocess must serve MCP over stdio, fully offline."""

    def test_handshake_and_list_collections_over_stdio(self, tmp_path: Any) -> None:
        """Spawn the venv interpreter, complete the handshake, call a tool."""
        env = _stdio_env(tmp_path)
        _register_collection(env, "stdio-col")

        transport = StdioTransport(
            command=sys.executable,
            args=["-m", "beacon.server.mcp_stdio"],
            env=env,
            keep_alive=False,
        )

        async def _conversation() -> tuple[list[str], Any]:
            async with Client(
                transport,
                timeout=_SUBPROCESS_TIMEOUT_S,
                init_timeout=_SUBPROCESS_TIMEOUT_S,
            ) as client:
                tools = await client.list_tools()
                result = await client.call_tool("kb_list_collections", {})
                return [t.name for t in tools], result.data

        async def _with_deadline() -> tuple[list[str], Any]:
            # Hard timeout: a hung child must fail the test, not stall the suite.
            return await asyncio.wait_for(
                _conversation(), timeout=_SUBPROCESS_TIMEOUT_S
            )

        tool_names, data = asyncio.run(_with_deadline())

        assert sorted(tool_names) == sorted([
            "kb_search",
            "kb_answer",
            "kb_sync_status",
            "kb_list_collections",
        ]), f"Unexpected tool list over stdio: {tool_names}"

        assert isinstance(data, list) and len(data) == 1, (
            f"Expected exactly one collection over stdio, got: {data!r}"
        )
        assert data[0]["name"] == "stdio-col"
        assert data[0]["corpus_state"] == "empty", (
            f"Unsynced collection must report corpus_state=empty: {data[0]!r}"
        )


# ---------------------------------------------------------------------------
# Stdout purity: protocol frames only; diagnostics on stderr; exit 0 on EOF
# ---------------------------------------------------------------------------


class TestStdioStdoutPurity:
    """Stdout must carry only JSON-RPC frames; logs must land on stderr."""

    def test_stdout_frames_only_stderr_logs_exit_zero(self, tmp_path: Any) -> None:
        """Drive a raw-pipe handshake and inspect both captured streams."""
        env = _stdio_env(tmp_path)
        _register_collection(env, "purity-col")

        initialize = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "purity-test", "version": "0"},
            },
        }
        initialized = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        stdin_payload = (
            json.dumps(initialize) + "\n" + json.dumps(initialized) + "\n"
        )

        proc = subprocess.Popen(
            [sys.executable, "-m", "beacon.server.mcp_stdio"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
        )
        try:
            stdout, stderr = proc.communicate(
                stdin_payload, timeout=_SUBPROCESS_TIMEOUT_S
            )
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            pytest.fail(
                f"stdio server did not exit within {_SUBPROCESS_TIMEOUT_S}s of EOF"
            )

        assert proc.returncode == 0, (
            f"Expected exit 0 after clean EOF teardown, got {proc.returncode}; "
            f"stderr tail: {stderr[-2000:]!r}"
        )

        # Stdout: at least the initialize response, and nothing but frames.
        stdout_lines = [line for line in stdout.splitlines() if line.strip()]
        assert stdout_lines, "Expected the initialize response on stdout"
        for line in stdout_lines:
            try:
                frame = json.loads(line)
            except json.JSONDecodeError:
                pytest.fail(f"Non-protocol bytes on stdout: {line!r}")
            assert isinstance(frame, dict) and frame.get("jsonrpc") == "2.0", (
                f"Stdout line is not a JSON-RPC frame: {line!r}"
            )
        init_response = json.loads(stdout_lines[0])
        assert init_response.get("id") == 1, (
            f"First frame must answer the initialize request: {stdout_lines[0]!r}"
        )

        # Stderr: diagnostics arrive here, never on stdout.
        assert "Beacon MCP stdio server starting" in stderr, (
            f"Startup log line must go to stderr; stderr tail: {stderr[-2000:]!r}"
        )
        assert "Beacon MCP stdio server starting" not in stdout
