"""Offline integration journey for the Beacon Typer CLI (Task 04.3).

These tests walk the local-first CLI end to end with ZERO servers running:
``sync`` -> ``search`` -> ``ask`` against embedded Qdrant, a deterministic fake
embedder, and a counting fake LLM injected through the documented
``llm_client_factory`` seam.  They assert the stable exit-code policy (0 for
success including abstention, 1 for a typed ``BeaconError``, 2 for usage
errors), the ``--json`` output shape, humane error rendering, and the cost
contracts (search 0 LLM calls, ask exactly 1).

Environment wiring
------------------
The CLI reads configuration from ``BEACON_``-prefixed environment variables, so
each test points ``BEACON_STATE__DB_PATH`` and ``BEACON_QDRANT__PATH`` at a
``tmp_path`` and the CLI's own ``BeaconSettings()`` picks them up - the same
resource wiring an operator gets, no app-state injection.  The dense fake
embedder is supplied by monkeypatching ``beacon.cli._build_embedder`` so sync
and search share identical vectors; the answer provider is supplied through the
``llm_client_factory`` seam.

Remote mode
-----------
The ``--url`` test drives the real REST surface through an ``httpx.MockTransport``
mounted over the in-process app via ``ASGITransport`` semantics - no socket is
opened and no network call is made.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.beacon.fakes import FakeEmbedder
from typer.testing import CliRunner

import beacon.cli as cli
from beacon.answer.abstention import ABSTAIN_SENTINEL
from beacon.answer.generate import LlmResponse
from beacon.config import BeaconSettings, QdrantSettings, StateSettings
from beacon.state.db import StateDB
from beacon.state.repo import CollectionRepo, SourceRepo

runner = CliRunner()


# ---------------------------------------------------------------------------
# Fakes and helpers
# ---------------------------------------------------------------------------


@dataclass
class CountingLlmClient:
    """LLM client that counts calls and returns a canned response.

    Mirrors the fake used by the REST search/answer suite so the CLI cost
    contracts are measured against the same instrument.
    """

    call_count: int = field(default=0, init=False)
    canned_text: str = field(default="The widget settings are in S1 [S1].")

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


def _env_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> BeaconSettings:
    """Point the CLI's ``BeaconSettings()`` at ``tmp_path`` via env vars.

    Returns a matching settings object for the test's own seeding code.
    """
    db_path = str(tmp_path / "beacon.db")
    qdrant_path = str(tmp_path / "qdrant")
    monkeypatch.setenv("BEACON_STATE__DB_PATH", db_path)
    monkeypatch.setenv("BEACON_QDRANT__PATH", qdrant_path)
    return BeaconSettings(
        state=StateSettings(db_path=db_path),
        qdrant=QdrantSettings(path=qdrant_path),
    )


def _seed_folder_collection(
    settings: BeaconSettings,
    tmp_path: Path,
    collection: str = "docs",
) -> Path:
    """Create a collection with a folder connector-definition over a temp dir.

    Writes one real Markdown file into a source directory and registers a
    connector-definition source row exactly as ``POST /collections/{name}/sources``
    would, so ``beacon sync`` resolves it through the shared resolver and runs
    the real folder connector.

    Returns:
        The source directory path.
    """
    source_dir = tmp_path / "corpus"
    source_dir.mkdir()
    (source_dir / "widgets.md").write_text(
        "# Widget configuration\n\n"
        "To configure the widget, open the settings panel and adjust the knobs.\n",
        encoding="utf-8",
    )

    db = StateDB(db_path=settings.state.db_path)
    try:
        CollectionRepo(db).create(name=collection)
        SourceRepo(db).upsert(
            collection_name=collection,
            canonical_uri="folder://definition",
            connector_kind="folder",
            config_json=json.dumps({"root": str(source_dir), "include_globs": "**/*.md"}),
            is_connector_definition=True,
        )
    finally:
        db.close()
    return source_dir


def _patch_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the in-process CLI to use the deterministic dense fake embedder."""
    monkeypatch.setattr(cli, "_build_embedder", lambda settings: FakeEmbedder(dimension=8))


# ---------------------------------------------------------------------------
# Offline journey: sync -> search -> ask
# ---------------------------------------------------------------------------


class TestOfflineJourney:
    """Walk sync, search, and ask fully offline with fakes."""

    def test_sync_search_ask_journey(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = _env_settings(tmp_path, monkeypatch)
        _seed_folder_collection(settings, tmp_path)
        _patch_embedder(monkeypatch)

        # 1. sync (in-process folder connector).
        sync_res = runner.invoke(cli.app, ["sync", "docs"])
        assert sync_res.exit_code == 0, sync_res.output
        assert "Sync complete" in sync_res.output
        assert "added:      1" in sync_res.output

        # 2. search: zero LLM calls, labeled evidence rendered.
        counting = CountingLlmClient()
        monkeypatch.setattr(cli, "llm_client_factory", lambda: counting)
        search_res = runner.invoke(cli.app, ["search", "docs", "widget configuration"])
        assert search_res.exit_code == 0, search_res.output
        assert "[S1]" in search_res.output
        assert "widgets.md" in search_res.output
        assert counting.call_count == 0, "search must perform zero LLM calls"

        # 3. ask: exactly one LLM call, cited answer rendered.
        ask_res = runner.invoke(cli.app, ["ask", "docs", "widget configuration"])
        assert ask_res.exit_code == 0, ask_res.output
        assert "widget settings" in ask_res.output
        assert "[S1]" in ask_res.output
        assert counting.call_count == 1, "ask must perform exactly one LLM call"


# ---------------------------------------------------------------------------
# JSON mode
# ---------------------------------------------------------------------------


class TestJsonMode:
    """--json emits parseable bundles that round-trip the schemas."""

    def test_search_json_round_trips_bundle(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from beacon.models import EvidenceBundle

        settings = _env_settings(tmp_path, monkeypatch)
        _seed_folder_collection(settings, tmp_path)
        _patch_embedder(monkeypatch)
        runner.invoke(cli.app, ["sync", "docs"])

        res = runner.invoke(cli.app, ["search", "docs", "widget configuration", "--json"])
        assert res.exit_code == 0, res.output
        bundle = EvidenceBundle.model_validate_json(res.stdout)
        assert bundle.evidence
        assert bundle.evidence[0].label == "S1"

    def test_ask_json_round_trips_answer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from beacon.models import AnswerResult

        settings = _env_settings(tmp_path, monkeypatch)
        _seed_folder_collection(settings, tmp_path)
        _patch_embedder(monkeypatch)
        runner.invoke(cli.app, ["sync", "docs"])

        monkeypatch.setattr(cli, "llm_client_factory", lambda: CountingLlmClient())
        res = runner.invoke(cli.app, ["ask", "docs", "widget configuration", "--json"])
        assert res.exit_code == 0, res.output
        result = AnswerResult.model_validate_json(res.stdout)
        assert result.abstained is False
        assert result.answer_text


# ---------------------------------------------------------------------------
# Abstention exits 0
# ---------------------------------------------------------------------------


class TestAbstention:
    """Abstention is a correct outcome: reason rendered, exit code 0."""

    def test_ask_abstains_exit_zero(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = _env_settings(tmp_path, monkeypatch)
        _seed_folder_collection(settings, tmp_path)
        _patch_embedder(monkeypatch)
        runner.invoke(cli.app, ["sync", "docs"])

        # A model that returns the ABSTAIN sentinel triggers post-abstention.
        abstaining = CountingLlmClient(canned_text=ABSTAIN_SENTINEL)
        monkeypatch.setattr(cli, "llm_client_factory", lambda: abstaining)
        res = runner.invoke(cli.app, ["ask", "docs", "widget configuration"])
        assert res.exit_code == 0, res.output
        assert "Abstained" in res.output
        assert "post_abstention" in res.output
        assert abstaining.call_count == 1

    def test_ask_pre_abstention_zero_calls(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A high score threshold forces pre-abstention with zero LLM calls, exit 0."""
        settings = _env_settings(tmp_path, monkeypatch)
        _seed_folder_collection(settings, tmp_path)
        _patch_embedder(monkeypatch)
        runner.invoke(cli.app, ["sync", "docs"])

        # A score threshold above any normalized fused score means every HIT
        # falls below it, so the pre-abstention gate fires deterministically
        # without any LLM call. abstain_when_uncertain defaults to True.
        monkeypatch.setenv("BEACON_RETRIEVAL__SCORE_THRESHOLD", "2.0")
        counting = CountingLlmClient()
        monkeypatch.setattr(cli, "llm_client_factory", lambda: counting)
        res = runner.invoke(cli.app, ["ask", "docs", "widget configuration"])
        assert res.exit_code == 0, res.output
        assert "Abstained" in res.output
        assert "pre_abstention" in res.output
        assert counting.call_count == 0, "pre-abstention must perform zero LLM calls"


# ---------------------------------------------------------------------------
# Error rendering and exit codes
# ---------------------------------------------------------------------------


class TestErrorRendering:
    """Typed errors exit 1 and render kind + detail + fix hint; usage exits 2."""

    def test_unknown_collection_search_exits_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _env_settings(tmp_path, monkeypatch)
        _patch_embedder(monkeypatch)
        # No collection created -> ReadinessError (no live revision).
        res = runner.invoke(cli.app, ["search", "ghost", "anything"])
        assert res.exit_code == 1, res.output
        assert "Error [readiness]" in res.output
        assert "fix:" in res.output

    def test_unknown_collection_sync_exits_one_not_found(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _env_settings(tmp_path, monkeypatch)
        _patch_embedder(monkeypatch)
        res = runner.invoke(cli.app, ["sync", "ghost"])
        assert res.exit_code == 1, res.output
        assert "Error [not-found]" in res.output
        assert "fix:" in res.output

    def test_usage_error_exits_two(self) -> None:
        # Missing the required QUERY argument -> Click usage error, exit 2.
        res = runner.invoke(cli.app, ["search", "docs"])
        assert res.exit_code == 2

    def test_json_error_shape(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _env_settings(tmp_path, monkeypatch)
        _patch_embedder(monkeypatch)
        res = runner.invoke(cli.app, ["search", "ghost", "anything", "--json"])
        assert res.exit_code == 1
        payload = json.loads(res.stderr)
        assert payload["kind"] == "readiness"
        assert "detail" in payload
        assert "fix" in payload


# ---------------------------------------------------------------------------
# Remote mode (--url) over an httpx stub transport
# ---------------------------------------------------------------------------


class TestRemoteMode:
    """--url speaks the documented REST surface; problem+json renders identically."""

    def test_remote_search_renders_bundle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["method"] = request.method
            body = {
                "evidence": [
                    {
                        "chunk_id": "a" * 64,
                        "label": "S1",
                        "role": "hit",
                        "score": 0.5,
                        "snippet": {
                            "text": "remote snippet",
                            "source_uri": "file:///remote.md",
                            "title": "remote",
                            "heading_path": [],
                            "locator": "",
                            "chunk_id": "a" * 64,
                            "char_start": 0,
                            "char_end": 14,
                        },
                        "text": "remote snippet",
                    }
                ],
                "recap": {
                    "requested": 1,
                    "packed": 1,
                    "skipped": 0,
                    "tokens_packed": 3,
                    "token_budget": 8192,
                },
            }
            return httpx.Response(200, json=body)

        transport = httpx.MockTransport(handler)
        _install_stub_transport(monkeypatch, transport)

        res = runner.invoke(
            cli.app, ["search", "docs", "widget", "--url", "http://remote:8000"]
        )
        assert res.exit_code == 0, res.output
        assert captured["method"] == "POST"
        assert captured["url"] == "http://remote:8000/search"
        assert "[S1]" in res.output
        assert "file:///remote.md" in res.output

    def test_remote_problem_renders_like_local(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            body = {
                "type": "https://beacon.example/errors/readiness",
                "title": "Service Not Ready",
                "status": 503,
                "detail": "Collection 'docs' is not ready.",
                "kind": "readiness",
                "instance": "/search",
            }
            return httpx.Response(
                503, json=body, headers={"Content-Type": "application/problem+json"}
            )

        transport = httpx.MockTransport(handler)
        _install_stub_transport(monkeypatch, transport)

        res = runner.invoke(
            cli.app, ["search", "docs", "widget", "--url", "http://remote:8000"]
        )
        assert res.exit_code == 1, res.output
        # Rendered through the SAME helper as a local ReadinessError.
        assert "Error [readiness]" in res.output
        assert "Collection 'docs' is not ready." in res.output
        assert "fix:" in res.output


def _install_stub_transport(
    monkeypatch: pytest.MonkeyPatch, transport: httpx.MockTransport
) -> None:
    """Force every ``httpx.Client`` in the CLI to use the stub transport.

    The CLI constructs its own ``httpx.Client(base_url=...)``; wrapping the
    constructor injects the mock transport so no socket is ever opened.
    """
    real_client = httpx.Client

    def factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    # The CLI imports the httpx module object, so patching httpx.Client here is
    # seen by ``cli`` too - both reference the same module.
    monkeypatch.setattr(httpx, "Client", factory)
