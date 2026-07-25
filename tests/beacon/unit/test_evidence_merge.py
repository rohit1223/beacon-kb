"""Unit tests for cross-step hit-pool merge (Task 05.2).

Coverage:
- Dedupe by hex chunk id keeps the single highest-scoring occurrence.
- The merged bundle has no duplicate chunk ids.
- Merged labels are gap-free ``S1..Sn`` (delegated to ``assemble_evidence``).
- The merged bundle respects the token budget (oversized hits are skipped).
- An empty pool yields a bundle with no HIT evidence (so ``run_answer`` pre-abstains).
- ``serialize_hit_evidence`` round-trips the fields the merge needs.
- ``hit_evidence_only`` drops context spans.

All functions are pure; no store, DB, or LLM is exercised (the fetch_chunk seam
is a fake returning ``None`` so no neighbour expansion occurs).
"""

from __future__ import annotations

from typing import Any

from beacon.investigate.evidence_merge import (
    dedupe_hits_by_chunk_id,
    hit_evidence_only,
    merge_hit_pool,
    serialize_hit_evidence,
)
from beacon.models import (
    BudgetRecap,
    Evidence,
    EvidenceBundle,
    EvidenceRole,
    Snippet,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _no_neighbors(_hex_chunk_id: str) -> dict[str, Any] | None:
    """A fetch_chunk seam that resolves no neighbours."""
    return None


def _snippet(text: str, *, chunk_id: str) -> Snippet:
    return Snippet(
        text=text,
        source_uri=f"file://{chunk_id}",
        title="Doc",
        heading_path=["Doc"],
        locator="Doc",
        chunk_id=chunk_id,
        char_start=0,
        char_end=len(text),
    )


def _hit_evidence(chunk_id: str, *, score: float, text: str) -> Evidence:
    return Evidence(
        chunk_id=chunk_id,
        label="S?",  # label is reassigned by assemble_evidence
        role=EvidenceRole.HIT,
        score=score,
        context_of=None,
        snippet=_snippet(text, chunk_id=chunk_id),
        text=text,
    )


def _serialized(chunk_id: str, *, score: float, text: str) -> dict[str, Any]:
    return serialize_hit_evidence(_hit_evidence(chunk_id, score=score, text=text))


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


class TestSerializeHitEvidence:
    def test_round_trips_fields(self) -> None:
        ev = _hit_evidence("a" * 64, score=0.7, text="widget config")
        d = serialize_hit_evidence(ev)
        assert d["chunk_id"] == "a" * 64
        assert d["score"] == 0.7
        assert d["text"] == "widget config"
        assert d["source_uri"] == f"file://{'a' * 64}"
        assert d["heading_path"] == ["Doc"]

    def test_missing_snippet_score_defaults(self) -> None:
        ev = Evidence(
            chunk_id="c1",
            label="S1",
            role=EvidenceRole.HIT,
            score=None,
            snippet=None,
            text="t",
        )
        d = serialize_hit_evidence(ev)
        assert d["score"] == 0.0
        assert d["source_uri"] == ""
        assert d["heading_path"] == []


# ---------------------------------------------------------------------------
# Dedupe
# ---------------------------------------------------------------------------


class TestDedupe:
    def test_keeps_highest_score_for_duplicate_chunk_id(self) -> None:
        hits = [
            _serialized("c1", score=0.3, text="low"),
            _serialized("c1", score=0.9, text="high"),
            _serialized("c2", score=0.5, text="other"),
        ]
        deduped = dedupe_hits_by_chunk_id(hits)
        by_id = {h["chunk_id"]: h for h in deduped}
        assert len(deduped) == 2
        assert by_id["c1"]["score"] == 0.9
        assert by_id["c1"]["text"] == "high"

    def test_ordered_by_descending_score(self) -> None:
        hits = [
            _serialized("c1", score=0.2, text="a"),
            _serialized("c2", score=0.8, text="b"),
            _serialized("c3", score=0.5, text="c"),
        ]
        deduped = dedupe_hits_by_chunk_id(hits)
        scores = [h["score"] for h in deduped]
        assert scores == sorted(scores, reverse=True)

    def test_empty_pool_dedupes_to_empty(self) -> None:
        assert dedupe_hits_by_chunk_id([]) == []


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------


class TestMerge:
    def test_no_duplicate_chunk_ids_in_merged_bundle(self) -> None:
        hits = [
            _serialized("c1", score=0.3, text="alpha"),
            _serialized("c1", score=0.9, text="alpha"),
            _serialized("c2", score=0.5, text="beta"),
        ]
        bundle = merge_hit_pool(hits, "q", _no_neighbors, token_budget=8192)
        ids = [ev.chunk_id for ev in bundle.evidence]
        assert len(ids) == len(set(ids))

    def test_labels_are_gap_free(self) -> None:
        hits = [
            _serialized("c1", score=0.9, text="alpha"),
            _serialized("c2", score=0.5, text="beta"),
            _serialized("c3", score=0.1, text="gamma"),
        ]
        bundle = merge_hit_pool(hits, "q", _no_neighbors, token_budget=8192)
        labels = [ev.label for ev in bundle.evidence]
        assert labels == [f"S{i + 1}" for i in range(len(labels))]

    def test_token_budget_respected_skips_oversized(self) -> None:
        # Each text is ~40 chars -> ~10 tokens. A tiny budget packs only the
        # highest-scoring hit and skips the rest, leaving gap-free labels.
        long_text = "x" * 400  # ~100 tokens
        hits = [
            _serialized("c1", score=0.9, text=long_text),
            _serialized("c2", score=0.5, text=long_text),
        ]
        bundle = merge_hit_pool(hits, "q", _no_neighbors, token_budget=100)
        assert len(bundle.evidence) == 1
        assert bundle.evidence[0].chunk_id == "c1"  # highest score packed first
        assert bundle.recap.tokens_packed <= 100

    def test_empty_pool_yields_no_hit_evidence(self) -> None:
        bundle = merge_hit_pool([], "q", _no_neighbors, token_budget=8192)
        hits = [ev for ev in bundle.evidence if ev.role is EvidenceRole.HIT]
        assert hits == []

    def test_best_score_survives_into_bundle(self) -> None:
        hits = [
            _serialized("c1", score=0.3, text="alpha"),
            _serialized("c1", score=0.9, text="alpha"),
        ]
        bundle = merge_hit_pool(hits, "q", _no_neighbors, token_budget=8192)
        assert bundle.evidence[0].score == 0.9


# ---------------------------------------------------------------------------
# hit_evidence_only
# ---------------------------------------------------------------------------


class TestHitEvidenceOnly:
    def test_drops_context_spans(self) -> None:
        hit = _hit_evidence("c1", score=0.9, text="alpha")
        context = Evidence(
            chunk_id="c2",
            label="S2",
            role=EvidenceRole.CONTEXT,
            score=None,
            context_of="c1",
            snippet=_snippet("ctx", chunk_id="c2"),
            text="ctx",
        )
        bundle = EvidenceBundle(
            evidence=[hit, context],
            recap=BudgetRecap(
                requested=1, packed=1, skipped=0, tokens_packed=1, token_budget=100
            ),
        )
        only = hit_evidence_only(bundle)
        assert [ev.chunk_id for ev in only] == ["c1"]
