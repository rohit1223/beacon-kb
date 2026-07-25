"""Cross-step hit-pool merge into a single canonical evidence bundle (Task 05.2).

Design decisions
----------------
The investigate loop retrieves evidence once per sub-question, so by synthesis
time it holds several ``EvidenceBundle`` objects whose HIT items may overlap.
This module folds them into a *single* canonical bundle that the answer stage
grounds against.

Reuse over reimplementation
    The final labelling and token-budget pass is delegated to
    ``assemble_evidence`` (the same function the single-shot retrieval pipeline
    uses).  We never hand-assign ``S1..Sn`` labels or hand-count tokens here:
    doing so would fork the labelling rule and let the investigate answer drift
    from the search answer.  Instead we dedupe the accumulated HIT evidence into
    a set of synthetic ``Hit`` records and hand them to ``assemble_evidence``,
    which packs them under the token budget, expands context via the same
    ``build_fetch_chunk`` seam, and assigns gap-free labels *after* packing.

Dedupe rule
    Evidence identity is the hex ``chunk_id`` (the 64-char SHA-256 stored in the
    payload ``chunk_hash``).  When the same chunk was retrieved for more than one
    sub-question we keep the single occurrence with the highest fused score, so
    the merged bundle reflects the strongest evidence for each chunk and contains
    no duplicate chunk ids.  Ordering after dedupe is by descending score so the
    most relevant evidence is packed first when the budget is tight.

Payload reconstruction
    ``assemble_evidence`` reads chunk text and provenance from a payload dict and
    walks ``prev_chunk_id`` / ``next_chunk_id`` for context expansion.  We rebuild
    a minimal payload from each retained HIT (chunk text plus provenance carried
    on the evidence snippet) and let the injected ``fetch_chunk`` seam resolve any
    neighbours from the live store.  Context spans from the per-step bundles are
    intentionally dropped before the merge: they carry no score and are
    re-derived deterministically by the final ``assemble_evidence`` pass, so the
    merged bundle's context is a function of the retained primaries alone.

All functions are pure over their inputs except through the caller-supplied
``fetch_chunk`` seam; importing this module performs no side effects.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from beacon.models import Evidence, EvidenceBundle, EvidenceRole
from beacon.retrieval.evidence import assemble_evidence
from beacon.retrieval.hybrid import Hit

__all__ = [
    "dedupe_hits_by_chunk_id",
    "hit_evidence_only",
    "merge_hit_pool",
    "serialize_hit_evidence",
]


def serialize_hit_evidence(evidence: Evidence) -> dict[str, Any]:
    """Serialize one HIT ``Evidence`` to a msgpack-clean dict for the state pool.

    Only the fields the merge needs are retained: the hex chunk id, the fused
    score, the full chunk text, and the snippet provenance (source URI, title,
    heading path).  Context spans are never serialized here - the merge
    re-derives context deterministically.

    Args:
        evidence: A primary HIT evidence item from a per-step bundle.

    Returns:
        A JSON/msgpack-safe dict describing the hit.
    """
    snippet = evidence.snippet
    return {
        "chunk_id": evidence.chunk_id,
        "score": float(evidence.score) if evidence.score is not None else 0.0,
        "text": evidence.text,
        "source_uri": snippet.source_uri if snippet is not None else "",
        "title": snippet.title if snippet is not None else "",
        "heading_path": list(snippet.heading_path) if snippet is not None else [],
    }


def dedupe_hits_by_chunk_id(
    serialized_hits: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collapse duplicate chunk ids, keeping the highest-scoring occurrence.

    Args:
        serialized_hits: Accumulated hit dicts (see ``serialize_hit_evidence``)
                         from every retrieve step, possibly with duplicates.

    Returns:
        One dict per distinct hex chunk id, ordered by descending score (ties
        broken by chunk id for determinism).  No chunk id appears twice.
    """
    best: dict[str, dict[str, Any]] = {}
    for hit in serialized_hits:
        chunk_id = str(hit["chunk_id"])
        score = float(hit.get("score", 0.0))
        current = best.get(chunk_id)
        if current is None or score > float(current.get("score", 0.0)):
            best[chunk_id] = hit
    return sorted(
        best.values(),
        key=lambda h: (-float(h.get("score", 0.0)), str(h["chunk_id"])),
    )


def _hit_from_serialized(serialized: dict[str, Any]) -> Hit:
    """Reconstruct a synthetic ``Hit`` from a serialized hit dict.

    The rebuilt payload carries the canonical ``chunk_hash`` identity, the full
    chunk text, and the provenance fields ``assemble_evidence`` reads when
    building the snippet.  Neighbour navigation fields are omitted; context
    expansion is left to the injected ``fetch_chunk`` seam against the live
    store.
    """
    payload: dict[str, Any] = {
        "chunk_hash": serialized["chunk_id"],
        "chunk_text": serialized.get("text", ""),
        "source_uri": serialized.get("source_uri", ""),
        "title": serialized.get("title", ""),
        "heading_path": list(serialized.get("heading_path", [])),
    }
    return Hit(
        chunk_point_id=str(serialized["chunk_id"]),
        payload=payload,
        fused_score=float(serialized.get("score", 0.0)),
        rerank_score=None,
    )


def merge_hit_pool(
    serialized_hits: list[dict[str, Any]],
    query_text: str,
    fetch_chunk: Callable[[str], dict[str, Any] | None],
    *,
    token_budget: int,
    max_neighbor_hops: int = 1,
    max_context_per_hit: int = 2,
) -> EvidenceBundle:
    """Merge the accumulated hit pool into one canonical, labelled bundle.

    Deduplicates by hex chunk id (best score wins), reconstructs synthetic
    ``Hit`` records in descending-score order, then runs the shared
    ``assemble_evidence`` pass so labels are gap-free ``S1..Sn`` and the total
    respects ``token_budget``.

    Args:
        query_text:          Text used to centre snippets during assembly (the
                             original investigation question).
        serialized_hits:     Accumulated hit dicts from every retrieve step.
        fetch_chunk:          Hex-chunk-id -> payload seam for context expansion.
        token_budget:        Maximum total token count for the merged bundle.
        max_neighbor_hops:   Context hops per primary per direction.
        max_context_per_hit: Maximum context spans per primary hit.

    Returns:
        A single ``EvidenceBundle`` with deduplicated, gap-free-labelled,
        budget-bounded evidence.  When the pool is empty the bundle has no
        HIT evidence, so the downstream ``run_answer`` pre-abstains.
    """
    deduped = dedupe_hits_by_chunk_id(serialized_hits)
    hits = [_hit_from_serialized(h) for h in deduped]
    return assemble_evidence(
        hits,
        query_text,
        fetch_chunk,
        token_budget=token_budget,
        max_neighbor_hops=max_neighbor_hops,
        max_context_per_hit=max_context_per_hit,
    )


def hit_evidence_only(bundle: EvidenceBundle) -> list[Evidence]:
    """Return only the primary HIT evidence items from a bundle.

    Context spans are excluded because the merge re-derives context from the
    retained primaries; carrying per-step context into the pool would double
    count neighbours.

    Args:
        bundle: A per-step evidence bundle from ``run_search_pipeline``.

    Returns:
        The bundle's HIT evidence items in bundle order.
    """
    return [ev for ev in bundle.evidence if ev.role is EvidenceRole.HIT]
