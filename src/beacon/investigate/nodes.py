"""Real plan/retrieve/grade/reflect/synthesize node bodies (Task 05.2).

Design decisions
----------------
Seam injection over state carriage
    Node work needs live, non-serializable seams (the Qdrant store, the state
    DB, the embedder, and an LLM client).  None of these belong in the graph
    state - the state must stay msgpack-clean so the SQLite checkpointer never
    trips ``LANGGRAPH_STRICT_MSGPACK``.  Instead ``build_nodes`` binds a
    ``NodeSeams`` bundle into each node via a closure and returns plain
    ``state -> patch`` callables the graph registers.  The state carries only
    serializable channels; the seams ride alongside in the closure.

Structural budget invariant
    ``NodeSeams`` never exposes a raw ``LlmClient``.  It exposes only
    ``budgeted_client_factory``, a callable that yields a ``BudgetedLlmClient``
    bound to the ledger reconstructed from the *current* state snapshot.  The
    raw provider client is captured inside that factory's closure at
    construction time and is unreachable from any node body.  A node therefore
    cannot obtain, build, or smuggle in an unbudgeted client: every completion a
    node makes is metered by the ledger by construction, and the post-call
    ledger snapshot is written back to state so routing and later nodes see the
    spend.

LLM-call accounting (the cost contract)
    Exactly two nodes call the model: ``plan`` (one call to decompose the
    question) and ``synthesize`` (one call, delegated to ``run_answer``).
    ``retrieve``, ``grade``, and ``reflect`` make zero LLM calls.  On the happy
    path a run therefore costs exactly two completions; an empty or
    below-threshold merged pool makes ``run_answer`` pre-abstain with zero
    synthesis calls, leaving ``plan`` as the only call of the run.

Grader seam
    ``grade`` defaults to a deterministic term-overlap heuristic but accepts any
    ``Grader`` implementation.  A future LLM-backed grader would receive the same
    ``budgeted_client_factory`` and thus draw from the same ledger without
    changing the enforcement architecture.

Findings are typed
    Each executed sub-question records a typed ``Finding`` (sub-question,
    coverage score, covered flag, and the evidence labels used).  ``Finding`` is
    a ``TypedDict`` so it serializes to a plain dict for checkpointing yet keeps
    a stable, non-ad-hoc shape for the 05.3 SSE trace layer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

from beacon.answer.generate import run_answer
from beacon.ingest.embeddings import Embedder
from beacon.investigate.budget import BudgetedLlmClient, BudgetLedger, require_ledger
from beacon.investigate.evidence_merge import (
    hit_evidence_only,
    merge_hit_pool,
    serialize_hit_evidence,
)
from beacon.models import EvidenceBundle
from beacon.retrieval.filters import FilterSpec
from beacon.retrieval.pipeline import build_fetch_chunk, run_search_pipeline
from beacon.state.db import StateDB
from beacon.storage.qdrant import QdrantStore

if TYPE_CHECKING:
    from langgraph.graph._node import StateNode

    from beacon.investigate.graph import InvestigateState

__all__ = [
    "Finding",
    "Grader",
    "NodeSeams",
    "TermOverlapGrader",
    "build_nodes",
    "parse_sub_questions",
]

# Prompt the planner uses to decompose the question into sub-questions.
_PLAN_SYSTEM_PROMPT = (
    "You are a research planner. Decompose the user's question into a short list "
    "of focused sub-questions, one per line, that together fully answer it. "
    "Return only the sub-questions, each on its own line, with no numbering "
    "commentary, or preamble."
)

_COVERAGE_COVERED_THRESHOLD = 0.5
"""Fraction of sub-question terms that must appear in evidence to mark covered."""


# ---------------------------------------------------------------------------
# Typed per-step finding
# ---------------------------------------------------------------------------


class Finding(TypedDict):
    """One graded sub-question outcome, recorded per executed iteration.

    Stored as a plain dict in the ``findings`` state channel so it round-trips
    through the checkpointer; the ``TypedDict`` keeps the shape stable for the
    SSE trace layer (Task 05.3).

    Attributes:
        sub_question:    The sub-question this iteration retrieved and graded.
        coverage:        Term-overlap coverage score in ``[0.0, 1.0]``.
        covered:         Whether coverage met the covered threshold.
        evidence_labels: Gap-free labels (``S1..Sn``) of the evidence retrieved
                         for this sub-question at grade time.
    """

    sub_question: str
    coverage: float
    covered: bool
    evidence_labels: list[str]


# ---------------------------------------------------------------------------
# Sub-question parsing
# ---------------------------------------------------------------------------


def parse_sub_questions(raw: str, *, question: str, max_count: int) -> list[str]:
    """Parse planner output line-wise into at most ``max_count`` sub-questions.

    Blank lines are dropped; a leading list marker (``1.``, ``-``, ``*``,
    ``1)``) is stripped so numbered or bulleted output still parses.
    Unparseable output (nothing survives) degrades to the original question as
    the single sub-question - the caller records a trace warning and makes no
    further LLM call.

    Args:
        raw:       Raw completion text from the planner call.
        question:  The original investigation question, used as the degraded
                   fallback.
        max_count: Maximum number of sub-questions to keep.

    Returns:
        A non-empty list of sub-questions, length ``1..max_count``.
    """
    parsed: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        cleaned = _strip_list_marker(stripped)
        if cleaned:
            parsed.append(cleaned)
        if len(parsed) >= max_count:
            break
    if not parsed:
        return [question]
    return parsed


def _strip_list_marker(line: str) -> str:
    """Remove a leading ``N.``/``N)``/``-``/``*`` list marker from a line."""
    text = line.lstrip()
    if text[:1] in {"-", "*", "•"}:
        return text[1:].strip()
    # Numbered markers: leading digits then '.' or ')'.
    idx = 0
    while idx < len(text) and text[idx].isdigit():
        idx += 1
    if idx > 0 and idx < len(text) and text[idx] in {".", ")"}:
        return text[idx + 1 :].strip()
    return text


# ---------------------------------------------------------------------------
# Grader seam
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> set[str]:
    """Lowercase alphanumeric term set used by the overlap heuristic."""
    terms: set[str] = set()
    current: list[str] = []
    for ch in text.lower():
        if ch.isalnum():
            current.append(ch)
        elif current:
            terms.add("".join(current))
            current = []
    if current:
        terms.add("".join(current))
    return terms


class Grader(Protocol):
    """Deterministic coverage grader seam consumed by the ``grade`` node.

    Implementations return a coverage score in ``[0.0, 1.0]`` for a
    sub-question against the concatenated evidence texts retrieved for it.  The
    default is a term-overlap heuristic; an LLM-backed grader would receive the
    same budgeted client factory and draw from the same ledger.
    """

    def coverage(self, sub_question: str, evidence_texts: list[str]) -> float:
        """Return coverage of ``sub_question`` by ``evidence_texts`` in [0, 1]."""
        ...


class TermOverlapGrader:
    """Default deterministic grader: fraction of sub-question terms in evidence.

    Coverage is ``|Q terms ∩ E terms| / |Q terms|`` where ``Q`` is the
    sub-question term set and ``E`` is the union of terms across all evidence
    texts.  Performs zero LLM calls.
    """

    def coverage(self, sub_question: str, evidence_texts: list[str]) -> float:
        """Fraction of sub-question terms present in the evidence texts.

        Args:
            sub_question:   The sub-question being graded.
            evidence_texts: Full chunk texts retrieved for the sub-question.

        Returns:
            Coverage score in ``[0.0, 1.0]``; ``0.0`` when the sub-question has
            no terms or no evidence was retrieved.
        """
        question_terms = _tokenize(sub_question)
        if not question_terms:
            return 0.0
        evidence_terms: set[str] = set()
        for text in evidence_texts:
            evidence_terms |= _tokenize(text)
        if not evidence_terms:
            return 0.0
        overlap = question_terms & evidence_terms
        return len(overlap) / len(question_terms)


# ---------------------------------------------------------------------------
# Seam bundle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NodeSeams:
    """Non-serializable seams bound into node closures by ``build_nodes``.

    The state stays msgpack-clean; these live objects ride alongside in the
    node closures.  ``budgeted_client_factory`` is the *only* path to a model
    client and always returns a budget-metered wrapper (see module docstring).

    Attributes:
        store:                   Qdrant store for retrieval and neighbour fetch.
        state_db:                State DB for corpus-readiness derivation.
        embedder:                Query-time embedder.
        filter_spec:             Compiled request filter applied to every search.
        budgeted_client_factory: Ledger -> ``BudgetedLlmClient`` factory; the raw
                                 client is captured in its closure and never
                                 exposed.
        model:                   LiteLLM model name for plan and synthesis.
        top_k:                   Primary-hit ceiling per retrieve step.
        token_budget:            Evidence-assembly token budget.
        temperature:             Decoding temperature for model calls.
        max_tokens:              Completion token ceiling per model call.
        abstain_threshold:       Pre-abstention score gate for synthesis.
        grader:                  Coverage grader (default term-overlap heuristic).
    """

    store: QdrantStore
    state_db: StateDB
    embedder: Embedder
    filter_spec: FilterSpec
    budgeted_client_factory: Callable[[BudgetLedger], BudgetedLlmClient]
    model: str
    top_k: int
    token_budget: int
    temperature: float = 0.0
    max_tokens: int = 2048
    abstain_threshold: float = 0.0
    grader: Grader = field(default_factory=TermOverlapGrader)


# ---------------------------------------------------------------------------
# Node bodies
# ---------------------------------------------------------------------------


def _current_sub_question(state: InvestigateState) -> str:
    """Return the sub-question at ``current_index``, empty when out of range."""
    sub_questions: list[str] = state.get("sub_questions", [])
    index = int(state.get("current_index", 0))
    if 0 <= index < len(sub_questions):
        return sub_questions[index]
    return ""


def build_nodes(
    seams: NodeSeams,
) -> dict[str, StateNode[InvestigateState, Any]]:
    """Build the five real node callables bound to ``seams``.

    Args:
        seams: Live retrieval/answer seams and the budgeted client factory.

    Returns:
        Mapping of node name -> ``state -> patch`` callable for graph
        registration: ``plan``, ``retrieve``, ``grade``, ``reflect``,
        ``synthesize``.
    """

    def plan_node(state: InvestigateState) -> dict[str, Any]:
        """Decompose the question with exactly one budgeted LLM call.

        Records a step, makes one completion through the budgeted client, and
        parses the output line-wise into sub-questions.  Unparseable output
        degrades to the original question as the single sub-question with a
        trace warning and no extra call.
        """
        ledger = require_ledger(state.get("ledger_snapshot")).record_step()
        client = seams.budgeted_client_factory(ledger)
        question: str = state["question"]
        max_count = ledger.budget.max_iterations

        response = client.complete(
            model=seams.model,
            messages=[
                {"role": "system", "content": _PLAN_SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            temperature=seams.temperature,
            max_tokens=seams.max_tokens,
        )
        sub_questions = parse_sub_questions(
            response.text, question=question, max_count=max_count
        )
        degraded = sub_questions == [question] and response.text.strip() != question
        message = (
            "planner output was unparseable; degraded to the original question "
            "as the single sub-question"
            if degraded
            else f"decomposed into {len(sub_questions)} sub-question(s)"
        )
        return {
            "ledger_snapshot": client.ledger.to_dict(),
            "sub_questions": sub_questions,
            "current_index": 0,
            "trace": [_event("plan", message, client.ledger)],
        }

    def retrieve_node(state: InvestigateState) -> dict[str, Any]:
        """Retrieve evidence for the current sub-question; zero LLM calls.

        Calls ``run_search_pipeline`` with the request ``FilterSpec`` and folds
        the primary HIT evidence into the accumulating hit pool.  Records one
        iteration step so the loop is bounded by ``max_iterations``.
        """
        ledger = require_ledger(state.get("ledger_snapshot")).record_step()
        sub_question = _current_sub_question(state) or state["question"]
        bundle: EvidenceBundle = run_search_pipeline(
            state_db=seams.state_db,
            store=seams.store,
            embedder=seams.embedder,
            spec=seams.filter_spec,
            query_text=sub_question,
            top_k=seams.top_k,
            token_budget=seams.token_budget,
        )
        hits = hit_evidence_only(bundle)
        serialized = [serialize_hit_evidence(ev) for ev in hits]
        new_ids = [ev.chunk_id for ev in hits]
        return {
            "ledger_snapshot": ledger.to_dict(),
            "retrieved": serialized,
            "last_hits": serialized,
            "hit_pool": new_ids,
            "trace": [
                _event(
                    "retrieve",
                    f"retrieved {len(serialized)} hit(s) for sub-question",
                    ledger,
                )
            ],
        }

    def grade_node(state: InvestigateState) -> dict[str, Any]:
        """Grade coverage of the current sub-question; zero LLM calls.

        Uses the seam grader over the evidence texts retrieved for the current
        sub-question and records a typed ``Finding``.
        """
        ledger = require_ledger(state.get("ledger_snapshot"))
        sub_question = _current_sub_question(state) or state["question"]
        # Grade against the hits retrieved for the current sub-question only,
        # carried in the last-write-wins ``last_hits`` channel by ``retrieve``.
        step_hits: list[dict[str, Any]] = state.get("last_hits", [])
        texts = [str(h.get("text", "")) for h in step_hits]
        coverage = seams.grader.coverage(sub_question, texts)
        covered = coverage >= _COVERAGE_COVERED_THRESHOLD
        labels = [f"S{i + 1}" for i in range(len(step_hits))]
        finding: Finding = {
            "sub_question": sub_question,
            "coverage": coverage,
            "covered": covered,
            "evidence_labels": labels,
        }
        return {
            "findings": [dict(finding)],
            "trace": [
                _event(
                    "grade",
                    f"coverage={coverage:.2f} covered={covered}",
                    ledger,
                )
            ],
        }

    def reflect_node(state: InvestigateState) -> dict[str, Any]:
        """Advance to the next uncovered sub-question; zero LLM calls.

        Deterministic: increment the sub-question cursor.  The reflect router
        decides whether budget and remaining sub-questions permit another
        iteration or whether to synthesize.
        """
        ledger = require_ledger(state.get("ledger_snapshot"))
        index = int(state.get("current_index", 0))
        return {
            "current_index": index + 1,
            "trace": [
                _event(
                    "reflect",
                    f"advanced cursor to sub-question index {index + 1}",
                    ledger,
                )
            ],
        }

    def synthesize_node(state: InvestigateState) -> dict[str, Any]:
        """Merge the hit pool and answer it with exactly one budgeted call.

        Merges the accumulated pool into a single canonical bundle via
        ``merge_hit_pool`` (dedupe + ``assemble_evidence``), then calls
        ``run_answer`` through the budgeted client: citation validation and
        abstention are inherited.  An empty or below-threshold pool makes
        ``run_answer`` pre-abstain with zero synthesis calls.
        """
        ledger = require_ledger(state.get("ledger_snapshot"))
        client = seams.budgeted_client_factory(ledger)
        question: str = state["question"]
        retrieved: list[dict[str, Any]] = state.get("retrieved", [])
        fetch_chunk = build_fetch_chunk(seams.store, seams.filter_spec.collection)
        bundle = merge_hit_pool(
            retrieved,
            question,
            fetch_chunk,
            token_budget=seams.token_budget,
        )
        result = run_answer(
            bundle,
            question,
            client,
            model=seams.model,
            temperature=seams.temperature,
            max_tokens=seams.max_tokens,
            abstain_threshold=seams.abstain_threshold,
        )
        citations = [
            {
                "label": c.label,
                "chunk_id": c.chunk_id,
                "source_uri": c.source_uri,
                "excerpt": c.excerpt,
            }
            for c in result.citations
        ]
        message = (
            "synthesized abstention (pre/post)"
            if result.abstained
            else f"synthesized answer with {len(citations)} citation(s)"
        )
        return {
            "ledger_snapshot": client.ledger.to_dict(),
            "answer_text": result.answer_text,
            "citations": citations,
            "abstained": result.abstained,
            "outcome": "completed",
            "trace": [_event("synthesize", message, client.ledger)],
        }

    return {
        "plan": plan_node,
        "retrieve": retrieve_node,
        "grade": grade_node,
        "reflect": reflect_node,
        "synthesize": synthesize_node,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _event(node: str, message: str, ledger: BudgetLedger) -> dict[str, Any]:
    """Build a trace event dict carrying a ledger snapshot for the SSE layer."""
    return {
        "node": node,
        "message": message,
        "ledger_snapshot": ledger.to_dict(),
    }
