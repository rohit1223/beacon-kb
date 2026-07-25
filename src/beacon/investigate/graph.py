"""LangGraph wiring and the ``run_investigate`` entry point (Tasks 05.1, 05.2).

Design decisions
----------------
State layout
    ``InvestigateState`` is a ``TypedDict`` so LangGraph's channel system merges
    updates from each node by replacing or appending per field.  List fields that
    accumulate across iterations use ``Annotated[list[...], operator.add]``
    reducers so each node appends without overwriting earlier data; scalar and
    "latest-only" fields use default last-write-wins semantics.

    The ``ledger_snapshot`` field stores the ``BudgetLedger`` as a plain
    ``dict[str, Any]`` (via ``BudgetLedger.to_dict()``).  Storing the raw
    dataclass would trigger a ``LANGGRAPH_STRICT_MSGPACK`` unregistered-type
    warning in the checkpoint serde layer; the dict form round-trips safely
    through both the in-memory and SQLite savers with no type registration.
    Every serialized channel is a primitive, list, or dict for the same reason -
    live seams (store, DB, embedder, LLM client) are injected into node closures
    by ``run_investigate``, never carried in state.

Budget routing
    Every conditional edge reconstructs the ledger from the current
    ``ledger_snapshot`` (via the shared ``require_ledger`` fail-loud helper) and
    calls ``would_exceed_any()`` before routing to the next work node.  If any
    dimension - steps, LLM calls, or recorded tokens - is exhausted the router
    routes to ``budget_exhausted``, which writes the typed outcome and
    terminates.  Token enforcement here is post-hoc (usage is only known after a
    response), complementing the pre-call refusal inside ``BudgetedLlmClient``.
    Node bodies never check the budget themselves - the routing is structural.

Graph shape
    START -> plan -> [budget] -> retrieve -> [budget] -> grade -> [budget]
          -> reflect -> [reflect router]
    The reflect router loops back to ``retrieve`` for the next uncovered
    sub-question while iterations and budget allow; otherwise it routes to
    ``synthesize``.  ``plan`` runs exactly once, so the loop never re-plans and
    the model is called exactly twice on the happy path (plan + synthesize).
    Any budget check -> budget_exhausted -> END.

Entry point
    ``run_investigate`` is the single transport-free entry point reused by 05.3
    and the CLI-free tests.  It compiles the graph with the caller's
    checkpointer, seeds a fully-serialized initial state (including the ledger
    snapshot), binds the live seams into the node closures, and returns a typed
    ``InvestigateResult`` assembled from the final state.

Outcome typing
    ``InvestigateOutcome`` is a ``Literal`` alias carried in state so the full
    trace always survives - budget exhaustion is not an in-flight exception.

Wall-clock timeouts
    Absent by design; the SSE transport layer (Task 05.3) owns request-level
    timeouts.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from beacon.answer.generate import LlmClient
from beacon.config import BeaconSettings
from beacon.ingest.embeddings import Embedder
from beacon.investigate.budget import Budget, BudgetedLlmClient, BudgetLedger, require_ledger
from beacon.investigate.nodes import Grader, NodeSeams, TermOverlapGrader, build_nodes
from beacon.retrieval.filters import FilterSpec
from beacon.retrieval.pipeline import TOKEN_BUDGET
from beacon.state.db import StateDB
from beacon.storage.qdrant import QdrantStore

# ---------------------------------------------------------------------------
# Outcome type
# ---------------------------------------------------------------------------

InvestigateOutcome = Literal["completed", "budget_exhausted"]
"""Terminal outcome carried in state.

``"completed"`` means the synthesize node ran to completion (answer or
abstention).  ``"budget_exhausted"`` means the budget router diverted to the
terminal node.  Both outcomes leave the full trace in state so callers can
reconstruct the run.
"""

# ---------------------------------------------------------------------------
# Trace events
# ---------------------------------------------------------------------------


class TraceEvent(TypedDict):
    """One step of the investigation trace, recording which node ran and why.

    Attributes:
        node:            Name of the graph node that produced this event.
        message:         Human-readable description of what the node did.
        ledger_snapshot: ``BudgetLedger.to_dict()`` at the moment the event was
                         recorded, so the SSE layer (Task 05.3) can stream the
                         budget state per node without reconstructing it.
    """

    node: str
    message: str
    ledger_snapshot: dict[str, Any]


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------


class InvestigateState(TypedDict):
    """Typed state carried across all nodes of the investigate graph.

    List fields with ``Annotated[..., operator.add]`` reducers accumulate
    contributions across iterations; scalar and latest-only fields use the
    default last-write-wins semantics.  Every field is a primitive, list, or
    dict so the checkpointer serializes it without a registered class.

    Attributes:
        question:        The original user question driving this investigation.
        filter_spec:     Serialized retrieval filter (collection plus optional
                         constraints) stored as a plain dict; reconstructed into
                         a ``FilterSpec`` inside the retrieve/synthesize nodes.
        sub_questions:   Sub-questions produced once by the plan node
                         (last-write-wins: plan seeds the full list).
        current_index:   Cursor into ``sub_questions`` for the active iteration.
        findings:        Typed per-step ``Finding`` dicts, accumulated.
        hit_pool:        Hex chunk ids retrieved across all steps, accumulated;
                         used for the no-duplicate acceptance check.
        retrieved:       Serialized HIT evidence dicts accumulated across steps;
                         merged into the canonical bundle at synthesis.
        last_hits:       Serialized HIT evidence from the most recent retrieve
                         step only (last-write-wins) - what ``grade`` scores.
        trace:           Ordered trace events from every executed node.
        ledger_snapshot: ``BudgetLedger.to_dict()`` snapshot, updated after each
                         node that consumes budget.
        answer_text:     Final synthesized answer text ("" on abstention).
        citations:       Serialized resolved citations (empty on abstention).
        abstained:       Whether synthesis abstained (pre or post).
        outcome:         Terminal outcome once a final node runs; ``None`` while
                         the graph is still running.
    """

    question: str
    filter_spec: dict[str, Any]
    sub_questions: list[str]
    current_index: int
    findings: Annotated[list[dict[str, Any]], operator.add]
    hit_pool: Annotated[list[str], operator.add]
    retrieved: Annotated[list[dict[str, Any]], operator.add]
    last_hits: list[dict[str, Any]]
    trace: Annotated[list[dict[str, Any]], operator.add]
    ledger_snapshot: dict[str, Any]
    answer_text: str
    citations: list[dict[str, Any]]
    abstained: bool
    outcome: InvestigateOutcome | None


# ---------------------------------------------------------------------------
# Typed run result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InvestigateResult:
    """Typed result assembled from the final graph state by ``run_investigate``.

    Attributes:
        outcome:      Terminal outcome (``"completed"`` or ``"budget_exhausted"``).
        answer_text:  Final answer text ("" on abstention or exhaustion).
        abstained:    Whether synthesis abstained.
        citations:    Serialized resolved citations (empty on abstention).
        sub_questions: Sub-questions the planner produced.
        findings:     Typed per-step findings.
        trace:        Ordered trace events, each carrying a ledger snapshot.
        ledger:       The final reconstructed budget ledger.
        state:        The full final state dict for callers that need more.
    """

    outcome: InvestigateOutcome
    answer_text: str
    abstained: bool
    citations: list[dict[str, Any]]
    sub_questions: list[str]
    findings: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    ledger: BudgetLedger
    state: dict[str, Any]


# ---------------------------------------------------------------------------
# Budget-checking router helpers
# ---------------------------------------------------------------------------


def _route_or_exhaust(state: InvestigateState, next_node: str) -> str:
    """Read the ledger from state and route based on budget headroom.

    Args:
        state:     Current graph state.
        next_node: Target node to route to when the budget allows it.

    Returns:
        ``next_node`` when budget headroom remains, or ``"budget_exhausted"``
        when any dimension (steps, LLM calls, or recorded tokens) is at ceiling.

    Raises:
        ValueError: When the state carries no ledger snapshot.
    """
    ledger = require_ledger(state.get("ledger_snapshot"))
    if ledger.would_exceed_any():
        return "budget_exhausted"
    return next_node


def _start_router(state: InvestigateState) -> Literal["plan", "budget_exhausted"]:
    """Gate the entry edge on the budget before ``plan`` runs.

    ``plan`` is the only node reached by an unconditional-style entry, and it
    makes an LLM call; a run seeded with no LLM-call or token headroom must
    terminate gracefully as ``budget_exhausted`` rather than letting the
    ``BudgetedLlmClient`` raise a ``BudgetError`` on the first call.  This keeps
    budget exhaustion a terminal *state* carried in the trace, never an in-flight
    exception, exactly as the routing layer does for every later hop.
    """
    ledger = require_ledger(state.get("ledger_snapshot"))
    if ledger.would_exceed_any():
        return "budget_exhausted"
    return "plan"


def _plan_router(state: InvestigateState) -> Literal["retrieve", "budget_exhausted"]:
    """Route after plan: budget check, then proceed to retrieve."""
    if _route_or_exhaust(state, "retrieve") == "budget_exhausted":
        return "budget_exhausted"
    return "retrieve"


def _retrieve_router(state: InvestigateState) -> Literal["grade", "budget_exhausted"]:
    """Route after retrieve: budget check, then proceed to grade."""
    if _route_or_exhaust(state, "grade") == "budget_exhausted":
        return "budget_exhausted"
    return "grade"


def _grade_router(state: InvestigateState) -> Literal["reflect", "budget_exhausted"]:
    """Route after grade: budget check, then proceed to reflect."""
    if _route_or_exhaust(state, "reflect") == "budget_exhausted":
        return "budget_exhausted"
    return "reflect"


def _reflect_router(
    state: InvestigateState,
) -> Literal["retrieve", "synthesize", "budget_exhausted"]:
    """Route after reflect: continue to the next sub-question or synthesize.

    Loops back to ``retrieve`` when budget headroom remains and the cursor still
    points at an unprocessed sub-question; otherwise routes to ``synthesize``.
    The budget check runs first so an exhausted run always terminates cleanly.

    Args:
        state: Current graph state.

    Returns:
        ``"retrieve"``, ``"synthesize"``, or ``"budget_exhausted"``.
    """
    ledger = require_ledger(state.get("ledger_snapshot"))
    if ledger.would_exceed_any():
        return "budget_exhausted"
    sub_questions = state.get("sub_questions", [])
    index = int(state.get("current_index", 0))
    if index < len(sub_questions):
        return "retrieve"
    return "synthesize"


# ---------------------------------------------------------------------------
# Terminal nodes
# ---------------------------------------------------------------------------


def _budget_exhausted_node(state: InvestigateState) -> dict[str, Any]:
    """Terminal node reached when any budget dimension is exhausted.

    Writes the ``budget_exhausted`` outcome; all trace events recorded before
    reaching this node are preserved in state.
    """
    ledger = require_ledger(state.get("ledger_snapshot"))
    return {
        "outcome": "budget_exhausted",
        "trace": [
            {
                "node": "budget_exhausted",
                "message": "budget exhausted: investigation terminated",
                "ledger_snapshot": ledger.to_dict(),
            }
        ],
    }


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------


def build_investigate_graph(
    seams: NodeSeams,
) -> StateGraph[InvestigateState, Any, Any, Any]:
    """Build the un-compiled investigate ``StateGraph`` with real node bodies.

    The caller compiles the graph with the appropriate checkpointer via
    ``graph.compile(checkpointer=...)``.  The node bodies are bound to ``seams``
    (live store, DB, embedder, and the budgeted-client factory) through
    ``build_nodes`` so the state stays serializable.

    Args:
        seams: The live seams and budgeted client factory for node work.

    Returns:
        Un-compiled ``StateGraph`` ready for ``compile()``.
    """
    nodes = build_nodes(seams)
    g: StateGraph[InvestigateState, Any, Any, Any] = StateGraph(InvestigateState)

    g.add_node("plan", nodes["plan"])
    g.add_node("retrieve", nodes["retrieve"])
    g.add_node("grade", nodes["grade"])
    g.add_node("reflect", nodes["reflect"])
    g.add_node("synthesize", nodes["synthesize"])
    g.add_node("budget_exhausted", _budget_exhausted_node)

    g.add_conditional_edges(START, _start_router)
    g.add_conditional_edges("plan", _plan_router)
    g.add_conditional_edges("retrieve", _retrieve_router)
    g.add_conditional_edges("grade", _grade_router)
    g.add_conditional_edges("reflect", _reflect_router)
    g.add_edge("synthesize", END)
    g.add_edge("budget_exhausted", END)

    return g


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _serialize_filter_spec(spec: FilterSpec) -> dict[str, Any]:
    """Serialize a ``FilterSpec`` to a msgpack-clean dict for state carriage.

    Only the collection name is round-tripped in the serialized state channel;
    the live ``FilterSpec`` (with all constraints) is bound into the node
    closures, so the state dict is informational and never rebuilds constraints.
    """
    return {"collection": spec.collection}


def _make_budgeted_client_factory(
    raw_client: LlmClient,
) -> Callable[[BudgetLedger], BudgetedLlmClient]:
    """Return a factory that yields budgeted clients, hiding the raw client.

    The raw provider client is captured in this closure and is never returned or
    stored anywhere a node can reach it, so the only client a node can obtain is
    a ``BudgetedLlmClient`` metered by the ledger it is given.
    """

    def factory(ledger: BudgetLedger) -> BudgetedLlmClient:
        return BudgetedLlmClient(raw_client, ledger)

    return factory


def build_node_seams(
    *,
    store: QdrantStore,
    state_db: StateDB,
    embedder: Embedder,
    spec: FilterSpec,
    raw_client: LlmClient,
    settings: BeaconSettings,
    grader: Grader | None = None,
) -> NodeSeams:
    """Assemble ``NodeSeams`` from live seams and settings.

    The raw client is wrapped by a budgeted-client factory so nodes can only ever
    obtain a metered client (see the structural invariant in ``nodes``).

    Args:
        store:      Qdrant store seam.
        state_db:   State DB seam.
        embedder:   Query embedder seam.
        spec:       Compiled request ``FilterSpec`` applied to every search.
        raw_client: Underlying LLM client; wrapped, never exposed to nodes.
        settings:   Root settings; drives model, top_k, budgets, and thresholds.
        grader:     Optional coverage grader (default term-overlap heuristic).

    Returns:
        A ``NodeSeams`` ready to bind into the graph.
    """
    abstain_threshold = (
        settings.retrieval.score_threshold
        if settings.answer.abstain_when_uncertain
        else 0.0
    )
    return NodeSeams(
        store=store,
        state_db=state_db,
        embedder=embedder,
        filter_spec=spec,
        budgeted_client_factory=_make_budgeted_client_factory(raw_client),
        model=settings.models.llm_model,
        top_k=settings.retrieval.top_k,
        token_budget=TOKEN_BUDGET,
        temperature=settings.answer.temperature,
        max_tokens=settings.answer.max_tokens,
        abstain_threshold=abstain_threshold,
        grader=grader if grader is not None else TermOverlapGrader(),
    )


def _initial_state(
    question: str, spec: FilterSpec, ledger: BudgetLedger
) -> InvestigateState:
    """Seed a fully-serialized initial state, including the ledger snapshot."""
    return {
        "question": question,
        "filter_spec": _serialize_filter_spec(spec),
        "sub_questions": [],
        "current_index": 0,
        "findings": [],
        "hit_pool": [],
        "retrieved": [],
        "last_hits": [],
        "trace": [],
        "ledger_snapshot": ledger.to_dict(),
        "answer_text": "",
        "citations": [],
        "abstained": False,
        "outcome": None,
    }


def run_investigate(
    question: str,
    spec: FilterSpec,
    seams: NodeSeams,
    settings: BeaconSettings,
    thread_id: str,
    *,
    checkpointer: BaseCheckpointSaver[str],
) -> InvestigateResult:
    """Run one investigation end to end and return a typed result.

    The single transport-free entry point reused by the SSE layer (Task 05.3)
    and the CLI-free tests.  Builds the graph from ``seams``, compiles it with
    the caller's ``checkpointer``, seeds a serializable initial state carrying a
    fresh budget ledger derived from ``settings``, invokes the graph under the
    given ``thread_id``, and assembles an ``InvestigateResult`` from the final
    state.  Resuming with the same ``thread_id`` continues from the last
    recorded super-step so completed nodes are not re-run and the ledger cannot
    double-spend.

    Args:
        question:     The user question to investigate.
        spec:         Compiled request ``FilterSpec``.
        seams:        Live seams and the budgeted client factory.
        settings:     Root settings; drives the budget ceiling.
        thread_id:    Checkpoint thread id; reuse to resume a run.
        checkpointer: Checkpointer to compile the graph with.

    Returns:
        A typed ``InvestigateResult`` assembled from the final state.
    """
    ledger = BudgetLedger(budget=Budget.from_settings(settings.investigate))
    graph = build_investigate_graph(seams).compile(checkpointer=checkpointer)
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    final: dict[str, Any] = graph.invoke(
        _initial_state(question, spec, ledger), config
    )
    return _result_from_state(final)


def resume_investigate(
    seams: NodeSeams,
    thread_id: str,
    *,
    checkpointer: BaseCheckpointSaver[str],
) -> InvestigateResult:
    """Resume an interrupted investigation from its last recorded super-step.

    Invokes the compiled graph with ``None`` input under the same ``thread_id``
    so LangGraph continues from the pending node.  Completed nodes are not
    re-executed and the restored ledger cannot double-spend cumulatively.

    Args:
        seams:        Live seams and the budgeted client factory.
        thread_id:    Checkpoint thread id of the interrupted run.
        checkpointer: The same checkpointer the run was started with.

    Returns:
        A typed ``InvestigateResult`` from the resumed final state.
    """
    graph = build_investigate_graph(seams).compile(checkpointer=checkpointer)
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    final: dict[str, Any] = graph.invoke(None, config)
    return _result_from_state(final)


def _result_from_state(state: dict[str, Any]) -> InvestigateResult:
    """Assemble an ``InvestigateResult`` from a final graph state dict."""
    outcome: InvestigateOutcome = state.get("outcome") or "completed"
    ledger = require_ledger(state.get("ledger_snapshot"))
    return InvestigateResult(
        outcome=outcome,
        answer_text=state.get("answer_text", ""),
        abstained=bool(state.get("abstained", False)),
        citations=list(state.get("citations", [])),
        sub_questions=list(state.get("sub_questions", [])),
        findings=list(state.get("findings", [])),
        trace=list(state.get("trace", [])),
        ledger=ledger,
        state=state,
    )


__all__ = [
    "InvestigateOutcome",
    "InvestigateResult",
    "InvestigateState",
    "TraceEvent",
    "build_investigate_graph",
    "build_node_seams",
    "resume_investigate",
    "run_investigate",
]
