"""Budget model and structural enforcement for the investigate pipeline (Task 05.1).

Design decisions
----------------
Budget enforcement is *structural*, not conventional.  A ``BudgetedLlmClient``
wrapper intercepts every ``complete`` call: it first asks the ledger whether the
call would exceed any dimension, and only delegates to the underlying provider
when the ledger says it is safe.  Node bodies therefore cannot overspend even if
they contain bugs or are replaced with hostile stubs.

The ``BudgetLedger`` is a plain frozen-field dataclass carried inside
``InvestigateState``; the graph's conditional edges read the ledger snapshot from
state and consult ``would_exceed`` before routing to the next node.  This means
the ledger survives checkpointing and a resumed investigation restores the full
consumption history, preventing double-spend across invocations.

Wall-clock bounding is intentionally absent from this module; the SSE transport
layer (Task 05.3) owns request-level timeouts.  That decision is recorded here so
it is not accidentally re-introduced.

Token counting uses cumulative input + output tokens recorded in each
``LlmResponse``; the ``max_total_tokens`` ceiling bounds combined usage.  Token
usage is only known *after* a provider response, so the ceiling is enforced
post-hoc in two cooperating layers: ``BudgetedLlmClient`` refuses the next call
once recorded tokens have reached or exceeded the ceiling (it cannot pre-refuse
a first oversized call), and the graph's routing layer consults
``would_exceed_any`` - which includes the token dimension - so a run whose
recorded tokens meet or exceed the ceiling is diverted to ``budget_exhausted``
before the next node executes.
``max_cost_usd`` is tracked in the ledger for forward-compatibility with Epic 06
cost accounting but is not enforced here (no per-model pricing table yet).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from beacon.answer.generate import LlmClient, LlmResponse
from beacon.config import InvestigateSettings
from beacon.errors import BudgetError

# ---------------------------------------------------------------------------
# Immutable budget spec
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Budget:
    """Immutable budget ceiling derived from ``InvestigateSettings``.

    Constructed once per investigation run from settings so that budget limits
    cannot change mid-run.

    Attributes:
        max_iterations:   Maximum plan/retrieve/grade/reflect cycles.
        max_llm_calls:    Maximum LLM completions across the whole run.
        max_total_tokens: Maximum cumulative (input + output) tokens.
        max_cost_usd:     Informational USD ceiling; not enforced until Epic 06.
    """

    max_iterations: int
    max_llm_calls: int
    max_total_tokens: int
    max_cost_usd: float

    @classmethod
    def from_settings(cls, settings: InvestigateSettings) -> Budget:
        """Build a ``Budget`` from ``InvestigateSettings``.

        Args:
            settings: The investigate section of ``BeaconSettings``.

        Returns:
            Frozen ``Budget`` reflecting the current settings values.
        """
        return cls(
            max_iterations=settings.max_iterations,
            max_llm_calls=settings.max_llm_calls,
            max_total_tokens=settings.max_total_tokens,
            max_cost_usd=settings.max_cost_usd,
        )


# ---------------------------------------------------------------------------
# Mutable ledger
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BudgetLedger:
    """Tracks per-dimension consumption across the life of an investigation.

    Designed to be JSON-serializable via its ``to_dict`` / ``from_dict`` methods
    so LangGraph's SQLite checkpointer can persist and restore it across
    invocations.  Every field update returns a *new* ledger (see ``record_step``
    and ``record_llm_call``) so the graph can safely merge ledger snapshots via
    ``operator.add``-style reducers if needed.

    ``steps_taken`` counts super-step transitions (one per graph iteration
    through the plan -> retrieve -> grade -> reflect cycle).  ``llm_calls_made``
    and ``tokens_used`` accumulate across all nodes.

    Attributes:
        budget:         Immutable ceiling spec for this investigation.
        steps_taken:    Iterations completed so far.
        llm_calls_made: LLM completions recorded so far.
        tokens_used:    Cumulative input + output tokens recorded so far.
    """

    budget: Budget
    steps_taken: int = field(default=0)
    llm_calls_made: int = field(default=0)
    tokens_used: int = field(default=0)

    # ------------------------------------------------------------------
    # Dimension-level guards
    # ------------------------------------------------------------------

    def would_exceed_iterations(self) -> bool:
        """Return ``True`` if recording one more step would exceed the ceiling.

        Returns:
            ``True`` when ``steps_taken + 1 > budget.max_iterations``.
        """
        return (self.steps_taken + 1) > self.budget.max_iterations

    def would_exceed_llm_calls(self) -> bool:
        """Return ``True`` if making one more LLM call would exceed the ceiling.

        Returns:
            ``True`` when ``llm_calls_made + 1 > budget.max_llm_calls``.
        """
        return (self.llm_calls_made + 1) > self.budget.max_llm_calls

    def would_exceed_tokens(self, additional: int = 1) -> bool:
        """Return ``True`` if adding ``additional`` tokens would exceed the ceiling.

        Actual token usage is only known *after* a provider response, so callers
        that cannot estimate ahead use the default ``additional=1`` (the minimum
        a further call can consume).  With the default this asks "has the token
        ceiling been reached", i.e. ``tokens_used >= budget.max_total_tokens``,
        matching the one-more-unit semantics of ``would_exceed_iterations`` and
        ``would_exceed_llm_calls``.

        Args:
            additional: Tokens the next call is expected to consume; defaults to
                        1 when no estimate is available.

        Returns:
            ``True`` when ``tokens_used + additional > budget.max_total_tokens``.
        """
        return (self.tokens_used + additional) > self.budget.max_total_tokens

    def would_exceed_any(self) -> bool:
        """Return ``True`` if *any* dimension can no longer afford one more unit.

        Used by graph routing to detect exhaustion *before* entering the next
        node.  Checks all three enforced dimensions: iterations, LLM calls, and
        tokens.  The token check uses recorded (post-hoc) usage, so a run whose
        recorded tokens have reached or exceeded ``max_total_tokens`` is routed
        to ``budget_exhausted`` before any further node executes - this is the
        routing half of the token guarantee (the ``BudgetedLlmClient`` refusal
        is the other half).

        Returns:
            ``True`` when the ledger's step count, call count, or recorded token
            usage is at or beyond its ceiling.
        """
        return (
            self.would_exceed_iterations()
            or self.would_exceed_llm_calls()
            or self.would_exceed_tokens()
        )

    # ------------------------------------------------------------------
    # Consumption recording (returns a new ledger)
    # ------------------------------------------------------------------

    def record_step(self) -> BudgetLedger:
        """Return a new ledger with ``steps_taken`` incremented by one.

        Returns:
            New ``BudgetLedger`` with the step counter advanced.
        """
        return BudgetLedger(
            budget=self.budget,
            steps_taken=self.steps_taken + 1,
            llm_calls_made=self.llm_calls_made,
            tokens_used=self.tokens_used,
        )

    def record_llm_call(self, response: LlmResponse) -> BudgetLedger:
        """Return a new ledger with the response's token usage recorded.

        Args:
            response: The ``LlmResponse`` returned by the provider.

        Returns:
            New ``BudgetLedger`` with ``llm_calls_made`` and ``tokens_used``
            updated from ``response.input_tokens + response.output_tokens``.
        """
        tokens = response.input_tokens + response.output_tokens
        return BudgetLedger(
            budget=self.budget,
            steps_taken=self.steps_taken,
            llm_calls_made=self.llm_calls_made + 1,
            tokens_used=self.tokens_used + tokens,
        )

    # ------------------------------------------------------------------
    # Serialization for LangGraph checkpointing
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize the ledger to a JSON-compatible dict for checkpointing.

        Returns:
            Dict with all fields needed to reconstruct this ledger.
        """
        return {
            "steps_taken": self.steps_taken,
            "llm_calls_made": self.llm_calls_made,
            "tokens_used": self.tokens_used,
            "budget_max_iterations": self.budget.max_iterations,
            "budget_max_llm_calls": self.budget.max_llm_calls,
            "budget_max_total_tokens": self.budget.max_total_tokens,
            "budget_max_cost_usd": self.budget.max_cost_usd,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BudgetLedger:
        """Reconstruct a ledger from a checkpointed dict.

        Args:
            d: Dict produced by ``to_dict``.

        Returns:
            Reconstructed ``BudgetLedger`` with the persisted consumption state.
        """
        budget = Budget(
            max_iterations=int(d["budget_max_iterations"]),
            max_llm_calls=int(d["budget_max_llm_calls"]),
            max_total_tokens=int(d["budget_max_total_tokens"]),
            max_cost_usd=float(d["budget_max_cost_usd"]),
        )
        return cls(
            budget=budget,
            steps_taken=int(d["steps_taken"]),
            llm_calls_made=int(d["llm_calls_made"]),
            tokens_used=int(d["tokens_used"]),
        )


def require_ledger(snapshot: dict[str, Any] | None) -> BudgetLedger:
    """Reconstruct a ledger from a state snapshot, failing loud when absent.

    A missing or empty ``ledger_snapshot`` in a running investigation is a
    programming error: callers must seed the initial state with
    ``BudgetLedger.to_dict()`` before invoking the graph.  Defaulting to an
    open (unlimited) budget here would silently disable the structural budget
    guarantee, so we raise instead.  Shared by the graph routing layer and the
    node bodies so both consult the same fail-loud rule.

    Args:
        snapshot: The ``ledger_snapshot`` dict carried in ``InvestigateState``,
                  or ``None``/empty when the caller forgot to seed it.

    Returns:
        The ``BudgetLedger`` reconstructed from the snapshot.

    Raises:
        ValueError: When the snapshot is missing or empty.
    """
    if not snapshot:
        raise ValueError(
            "InvestigateState is missing its ledger_snapshot; callers must seed "
            "the initial state with BudgetLedger.to_dict() before invoking the "
            "graph. Refusing to run without a budget."
        )
    return BudgetLedger.from_dict(snapshot)


# ---------------------------------------------------------------------------
# Budget-guarded LLM client wrapper
# ---------------------------------------------------------------------------


class BudgetedLlmClient:
    """``LlmClient`` wrapper that structurally enforces call and token ceilings.

    The ``complete`` method consults the ledger *before* forwarding to the
    underlying provider.  If the call would exceed ``max_llm_calls``, or if
    recorded token usage has already reached or exceeded ``max_total_tokens``,
    it raises ``BudgetError`` with zero underlying invocations, so a
    misconfigured or hostile node cannot overspend.

    Token semantics are honest but post-hoc: token usage is only known *after*
    a response, so the wrapper refuses the *next* call once the ceiling is
    reached or exceeded - it cannot pre-refuse a first oversized call.  That is
    exactly why the graph routing layer also checks tokens via
    ``BudgetLedger.would_exceed_any`` and diverts to ``budget_exhausted``.

    After a successful provider call the ledger is updated in place; callers that
    need the updated ledger should read ``self.ledger`` after ``complete`` returns.

    Args:
        client: The underlying ``LlmClient`` implementation (e.g. ``LiteLlmClient``).
        ledger: Mutable ``BudgetLedger`` for this investigation.  Mutated by
                reference; the graph state carries a snapshot so the per-call
                update is also reflected in the state channel.
    """

    def __init__(self, client: LlmClient, ledger: BudgetLedger) -> None:
        self._client = client
        self.ledger = ledger

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LlmResponse:
        """Guard-then-delegate: refuse the call when a budget ceiling forbids it.

        Two ledger checks run before the provider is contacted: the call-count
        guard (``llm_calls_made + 1 > max_llm_calls``) and the token guard
        (recorded ``tokens_used`` already at or beyond ``max_total_tokens``).
        The token guard is post-hoc by nature - usage is only known after a
        response - so it refuses the *next* call once the ceiling is reached;
        it cannot pre-refuse a first oversized call.

        Args:
            model:       LiteLLM model name.
            messages:    Chat messages list.
            temperature: Decoding temperature.
            max_tokens:  Completion token ceiling.

        Returns:
            Normalized ``LlmResponse`` from the underlying provider.

        Raises:
            BudgetError: When making this call would push ``llm_calls_made``
                         above ``budget.max_llm_calls``, or when recorded
                         ``tokens_used`` has already reached or exceeded
                         ``budget.max_total_tokens``.  The underlying provider
                         is never contacted in either case.
        """
        if self.ledger.would_exceed_llm_calls():
            raise BudgetError(
                f"LLM call budget exhausted: {self.ledger.llm_calls_made} of "
                f"{self.ledger.budget.max_llm_calls} calls already used."
            )
        if self.ledger.would_exceed_tokens():
            raise BudgetError(
                f"Token budget exhausted: {self.ledger.tokens_used} of "
                f"{self.ledger.budget.max_total_tokens} tokens already used."
            )
        response = self._client.complete(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self.ledger = self.ledger.record_llm_call(response)
        return response


__all__ = [
    "Budget",
    "BudgetLedger",
    "BudgetedLlmClient",
    "require_ledger",
]
