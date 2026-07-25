"""Investigate pipeline package (Epic 05+).

Budget-bounded LangGraph loop with plan/retrieve/grade/reflect/synthesize
stages and SQLite checkpointing lives here.

Exports:

- ``Budget`` / ``BudgetLedger`` / ``BudgetedLlmClient`` / ``require_ledger`` -
  structural budget model, the LLM client wrapper that refuses calls that would
  exceed limits, and the shared fail-loud ledger reconstructor.
- ``InvestigateState`` / ``InvestigateOutcome`` / ``TraceEvent`` /
  ``InvestigateResult`` - typed LangGraph state, terminal outcome values, the
  per-node trace event, and the typed run result.
- ``Finding`` / ``Grader`` / ``TermOverlapGrader`` / ``NodeSeams`` - the typed
  per-step finding, the coverage grader seam and its heuristic default, and the
  seam bundle bound into node closures.
- ``build_investigate_graph`` / ``build_nodes`` - graph factory and node
  builder over the seams.
- ``build_node_seams`` / ``run_investigate`` / ``resume_investigate`` - seam
  assembly and the transport-free entry points 05.3 and the CLI reuse.
- ``build_checkpointer`` / ``make_thread_config`` - checkpointer construction
  from settings and the thread-ID helper.
"""

from __future__ import annotations

from beacon.investigate.budget import (
    Budget,
    BudgetedLlmClient,
    BudgetLedger,
    require_ledger,
)
from beacon.investigate.checkpoint import build_checkpointer, make_thread_config
from beacon.investigate.graph import (
    InvestigateOutcome,
    InvestigateResult,
    InvestigateState,
    TraceEvent,
    build_investigate_graph,
    build_node_seams,
    resume_investigate,
    run_investigate,
)
from beacon.investigate.nodes import (
    Finding,
    Grader,
    NodeSeams,
    TermOverlapGrader,
    build_nodes,
)

__all__ = [
    "Budget",
    "BudgetLedger",
    "BudgetedLlmClient",
    "Finding",
    "Grader",
    "InvestigateOutcome",
    "InvestigateResult",
    "InvestigateState",
    "NodeSeams",
    "TermOverlapGrader",
    "TraceEvent",
    "build_checkpointer",
    "build_investigate_graph",
    "build_node_seams",
    "build_nodes",
    "make_thread_config",
    "require_ledger",
    "resume_investigate",
    "run_investigate",
]
