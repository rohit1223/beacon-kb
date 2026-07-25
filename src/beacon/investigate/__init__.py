"""Investigate pipeline package (Epic 05+).

Budget-bounded LangGraph loop with plan/retrieve/grade/reflect/synthesize
stages and SQLite checkpointing lives here.

Task 05.1 exports:

- ``Budget`` / ``BudgetLedger`` / ``BudgetedLlmClient`` - structural budget
  model and LLM client wrapper that refuses calls that would exceed limits.
- ``InvestigateState`` / ``InvestigateOutcome`` / ``TraceEvent`` - typed
  LangGraph state and terminal outcome values.
- ``build_investigate_graph`` - factory returning the un-compiled StateGraph.
- ``build_checkpointer`` / ``make_thread_config`` - checkpointer construction
  from settings and thread-ID helper.
"""

from __future__ import annotations

from beacon.investigate.budget import Budget, BudgetedLlmClient, BudgetLedger
from beacon.investigate.checkpoint import build_checkpointer, make_thread_config
from beacon.investigate.graph import (
    InvestigateOutcome,
    InvestigateState,
    TraceEvent,
    build_investigate_graph,
)

__all__ = [
    "Budget",
    "BudgetLedger",
    "BudgetedLlmClient",
    "InvestigateOutcome",
    "InvestigateState",
    "TraceEvent",
    "build_checkpointer",
    "build_investigate_graph",
    "make_thread_config",
]
