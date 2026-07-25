"""Evaluation package (Epic 06+).

RAGAS golden-set gates, quality metrics, and threshold reporting live here.

Importing this package never imports ragas; ragas is loaded lazily inside
``ragas_gates.RagasJudge`` only when the real CI judge is requested
(``BEACON_RAGAS_JUDGE=1``).  The offline fake-judge path (``ScriptedJudge``)
has zero external dependencies beyond the beacon core.
"""

from __future__ import annotations

from beacon.evals.ragas_gates import (
    EvalRecord,
    GateReport,
    GateThresholds,
    GoldenItem,
    GoldenSet,
    MetricJudge,
    MetricSummary,
    PerSampleScores,
    RagasJudge,
    ScriptedJudge,
    build_eval_dataset,
    load_golden_set,
    run_gate,
    run_metrics,
)

__all__ = [
    "EvalRecord",
    "GateReport",
    "GateThresholds",
    "GoldenItem",
    "GoldenSet",
    "MetricJudge",
    "MetricSummary",
    "PerSampleScores",
    "RagasJudge",
    "ScriptedJudge",
    "build_eval_dataset",
    "load_golden_set",
    "run_gate",
    "run_metrics",
]
