"""RAGAS golden-set evaluation harness for the Beacon RAG server (Epic 06).

Design overview
---------------
The harness has four layers:

  1. Golden-set loader - reads a versioned JSON file
     (schema_version, description, items[]) and validates it against the
     ``GoldenItem`` schema.  Each item carries a question, ground truth, and
     an expected source URI.

  2. Dataset builder - for each golden item, calls the real retrieval pipeline
     (``run_search_pipeline``) and then ``run_answer`` with an injected LLM
     client.  The builder produces one ``EvalRecord`` per item, linking the
     original golden item to the pipeline answer and the retrieved contexts.

  3. Metric runner - accepts a ``MetricJudge`` (a Protocol seam) and computes
     four per-sample scores: faithfulness, answer_relevancy, context_precision,
     and context_recall.  The fake judge path (``ScriptedJudge``) returns
     deterministic pre-set scores keyed by question id, so offline tests run
     zero network calls and the gate logic is byte-stable.  The real judge path
     wraps ragas 0.4.x via its ``SingleTurnMetric.single_turn_score`` method
     with an injected ``InstructorBaseRagasLLM``.

  4. Threshold gate - aggregates per-question scores into per-metric means,
     compares them against ``GateThresholds``, and returns a typed
     ``GateReport`` that fails the gate when any mean falls below its minimum.
     Per-question ``uncited_answer`` flags from ``AnswerDiagnostics`` are
     surfaced in each ``EvalRecord`` and summarised in the report.

Auto-re-abstention decision (ROADMAP: AnswerDiagnostics.uncited_answer)
------------------------------------------------------------------------
The ROADMAP entry asked: "feed AnswerDiagnostics.uncited_answer into the Epic
06 eval pipeline and *consider automatic re-abstention* when the flag is True."

Decision for v1: **no automatic re-abstention**.
Rationale: automatic re-abstention on uncited answers would silently downgrade
responses that are factually correct but happen not to use inline citation
markers (e.g. the model paraphrased all sources without citing them).  The
precision/recall/faithfulness scores from the RAGAS judge are a more reliable
signal than the heuristic citation-marker check.  Re-abstention based on
RAGAS judge scores (if faithfulness drops below a threshold after the fact) is
a larger architectural change that belongs in a dedicated epic once the CI
eval pipeline is stable and baseline scores are established.

The flag is surfaced in ``EvalRecord.uncited_answer`` and summarised in
``GateReport.uncited_count`` so operators can monitor the rate and decide
whether to tighten the gate threshold or revisit this decision.

ragas adapter note
------------------
ragas 0.4.x imports ``langchain_community.chat_models.vertexai.ChatVertexAI``
at module load time even when the Google Vertex provider is not used.  That
module is absent from the standard langchain-community wheel.  The
``_patch_ragas_langchain_community()`` helper stubs the missing module before
the first ragas import so the rest of the package loads cleanly.  This is
gated behind ``BEACON_RAGAS_JUDGE=1`` so offline test runs never touch ragas.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from beacon.answer.generate import LlmClient, run_answer
from beacon.models import EvidenceBundle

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

# ---------------------------------------------------------------------------
# Schema: golden set
# ---------------------------------------------------------------------------

SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset({"1"})


@dataclass(frozen=True, slots=True)
class GoldenItem:
    """One entry in the golden question set.

    Attributes:
        id:                  Stable identifier (used as a key in scripted judges).
        question:            Natural-language question to put to the pipeline.
        ground_truth:        Reference answer (used as ``reference`` for
                             context_precision and context_recall scoring).
        expected_source_uri: The canonical source URI that should be cited in
                             a high-quality answer.  Informational only - the
                             gate does not enforce citation presence; the RAGAS
                             metrics handle quality measurement.
    """

    id: str
    question: str
    ground_truth: str
    expected_source_uri: str


@dataclass(frozen=True, slots=True)
class GoldenSet:
    """A loaded and validated golden question set.

    Attributes:
        schema_version: Version string from the JSON file (must be in
                        ``SUPPORTED_SCHEMA_VERSIONS``).
        description:    Human-readable description of the set.
        items:          Ordered list of golden items.
    """

    schema_version: str
    description: str
    items: tuple[GoldenItem, ...]


def load_golden_set(path: Path) -> GoldenSet:
    """Load and validate a golden question set from a JSON file.

    The JSON must have the shape::

        {
            "schema_version": "1",
            "description": "...",
            "items": [
                {
                    "id": "q01",
                    "question": "...",
                    "ground_truth": "...",
                    "expected_source_uri": "..."
                },
                ...
            ]
        }

    Args:
        path: Absolute or relative path to the golden set JSON file.

    Returns:
        Validated ``GoldenSet`` instance.

    Raises:
        ValueError: If the schema version is unsupported or required fields
                    are missing.
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    version = str(raw.get("schema_version", ""))
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported golden-set schema version {version!r}. "
            f"Supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
        )
    description = str(raw.get("description", ""))
    raw_items: list[dict[str, Any]] = raw.get("items", [])
    items = []
    for raw_item in raw_items:
        for key in ("id", "question", "ground_truth", "expected_source_uri"):
            if key not in raw_item:
                raise ValueError(
                    f"Golden item missing required field {key!r}: {raw_item!r}"
                )
        items.append(
            GoldenItem(
                id=str(raw_item["id"]),
                question=str(raw_item["question"]),
                ground_truth=str(raw_item["ground_truth"]),
                expected_source_uri=str(raw_item["expected_source_uri"]),
            )
        )
    return GoldenSet(
        schema_version=version,
        description=description,
        items=tuple(items),
    )


# ---------------------------------------------------------------------------
# Evaluation record
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EvalRecord:
    """One row in the evaluation dataset, produced by the dataset builder.

    Attributes:
        golden_item:       The source golden item for this evaluation.
        answer_text:       The pipeline answer (empty string on abstention).
        retrieved_contexts: Ordered list of full chunk texts from the evidence
                            bundle (primary HIT texts only, in label order).
        abstained:         Whether the pipeline abstained for this question.
        uncited_answer:    True when the answer contains no [S#] citation
                           markers.  Mirrors ``AnswerDiagnostics.uncited_answer``.
        bundle:            The raw evidence bundle (for downstream inspection).
    """

    golden_item: GoldenItem
    answer_text: str
    retrieved_contexts: tuple[str, ...]
    abstained: bool
    uncited_answer: bool
    bundle: EvidenceBundle


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------


def build_eval_dataset(
    golden_set: GoldenSet,
    *,
    run_search: Callable[[str], EvidenceBundle],
    llm_client: LlmClient,
    model: str,
) -> list[EvalRecord]:
    """Build evaluation records by running the real pipeline over the golden set.

    For each golden item, ``run_search`` is called to produce an
    ``EvidenceBundle``, then ``run_answer`` is called with ``llm_client`` and
    ``model``.  This mirrors the production path exactly; only the LLM client
    and the search callable differ from live traffic.

    The ``run_search`` callable must have the signature::

        run_search(query_text: str) -> EvidenceBundle

    This abstraction decouples the builder from the specific Qdrant / StateDB
    wiring, which lets integration tests pass a fake retriever.

    Args:
        golden_set:   Loaded golden set to evaluate.
        run_search:   Callable that takes a query string and returns an
                      ``EvidenceBundle``.  Must not perform any LLM calls.
        llm_client:   Single-call LLM client (``LlmClient`` Protocol).  The
                      builder invokes it at most once per golden item, matching
                      the one-call-per-answer contract from Task 03.3.
        model:        LiteLLM model name string passed to ``run_answer``.

    Returns:
        List of ``EvalRecord`` instances, one per golden item, in order.
    """
    from beacon.models import EvidenceRole

    records: list[EvalRecord] = []
    for item in golden_set.items:
        bundle: EvidenceBundle = run_search(item.question)
        answer_result = run_answer(
            bundle,
            item.question,
            llm_client,
            model=model,
        )
        # Collect full chunk texts for primary HIT evidence only (in label order).
        hit_texts = tuple(
            ev.text
            for ev in bundle.evidence
            if ev.role is EvidenceRole.HIT and ev.text
        )
        records.append(
            EvalRecord(
                golden_item=item,
                answer_text=answer_result.answer_text,
                retrieved_contexts=hit_texts,
                abstained=answer_result.abstained,
                uncited_answer=answer_result.diagnostics.uncited_answer,
                bundle=bundle,
            )
        )
    return records


# ---------------------------------------------------------------------------
# Metric judge seam
# ---------------------------------------------------------------------------


@dataclass
class PerSampleScores:
    """Per-sample metric scores from the judge.

    Attributes:
        faithfulness:      Score in [0, 1] - fraction of answer statements
                           that are grounded in the retrieved context.
        answer_relevancy:  Score in [0, 1] - how well the answer addresses
                           the question.
        context_precision: Score in [0, 1] - fraction of relevant contexts
                           among all retrieved contexts.
        context_recall:    Score in [0, 1] - fraction of ground-truth claims
                           that are covered by the retrieved contexts.
    """

    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float


class MetricJudge(Protocol):
    """Seam for the RAGAS metric judge.

    Both the offline ``ScriptedJudge`` (fake, deterministic) and the CI
    ``RagasJudge`` (real provider) implement this Protocol so the gate code
    is identical on both paths.
    """

    def score_sample(self, record: EvalRecord) -> PerSampleScores:
        """Compute all four metric scores for one evaluation record.

        Args:
            record: One evaluation record from the dataset builder.

        Returns:
            ``PerSampleScores`` with all four metric values in [0, 1].
        """
        ...


# ---------------------------------------------------------------------------
# Scripted (fake) judge for offline tests
# ---------------------------------------------------------------------------


class ScriptedJudge:
    """Deterministic fake judge for offline evaluation tests.

    Returns pre-scripted per-metric scores keyed by question id.  Questions
    whose id is not in the script table receive ``default_score`` for all
    metrics.  This makes gate logic and report shapes byte-stable with zero
    network access.

    Args:
        scores:        Dict mapping question id to ``PerSampleScores``.
        default_score: Score assigned to unmapped questions (default 0.8).

    Example::

        judge = ScriptedJudge(
            scores={
                "q01": PerSampleScores(
                    faithfulness=0.9,
                    answer_relevancy=0.85,
                    context_precision=0.8,
                    context_recall=0.75,
                ),
            },
            default_score=0.8,
        )
    """

    def __init__(
        self,
        scores: dict[str, PerSampleScores] | None = None,
        default_score: float = 0.8,
    ) -> None:
        self._scores: dict[str, PerSampleScores] = scores or {}
        self._default = default_score

    def score_sample(self, record: EvalRecord) -> PerSampleScores:
        """Return the scripted score for the record's question id.

        Args:
            record: Evaluation record (``record.golden_item.id`` is the key).

        Returns:
            Pre-scripted ``PerSampleScores`` or default scores.
        """
        if record.golden_item.id in self._scores:
            return self._scores[record.golden_item.id]
        return PerSampleScores(
            faithfulness=self._default,
            answer_relevancy=self._default,
            context_precision=self._default,
            context_recall=self._default,
        )


# ---------------------------------------------------------------------------
# Real ragas judge (CI path, gated by BEACON_RAGAS_JUDGE=1)
# ---------------------------------------------------------------------------


def _patch_ragas_langchain_community() -> None:
    """Stub the missing langchain_community.chat_models.vertexai module.

    ragas 0.4.x imports ``ChatVertexAI`` from this module at package load
    time regardless of whether the Vertex AI provider is used.  The module
    is absent from the standard langchain-community wheel so the import
    raises ``ModuleNotFoundError``.  We pre-inject a minimal stub so the rest
    of ragas loads cleanly.  This is safe because we never instantiate
    ``ChatVertexAI`` in the beacon evaluation harness.
    """
    import types

    mod_name = "langchain_community.chat_models.vertexai"
    if mod_name not in sys.modules:
        stub = types.ModuleType(mod_name)
        stub.ChatVertexAI = type("ChatVertexAI", (), {})  # type: ignore[attr-defined]
        sys.modules[mod_name] = stub
    llms_name = "langchain_community.llms.vertexai"
    if llms_name not in sys.modules:
        stub2 = types.ModuleType(llms_name)
        stub2.VertexAI = type("VertexAI", (), {})  # type: ignore[attr-defined]
        sys.modules[llms_name] = stub2


class RagasJudge:
    """Real RAGAS judge backed by an injected LLM (CI path only).

    Wraps the four ragas 0.4.x ``SingleTurnMetric`` classes with a caller-
    supplied ``llm`` object (``InstructorBaseRagasLLM`` from
    ``ragas.llms.base``) so all judge traffic flows through one explicitly
    configured provider client.  No ambient env magic occurs: the ragas
    LLM wrapper is injected, not discovered from environment variables.

    The constructor patches the broken langchain_community import before
    ragas loads.

    Args:
        llm: An ``InstructorBaseRagasLLM`` instance produced by
             ``ragas.llms.llm_factory`` or equivalent.  All four metrics
             share this judge.

    Raises:
        ImportError: If ragas or its required dependencies are not installed.
    """

    def __init__(self, llm: Any) -> None:
        _patch_ragas_langchain_community()

        from ragas.metrics._answer_relevance import AnswerRelevancy
        from ragas.metrics._context_precision import ContextPrecision
        from ragas.metrics._context_recall import ContextRecall
        from ragas.metrics._faithfulness import Faithfulness

        self._faithfulness = Faithfulness(llm=llm)
        self._answer_relevancy = AnswerRelevancy(llm=llm)
        self._context_precision = ContextPrecision(llm=llm)
        self._context_recall = ContextRecall(llm=llm)

    def score_sample(self, record: EvalRecord) -> PerSampleScores:
        """Score one record using all four ragas metrics.

        Each metric calls ``single_turn_score`` synchronously.  ragas handles
        the underlying async event-loop bridging internally.

        Args:
            record: Evaluation record produced by the dataset builder.

        Returns:
            ``PerSampleScores`` with all four metric values.
        """
        from ragas.dataset_schema import SingleTurnSample

        sample = SingleTurnSample(
            user_input=record.golden_item.question,
            response=record.answer_text if record.answer_text else "(abstained)",
            retrieved_contexts=list(record.retrieved_contexts) or ["(no context)"],
            reference=record.golden_item.ground_truth,
        )
        return PerSampleScores(
            faithfulness=self._faithfulness.single_turn_score(sample),
            answer_relevancy=self._answer_relevancy.single_turn_score(sample),
            context_precision=self._context_precision.single_turn_score(sample),
            context_recall=self._context_recall.single_turn_score(sample),
        )


# ---------------------------------------------------------------------------
# Metric runner
# ---------------------------------------------------------------------------


def run_metrics(
    records: Sequence[EvalRecord],
    judge: MetricJudge,
) -> list[tuple[EvalRecord, PerSampleScores]]:
    """Score all evaluation records with the given judge.

    Args:
        records: Evaluation records from ``build_eval_dataset``.
        judge:   Metric judge (``ScriptedJudge`` offline, ``RagasJudge`` in CI).

    Returns:
        List of ``(EvalRecord, PerSampleScores)`` pairs in input order.
    """
    return [(rec, judge.score_sample(rec)) for rec in records]


# ---------------------------------------------------------------------------
# Threshold gate and report
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GateThresholds:
    """Minimum acceptable mean metric scores for the golden-set gate.

    All thresholds are in [0, 1].  A mean score at or above the threshold
    passes.  Default values are conservative starting points; tighten them
    incrementally as the corpus and pipeline mature.

    Attributes:
        faithfulness:      Minimum mean faithfulness (default 0.5).
        answer_relevancy:  Minimum mean answer relevancy (default 0.5).
        context_precision: Minimum mean context precision (default 0.5).
        context_recall:    Minimum mean context recall (default 0.5).
    """

    faithfulness: float = 0.5
    answer_relevancy: float = 0.5
    context_precision: float = 0.5
    context_recall: float = 0.5


@dataclass
class MetricSummary:
    """Aggregated result for one metric across all questions.

    Attributes:
        name:       Metric name (e.g. ``"faithfulness"``).
        mean_score: Arithmetic mean over all per-question scores.
        threshold:  Minimum acceptable mean from ``GateThresholds``.
        passed:     True when ``mean_score >= threshold``.
        per_question: Per-question scores keyed by question id.
    """

    name: str
    mean_score: float
    threshold: float
    passed: bool
    per_question: dict[str, float] = field(default_factory=dict)


@dataclass
class GateReport:
    """Full evaluation gate report.

    The gate fails when ``passed`` is False, which occurs when any of the
    four metrics has a mean score below its threshold.

    Attributes:
        passed:          True when all four metric means meet their thresholds.
        metrics:         Per-metric summaries keyed by metric name.
        failing_metrics: Names of metrics that did not meet their threshold.
        uncited_count:   Number of questions where the pipeline produced a
                         non-abstained answer with zero [S#] citation markers.
        total_questions: Total number of evaluated questions.
        abstained_count: Number of questions where the pipeline abstained.
    """

    passed: bool
    metrics: dict[str, MetricSummary]
    failing_metrics: list[str]
    uncited_count: int
    total_questions: int
    abstained_count: int


def run_gate(
    scored: Sequence[tuple[EvalRecord, PerSampleScores]],
    thresholds: GateThresholds | None = None,
) -> GateReport:
    """Aggregate scored records and apply the threshold gate.

    Args:
        scored:     Output of ``run_metrics``: a sequence of
                    ``(EvalRecord, PerSampleScores)`` pairs.
        thresholds: Threshold configuration (defaults to ``GateThresholds()``).

    Returns:
        ``GateReport`` with ``passed=True`` if and only if all metric means
        meet their respective thresholds.
    """
    if thresholds is None:
        thresholds = GateThresholds()

    metric_names = (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    )
    per_question: dict[str, dict[str, float]] = {m: {} for m in metric_names}
    uncited_count = 0
    abstained_count = 0

    for record, scores in scored:
        qid = record.golden_item.id
        per_question["faithfulness"][qid] = scores.faithfulness
        per_question["answer_relevancy"][qid] = scores.answer_relevancy
        per_question["context_precision"][qid] = scores.context_precision
        per_question["context_recall"][qid] = scores.context_recall
        if record.uncited_answer:
            uncited_count += 1
        if record.abstained:
            abstained_count += 1

    total = len(scored)

    metric_summaries: dict[str, MetricSummary] = {}
    failing: list[str] = []

    threshold_map = {
        "faithfulness": thresholds.faithfulness,
        "answer_relevancy": thresholds.answer_relevancy,
        "context_precision": thresholds.context_precision,
        "context_recall": thresholds.context_recall,
    }

    for name in metric_names:
        scores_list = list(per_question[name].values())
        mean = sum(scores_list) / len(scores_list) if scores_list else 0.0
        thresh = threshold_map[name]
        passed = mean >= thresh
        if not passed:
            failing.append(name)
        metric_summaries[name] = MetricSummary(
            name=name,
            mean_score=mean,
            threshold=thresh,
            passed=passed,
            per_question=per_question[name],
        )

    return GateReport(
        passed=len(failing) == 0,
        metrics=metric_summaries,
        failing_metrics=failing,
        uncited_count=uncited_count,
        total_questions=total,
        abstained_count=abstained_count,
    )
