"""Tests for the RAGAS golden-set evaluation harness (Task 06.1).

Coverage
--------
- Golden-set loader: schema validation, missing-field errors, version guard.
- Dataset builder: injected fake retriever + counting LLM client, one-call-
  per-answer contract, uncited_answer flag propagation.
- Metric runner: ScriptedJudge produces per-sample scores; the runner pairs
  each record with its scores.
- Threshold gate: passes when all means meet thresholds; fails and names the
  failing metric when any mean is below its threshold.
- Report shape: all fields present and correct types.
- Guarded real-judge test: runs against the four ragas SingleTurnMetric
  classes when BEACON_RAGAS_JUDGE=1 is set (CI-only).

The fake retriever and counting LLM client mirror the patterns established in
``tests/beacon/integration/test_grounded_answer.py`` so the one-call-per-
answer contract is enforced by the same counting mechanism.

Import contract: importing this module must not import ragas. The
``BEACON_RAGAS_JUDGE``-gated test is the only place ragas may be loaded.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from beacon.answer.generate import LlmResponse
from beacon.evals.ragas_gates import (
    EvalRecord,
    GateReport,
    GateThresholds,
    GoldenItem,
    GoldenSet,
    MetricSummary,
    PerSampleScores,
    ScriptedJudge,
    build_eval_dataset,
    load_golden_set,
    run_gate,
    run_metrics,
)
from beacon.models import BudgetRecap, Evidence, EvidenceBundle, EvidenceRole, Snippet

GOLDEN_SET_PATH = (
    Path(__file__).parent.parent / "fixtures" / "golden" / "golden_set.json"
)

# ---------------------------------------------------------------------------
# Helpers: minimal fake retriever and counting LLM client
# ---------------------------------------------------------------------------


def _minimal_snippet(text: str, *, source_uri: str = "fixture://corpus/python.md") -> Snippet:
    return Snippet(
        text=text,
        source_uri=source_uri,
        title="Test Doc",
        heading_path=["Test Doc"],
        locator="Test Doc",
        chunk_id="abc" + "0" * 61,
        char_start=0,
        char_end=len(text),
    )


def _minimal_bundle(text: str = "Python uses the GIL for thread safety.") -> EvidenceBundle:
    ev = Evidence(
        chunk_id="abc" + "0" * 61,
        label="S1",
        role=EvidenceRole.HIT,
        score=0.9,
        snippet=_minimal_snippet(text),
        text=text,
    )
    return EvidenceBundle(
        evidence=[ev],
        recap=BudgetRecap(
            requested=1,
            packed=1,
            skipped=0,
            tokens_packed=len(text) // 4,
            token_budget=8192,
        ),
    )


def _empty_bundle() -> EvidenceBundle:
    """Bundle with no evidence - triggers pre-abstention."""
    return EvidenceBundle(
        evidence=[],
        recap=BudgetRecap(
            requested=0,
            packed=0,
            skipped=0,
            tokens_packed=0,
            token_budget=8192,
        ),
    )


class CountingLlmClient:
    """Counts how many times complete() is called and returns a scripted response."""

    def __init__(self, text: str = "The GIL prevents true parallelism [S1].") -> None:
        self._text = text
        self.call_count = 0

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LlmResponse:
        self.call_count += 1
        return LlmResponse(text=self._text, input_tokens=20, output_tokens=15)


# ---------------------------------------------------------------------------
# Golden-set loader tests
# ---------------------------------------------------------------------------


class TestLoadGoldenSet:
    def test_loads_fixture_golden_set(self) -> None:
        gs = load_golden_set(GOLDEN_SET_PATH)
        assert isinstance(gs, GoldenSet)
        assert gs.schema_version == "1"
        assert len(gs.items) >= 8

    def test_all_items_have_required_fields(self) -> None:
        gs = load_golden_set(GOLDEN_SET_PATH)
        for item in gs.items:
            assert isinstance(item, GoldenItem)
            assert item.id
            assert item.question
            assert item.ground_truth
            assert item.expected_source_uri

    def test_items_are_tuple_of_golden_items(self) -> None:
        gs = load_golden_set(GOLDEN_SET_PATH)
        assert isinstance(gs.items, tuple)
        assert all(isinstance(i, GoldenItem) for i in gs.items)

    def test_unsupported_schema_version_raises(self, tmp_path: Path) -> None:
        bad = {
            "schema_version": "999",
            "description": "bad",
            "items": [],
        }
        p = tmp_path / "bad.json"
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="schema version"):
            load_golden_set(p)

    def test_missing_field_raises(self, tmp_path: Path) -> None:
        bad = {
            "schema_version": "1",
            "description": "bad",
            "items": [
                {"id": "q01", "question": "foo"},  # missing ground_truth and expected_source_uri
            ],
        }
        p = tmp_path / "bad.json"
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="missing required field"):
            load_golden_set(p)

    def test_empty_items_list_is_valid(self, tmp_path: Path) -> None:
        good: dict[str, Any] = {
            "schema_version": "1",
            "description": "empty but valid",
            "items": [],
        }
        p = tmp_path / "empty.json"
        p.write_text(json.dumps(good))
        gs = load_golden_set(p)
        assert len(gs.items) == 0


# ---------------------------------------------------------------------------
# Dataset builder tests
# ---------------------------------------------------------------------------


class TestBuildEvalDataset:
    def _make_golden_set(self, n: int = 3) -> GoldenSet:
        items = tuple(
            GoldenItem(
                id=f"q{i:02d}",
                question=f"What is topic {i}?",
                ground_truth=f"Topic {i} is important.",
                expected_source_uri=f"fixture://corpus/doc{i}.md",
            )
            for i in range(1, n + 1)
        )
        return GoldenSet(schema_version="1", description="mini", items=items)

    def test_produces_one_record_per_golden_item(self) -> None:
        gs = self._make_golden_set(3)
        client = CountingLlmClient()
        records = build_eval_dataset(
            gs,
            run_search=lambda q: _minimal_bundle(f"context for {q}"),
            llm_client=client,
            model="fake-model",
        )
        assert len(records) == 3

    def test_records_are_eval_record_instances(self) -> None:
        gs = self._make_golden_set(2)
        client = CountingLlmClient()
        records = build_eval_dataset(
            gs,
            run_search=lambda q: _minimal_bundle(),
            llm_client=client,
            model="fake-model",
        )
        assert all(isinstance(r, EvalRecord) for r in records)

    def test_exactly_one_llm_call_per_question(self) -> None:
        gs = self._make_golden_set(4)
        client = CountingLlmClient()
        build_eval_dataset(
            gs,
            run_search=lambda q: _minimal_bundle(),
            llm_client=client,
            model="fake-model",
        )
        assert client.call_count == 4

    def test_zero_llm_calls_on_pre_abstention(self) -> None:
        """When the bundle is empty every question pre-abstains with zero calls."""
        gs = self._make_golden_set(3)
        client = CountingLlmClient()
        records = build_eval_dataset(
            gs,
            run_search=lambda q: _empty_bundle(),
            llm_client=client,
            model="fake-model",
        )
        assert client.call_count == 0
        assert all(r.abstained for r in records)

    def test_retrieved_contexts_contain_hit_text(self) -> None:
        gs = self._make_golden_set(1)
        client = CountingLlmClient()
        records = build_eval_dataset(
            gs,
            run_search=lambda q: _minimal_bundle("the GIL protects Python objects"),
            llm_client=client,
            model="fake-model",
        )
        assert records[0].retrieved_contexts == ("the GIL protects Python objects",)

    def test_uncited_answer_flag_false_when_citation_present(self) -> None:
        gs = self._make_golden_set(1)
        # Response includes [S1] so uncited_answer should be False.
        client = CountingLlmClient("The answer involves the GIL [S1].")
        records = build_eval_dataset(
            gs,
            run_search=lambda q: _minimal_bundle(),
            llm_client=client,
            model="fake-model",
        )
        assert records[0].uncited_answer is False

    def test_uncited_answer_flag_true_when_no_citation(self) -> None:
        gs = self._make_golden_set(1)
        # Response has no [S#] markers.
        client = CountingLlmClient("The answer involves the GIL.")
        records = build_eval_dataset(
            gs,
            run_search=lambda q: _minimal_bundle(),
            llm_client=client,
            model="fake-model",
        )
        assert records[0].uncited_answer is True

    def test_golden_item_preserved_in_record(self) -> None:
        gs = self._make_golden_set(2)
        client = CountingLlmClient()
        records = build_eval_dataset(
            gs,
            run_search=lambda q: _minimal_bundle(),
            llm_client=client,
            model="fake-model",
        )
        for record, item in zip(records, gs.items, strict=True):
            assert record.golden_item is item


# ---------------------------------------------------------------------------
# Metric runner tests
# ---------------------------------------------------------------------------


class TestRunMetrics:
    def _make_record(self, qid: str) -> EvalRecord:
        item = GoldenItem(
            id=qid,
            question="What is the GIL?",
            ground_truth="A mutex protecting Python objects.",
            expected_source_uri="fixture://corpus/python.md",
        )
        return EvalRecord(
            golden_item=item,
            answer_text="The GIL is a mutex [S1].",
            retrieved_contexts=("The GIL protects access to Python objects.",),
            abstained=False,
            uncited_answer=False,
            bundle=_minimal_bundle(),
        )

    def test_run_metrics_returns_one_pair_per_record(self) -> None:
        records = [self._make_record(f"q{i:02d}") for i in range(5)]
        judge = ScriptedJudge(default_score=0.8)
        scored = run_metrics(records, judge)
        assert len(scored) == 5

    def test_each_pair_links_correct_record(self) -> None:
        records = [self._make_record(f"q{i:02d}") for i in range(3)]
        judge = ScriptedJudge(default_score=0.7)
        scored = run_metrics(records, judge)
        for (rec, _scores), original in zip(scored, records, strict=True):
            assert rec is original

    def test_scripted_judge_returns_preset_scores(self) -> None:
        expected = PerSampleScores(
            faithfulness=0.95,
            answer_relevancy=0.88,
            context_precision=0.72,
            context_recall=0.65,
        )
        judge = ScriptedJudge(scores={"q01": expected}, default_score=0.5)
        record = self._make_record("q01")
        scored = run_metrics([record], judge)
        _rec, scores = scored[0]
        assert scores.faithfulness == 0.95
        assert scores.answer_relevancy == 0.88
        assert scores.context_precision == 0.72
        assert scores.context_recall == 0.65

    def test_scripted_judge_uses_default_for_unmapped_id(self) -> None:
        judge = ScriptedJudge(scores={}, default_score=0.6)
        record = self._make_record("unknown_id")
        scored = run_metrics([record], judge)
        _, scores = scored[0]
        assert scores.faithfulness == 0.6
        assert scores.answer_relevancy == 0.6
        assert scores.context_precision == 0.6
        assert scores.context_recall == 0.6


# ---------------------------------------------------------------------------
# Threshold gate tests
# ---------------------------------------------------------------------------


def _make_scored(
    n: int = 5,
    *,
    faithfulness: float = 0.8,
    answer_relevancy: float = 0.8,
    context_precision: float = 0.8,
    context_recall: float = 0.8,
) -> list[tuple[EvalRecord, PerSampleScores]]:
    """Build n identical scored records for gate testing."""
    pairs = []
    for i in range(n):
        item = GoldenItem(
            id=f"q{i:02d}",
            question=f"Question {i}?",
            ground_truth=f"Answer {i}.",
            expected_source_uri="fixture://corpus/test.md",
        )
        rec = EvalRecord(
            golden_item=item,
            answer_text=f"Answer {i} [S1].",
            retrieved_contexts=(f"Context {i}.",),
            abstained=False,
            uncited_answer=False,
            bundle=_minimal_bundle(),
        )
        scores = PerSampleScores(
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy,
            context_precision=context_precision,
            context_recall=context_recall,
        )
        pairs.append((rec, scores))
    return pairs


class TestRunGate:
    def test_passes_when_all_means_meet_thresholds(self) -> None:
        scored = _make_scored(5, faithfulness=0.8)
        report = run_gate(scored, GateThresholds(faithfulness=0.7))
        assert report.passed is True

    def test_fails_when_faithfulness_below_threshold(self) -> None:
        scored = _make_scored(5, faithfulness=0.4)
        report = run_gate(scored, GateThresholds(faithfulness=0.5))
        assert report.passed is False
        assert "faithfulness" in report.failing_metrics

    def test_fails_when_answer_relevancy_below_threshold(self) -> None:
        scored = _make_scored(5, answer_relevancy=0.3)
        report = run_gate(scored, GateThresholds(answer_relevancy=0.6))
        assert report.passed is False
        assert "answer_relevancy" in report.failing_metrics

    def test_fails_when_context_precision_below_threshold(self) -> None:
        scored = _make_scored(5, context_precision=0.2)
        report = run_gate(scored, GateThresholds(context_precision=0.5))
        assert report.passed is False
        assert "context_precision" in report.failing_metrics

    def test_fails_when_context_recall_below_threshold(self) -> None:
        scored = _make_scored(5, context_recall=0.1)
        report = run_gate(scored, GateThresholds(context_recall=0.5))
        assert report.passed is False
        assert "context_recall" in report.failing_metrics

    def test_fails_and_names_multiple_failing_metrics(self) -> None:
        scored = _make_scored(3, faithfulness=0.2, context_recall=0.1)
        thresholds = GateThresholds(faithfulness=0.5, context_recall=0.5)
        report = run_gate(scored, thresholds)
        assert report.passed is False
        assert "faithfulness" in report.failing_metrics
        assert "context_recall" in report.failing_metrics

    def test_total_questions_matches_input(self) -> None:
        scored = _make_scored(7)
        report = run_gate(scored)
        assert report.total_questions == 7

    def test_abstained_count_tracked(self) -> None:
        pairs = []
        for i in range(4):
            item = GoldenItem(
                id=f"q{i:02d}",
                question="Q?",
                ground_truth="A.",
                expected_source_uri="fixture://x.md",
            )
            rec = EvalRecord(
                golden_item=item,
                answer_text="",
                retrieved_contexts=(),
                abstained=(i < 2),  # first two abstained
                uncited_answer=False,
                bundle=_empty_bundle(),
            )
            pairs.append((rec, PerSampleScores(0.8, 0.8, 0.8, 0.8)))
        report = run_gate(pairs)
        assert report.abstained_count == 2

    def test_uncited_count_tracked(self) -> None:
        pairs = []
        for i in range(6):
            item = GoldenItem(
                id=f"q{i:02d}",
                question="Q?",
                ground_truth="A.",
                expected_source_uri="fixture://x.md",
            )
            rec = EvalRecord(
                golden_item=item,
                answer_text="answer",
                retrieved_contexts=("ctx",),
                abstained=False,
                uncited_answer=(i % 2 == 0),  # 3 uncited
                bundle=_minimal_bundle(),
            )
            pairs.append((rec, PerSampleScores(0.8, 0.8, 0.8, 0.8)))
        report = run_gate(pairs)
        assert report.uncited_count == 3


# ---------------------------------------------------------------------------
# Report shape tests
# ---------------------------------------------------------------------------


class TestGateReportShape:
    def test_report_is_gate_report_instance(self) -> None:
        report = run_gate(_make_scored(3))
        assert isinstance(report, GateReport)

    def test_metrics_dict_has_all_four_keys(self) -> None:
        report = run_gate(_make_scored(3))
        assert set(report.metrics.keys()) == {
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
        }

    def test_metric_summary_has_expected_fields(self) -> None:
        report = run_gate(_make_scored(3))
        for name, summary in report.metrics.items():
            assert isinstance(summary, MetricSummary)
            assert summary.name == name
            assert 0.0 <= summary.mean_score <= 1.0
            assert isinstance(summary.passed, bool)
            assert isinstance(summary.per_question, dict)

    def test_per_question_scores_keyed_by_question_id(self) -> None:
        scored = _make_scored(3)
        report = run_gate(scored)
        for _name, summary in report.metrics.items():
            assert set(summary.per_question.keys()) == {"q00", "q01", "q02"}

    def test_failing_metrics_empty_when_all_pass(self) -> None:
        report = run_gate(_make_scored(3))
        assert report.failing_metrics == []

    def test_mean_score_correct(self) -> None:
        # Build records with non-uniform scores to verify mean calculation.
        item_a = GoldenItem("a", "Q?", "A.", "fixture://x.md")
        item_b = GoldenItem("b", "Q?", "A.", "fixture://x.md")
        rec_a = EvalRecord(item_a, "ans [S1].", ("ctx",), False, False, _minimal_bundle())
        rec_b = EvalRecord(item_b, "ans [S1].", ("ctx",), False, False, _minimal_bundle())
        scored = [
            (rec_a, PerSampleScores(faithfulness=1.0, answer_relevancy=0.8,
                                    context_precision=0.6, context_recall=0.4)),
            (rec_b, PerSampleScores(faithfulness=0.5, answer_relevancy=0.2,
                                    context_precision=0.8, context_recall=0.6)),
        ]
        report = run_gate(scored, GateThresholds(faithfulness=0.0, answer_relevancy=0.0,
                                                  context_precision=0.0, context_recall=0.0))
        assert abs(report.metrics["faithfulness"].mean_score - 0.75) < 1e-9
        assert abs(report.metrics["answer_relevancy"].mean_score - 0.5) < 1e-9
        assert abs(report.metrics["context_precision"].mean_score - 0.7) < 1e-9
        assert abs(report.metrics["context_recall"].mean_score - 0.5) < 1e-9


# ---------------------------------------------------------------------------
# Import contract: importing beacon.evals must not import ragas
# ---------------------------------------------------------------------------


class TestImportContract:
    def test_importing_beacon_evals_does_not_import_ragas(self) -> None:
        """The evals package must never pull ragas into the base import graph.

        ragas is heavy and has broken transitive imports in some environments.
        It is loaded lazily only inside RagasJudge.__init__.

        This check runs in a fresh subprocess so that a ragas import pulled in
        by other tests earlier in the session can neither mask a regression
        nor false-fail the check.
        """
        probe = (
            "import sys\n"
            "import beacon\n"
            "import beacon.evals\n"
            "loaded = sorted(m for m in sys.modules if m.startswith('ragas'))\n"
            "assert not loaded, f'ragas leaked into sys.modules: {loaded}'\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, (
            "importing beacon and beacon.evals must not import ragas:\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )


# ---------------------------------------------------------------------------
# End-to-end offline path with ScriptedJudge over the fixture golden set
# ---------------------------------------------------------------------------


class TestEndToEndOfflinePath:
    """Run the complete loader -> builder -> runner -> gate pipeline offline."""

    def _make_search_fn(self) -> Any:
        """Return a fake retriever that always returns the same bundle."""

        def run_search(query_text: str) -> EvidenceBundle:
            return _minimal_bundle(
                f"Relevant context for: {query_text[:40]}"
            )

        return run_search

    def test_full_offline_pipeline_passes_gate(self) -> None:
        gs = load_golden_set(GOLDEN_SET_PATH)
        client = CountingLlmClient("The answer is here [S1].")

        records = build_eval_dataset(
            gs,
            run_search=self._make_search_fn(),
            llm_client=client,
            model="fake-model",
        )
        assert len(records) == len(gs.items)
        assert client.call_count == len(gs.items)

        # All scripted scores are 0.8; thresholds at 0.5 -> gate passes.
        judge = ScriptedJudge(default_score=0.8)
        scored = run_metrics(records, judge)
        report = run_gate(scored, GateThresholds(
            faithfulness=0.5,
            answer_relevancy=0.5,
            context_precision=0.5,
            context_recall=0.5,
        ))
        assert report.passed is True
        assert report.total_questions == len(gs.items)

    def test_full_offline_pipeline_fails_gate_on_low_score(self) -> None:
        gs = load_golden_set(GOLDEN_SET_PATH)
        client = CountingLlmClient("The answer is here [S1].")

        records = build_eval_dataset(
            gs,
            run_search=self._make_search_fn(),
            llm_client=client,
            model="fake-model",
        )

        # All scripted scores are 0.3; threshold at 0.5 -> gate fails.
        judge = ScriptedJudge(default_score=0.3)
        scored = run_metrics(records, judge)
        report = run_gate(scored, GateThresholds(
            faithfulness=0.5,
            answer_relevancy=0.5,
            context_precision=0.5,
            context_recall=0.5,
        ))
        assert report.passed is False
        assert len(report.failing_metrics) == 4


# ---------------------------------------------------------------------------
# Guarded real-judge test (BEACON_RAGAS_JUDGE=1 required)
# ---------------------------------------------------------------------------


@pytest.mark.evaluation
@pytest.mark.skipif(
    os.environ.get("BEACON_RAGAS_JUDGE") != "1",
    reason=(
        "Real RAGAS judge requires a live LLM provider and the "
        "BEACON_RAGAS_JUDGE=1 environment variable. Set it in CI with a "
        "configured provider secret (e.g. OPENAI_API_KEY) to exercise the "
        "real judge path."
    ),
)
class TestRealJudge:
    """Real-judge path: exercises RagasJudge over a single question.

    This test requires BEACON_RAGAS_JUDGE=1 and a valid provider key
    configured as an environment variable (e.g. OPENAI_API_KEY for the
    default OpenAI provider).  It is skipped in all offline environments.
    """

    def test_real_judge_scores_single_question(self) -> None:
        from openai import OpenAI

        from beacon.evals.ragas_gates import RagasJudge

        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            pytest.skip("OPENAI_API_KEY not set; cannot run real judge test")

        from ragas.llms import llm_factory

        client = OpenAI(api_key=api_key)
        llm = llm_factory("gpt-4o-mini", provider="openai", client=client)
        judge = RagasJudge(llm=llm)

        item = GoldenItem(
            id="q01",
            question="What is the Global Interpreter Lock in Python?",
            ground_truth=(
                "The GIL is a mutex that protects access to Python objects, "
                "preventing multiple threads from executing Python bytecodes simultaneously."
            ),
            expected_source_uri="fixture://corpus/python.md",
        )
        record = EvalRecord(
            golden_item=item,
            answer_text=(
                "The Global Interpreter Lock (GIL) is a mutex that protects "
                "access to Python objects, preventing multiple native threads "
                "from executing Python bytecodes at once [S1]."
            ),
            retrieved_contexts=(
                "The GIL is a mutex that protects access to Python objects, "
                "preventing multiple threads from executing Python bytecodes simultaneously.",
            ),
            abstained=False,
            uncited_answer=False,
            bundle=_minimal_bundle(
                "The GIL is a mutex that protects access to Python objects."
            ),
        )

        scored = run_metrics([record], judge)
        assert len(scored) == 1
        _, scores = scored[0]

        # All scores should be in [0, 1] - we do not assert specific values
        # because real LLM scores vary; the gate test below handles thresholds.
        assert 0.0 <= scores.faithfulness <= 1.0
        assert 0.0 <= scores.answer_relevancy <= 1.0
        assert 0.0 <= scores.context_precision <= 1.0
        assert 0.0 <= scores.context_recall <= 1.0

        report = run_gate(scored, GateThresholds(
            faithfulness=0.5,
            answer_relevancy=0.5,
            context_precision=0.5,
            context_recall=0.5,
        ))
        assert isinstance(report, GateReport)
