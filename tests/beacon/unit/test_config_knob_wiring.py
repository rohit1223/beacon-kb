"""Tests that config knobs are actually wired - no silent no-ops."""
from __future__ import annotations

from beacon.config import AnswerSettings, BeaconSettings, RetrievalSettings


class TestDeadKnobbsDeleted:
    def test_retrieval_settings_has_no_parent_expansion_field(self) -> None:
        """RetrievalSettings.parent_expansion stays deleted until PARENT records land.

        Decision recorded in Task 06.2: re-adding the knob before
        ChunkKind.PARENT records are materialized would recreate a no-op
        config field (see ROADMAP).
        """
        assert not hasattr(RetrievalSettings(), "parent_expansion"), (
            "RetrievalSettings.parent_expansion was deleted (no-op knob); "
            "if you see this, the field was re-added without wiring."
        )


class TestRerankWired:
    """RetrievalSettings.rerank returned in Task 06.2, wired through the pipeline."""

    def test_retrieval_settings_has_rerank_field(self) -> None:
        settings = RetrievalSettings()
        assert hasattr(settings, "rerank")
        assert isinstance(settings.rerank, bool)

    def test_rerank_default_is_false(self) -> None:
        """The default must skip the rerank stage entirely (behavior preserving)."""
        assert RetrievalSettings().rerank is False

    def test_run_search_pipeline_accepts_rerank(self) -> None:
        """The knob is wired: run_search_pipeline exposes the rerank seam."""
        import inspect

        from beacon.retrieval.pipeline import run_search_pipeline

        params = inspect.signature(run_search_pipeline).parameters
        assert "rerank" in params
        assert params["rerank"].default is False
        assert "rerank_scorer" in params
        assert params["rerank_scorer"].default is None


class TestLlmTimeoutWired:
    def test_answer_settings_has_llm_timeout_s(self) -> None:
        """AnswerSettings must have llm_timeout_s with a sensible default."""
        settings = AnswerSettings()
        assert hasattr(settings, "llm_timeout_s")
        assert isinstance(settings.llm_timeout_s, float)
        assert settings.llm_timeout_s > 0

    def test_llm_timeout_default_is_60(self) -> None:
        assert AnswerSettings().llm_timeout_s == 60.0


class TestTopKDefault:
    def test_retrieval_top_k_default_is_10(self) -> None:
        assert RetrievalSettings().top_k == 10


class TestSafeDumpContainsLlmTimeout:
    def test_safe_dump_includes_llm_timeout_s(self) -> None:
        settings = BeaconSettings()
        dump = settings.safe_dump()
        assert "llm_timeout_s" in dump["answer"], (
            "safe_dump must include llm_timeout_s under 'answer'"
        )

    def test_safe_dump_includes_wired_knobs_and_excludes_deleted(self) -> None:
        settings = BeaconSettings()
        dump = settings.safe_dump()
        assert "rerank" in dump["retrieval"], (
            "safe_dump must include the wired 'rerank' knob (Task 06.2)"
        )
        assert "token_budget" in dump["retrieval"], (
            "safe_dump must include the wired 'token_budget' knob (Task 06.2)"
        )
        assert "max_input_tokens" in dump["answer"], (
            "safe_dump must include the wired 'max_input_tokens' knob (Task 06.2)"
        )
        assert "parent_expansion" not in dump["retrieval"], (
            "safe_dump must not include deleted 'parent_expansion' knob"
        )
