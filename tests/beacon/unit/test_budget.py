"""Unit tests for the investigate budget model (Task 05.1).

Coverage:
- Budget constructed from InvestigateSettings carries the correct dimensions.
- BudgetLedger.would_exceed_* methods compute the correct boolean per dimension.
- BudgetLedger.record_step and record_llm_call return new ledgers with correct counts.
- BudgetLedger.would_exceed_any detects step, call, and token exhaustion.
- BudgetLedger round-trips cleanly through to_dict / from_dict.
- BudgetedLlmClient refuses the call that would exceed max_llm_calls with zero
  underlying provider invocations (counting fake pattern).
- BudgetedLlmClient refuses the next call once recorded tokens reach or exceed
  max_total_tokens (post-hoc token guard), again with zero underlying calls;
  the call before the ceiling is reached still succeeds.
- BudgetedLlmClient records token usage on successful calls.
"""

from __future__ import annotations

import pytest

from beacon.answer.generate import LlmResponse
from beacon.config import InvestigateSettings
from beacon.errors import BeaconErrorKind, BudgetError
from beacon.investigate.budget import Budget, BudgetedLlmClient, BudgetLedger

# ---------------------------------------------------------------------------
# Counting fake
# ---------------------------------------------------------------------------


class CountingFakeLlmClient:
    """Minimal LlmClient fake that counts calls and returns a fixed response.

    Used to assert that the underlying provider is never contacted when the
    budget is exhausted.
    """

    def __init__(self, response: LlmResponse | None = None) -> None:
        self.call_count = 0
        self._response = response or LlmResponse(
            text="fake", input_tokens=10, output_tokens=5
        )

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LlmResponse:
        self.call_count += 1
        return self._response


def _fake_client(input_tokens: int = 10, output_tokens: int = 5) -> CountingFakeLlmClient:
    return CountingFakeLlmClient(
        LlmResponse(text="ok", input_tokens=input_tokens, output_tokens=output_tokens)
    )


def _budget(
    *,
    max_iterations: int = 5,
    max_llm_calls: int = 6,
    max_total_tokens: int = 32768,
    max_cost_usd: float = 0.05,
) -> Budget:
    return Budget(
        max_iterations=max_iterations,
        max_llm_calls=max_llm_calls,
        max_total_tokens=max_total_tokens,
        max_cost_usd=max_cost_usd,
    )


def _ledger(
    budget: Budget | None = None,
    *,
    steps: int = 0,
    llm_calls: int = 0,
    tokens: int = 0,
) -> BudgetLedger:
    return BudgetLedger(
        budget=budget or _budget(),
        steps_taken=steps,
        llm_calls_made=llm_calls,
        tokens_used=tokens,
    )


# ---------------------------------------------------------------------------
# Budget.from_settings
# ---------------------------------------------------------------------------


class TestBudgetFromSettings:
    def test_carries_max_iterations(self) -> None:
        settings = InvestigateSettings(max_iterations=3)
        budget = Budget.from_settings(settings)
        assert budget.max_iterations == 3

    def test_carries_max_llm_calls(self) -> None:
        settings = InvestigateSettings(max_llm_calls=4)
        budget = Budget.from_settings(settings)
        assert budget.max_llm_calls == 4

    def test_carries_max_total_tokens(self) -> None:
        settings = InvestigateSettings(max_total_tokens=16384)
        budget = Budget.from_settings(settings)
        assert budget.max_total_tokens == 16384

    def test_carries_max_cost_usd(self) -> None:
        settings = InvestigateSettings(max_cost_usd=0.10)
        budget = Budget.from_settings(settings)
        assert budget.max_cost_usd == pytest.approx(0.10)

    def test_budget_is_frozen(self) -> None:
        settings = InvestigateSettings()
        budget = Budget.from_settings(settings)
        with pytest.raises((AttributeError, TypeError)):
            budget.max_iterations = 99  # type: ignore[misc]


# ---------------------------------------------------------------------------
# BudgetLedger dimension guards
# ---------------------------------------------------------------------------


class TestLedgerWouldExceedIterations:
    def test_false_when_under_limit(self) -> None:
        ledger = _ledger(budget=_budget(max_iterations=5), steps=3)
        assert not ledger.would_exceed_iterations()

    def test_true_when_at_limit(self) -> None:
        # steps_taken == max_iterations means one more would exceed
        ledger = _ledger(budget=_budget(max_iterations=5), steps=5)
        assert ledger.would_exceed_iterations()

    def test_true_when_one_below_limit(self) -> None:
        # 4 + 1 = 5 which exceeds max of 4
        ledger = _ledger(budget=_budget(max_iterations=4), steps=4)
        assert ledger.would_exceed_iterations()

    def test_false_at_zero(self) -> None:
        ledger = _ledger(budget=_budget(max_iterations=1), steps=0)
        assert not ledger.would_exceed_iterations()


class TestLedgerWouldExceedLlmCalls:
    def test_false_when_under_limit(self) -> None:
        ledger = _ledger(budget=_budget(max_llm_calls=6), llm_calls=4)
        assert not ledger.would_exceed_llm_calls()

    def test_true_when_at_limit(self) -> None:
        ledger = _ledger(budget=_budget(max_llm_calls=6), llm_calls=6)
        assert ledger.would_exceed_llm_calls()

    def test_true_when_one_would_tip_over(self) -> None:
        ledger = _ledger(budget=_budget(max_llm_calls=3), llm_calls=3)
        assert ledger.would_exceed_llm_calls()


class TestLedgerWouldExceedTokens:
    def test_false_when_under_limit(self) -> None:
        ledger = _ledger(budget=_budget(max_total_tokens=1000), tokens=800)
        assert not ledger.would_exceed_tokens(100)

    def test_true_when_exactly_over(self) -> None:
        ledger = _ledger(budget=_budget(max_total_tokens=1000), tokens=800)
        assert ledger.would_exceed_tokens(201)

    def test_false_when_exactly_at_limit(self) -> None:
        # 800 + 200 = 1000 = max; not exceeded
        ledger = _ledger(budget=_budget(max_total_tokens=1000), tokens=800)
        assert not ledger.would_exceed_tokens(200)

    def test_true_when_one_over_limit(self) -> None:
        ledger = _ledger(budget=_budget(max_total_tokens=1000), tokens=800)
        assert ledger.would_exceed_tokens(201)

    def test_default_argument_false_below_ceiling(self) -> None:
        """With no estimate, the default asks whether the ceiling is reached."""
        ledger = _ledger(budget=_budget(max_total_tokens=1000), tokens=999)
        assert not ledger.would_exceed_tokens()

    def test_default_argument_true_at_ceiling(self) -> None:
        ledger = _ledger(budget=_budget(max_total_tokens=1000), tokens=1000)
        assert ledger.would_exceed_tokens()

    def test_default_argument_true_beyond_ceiling(self) -> None:
        """A first oversized call can overshoot; the guard must fire post-hoc."""
        ledger = _ledger(budget=_budget(max_total_tokens=100), tokens=200_000)
        assert ledger.would_exceed_tokens()


class TestLedgerWouldExceedAny:
    def test_false_when_nothing_exhausted(self) -> None:
        ledger = _ledger(budget=_budget(max_iterations=5, max_llm_calls=6), steps=2, llm_calls=3)
        assert not ledger.would_exceed_any()

    def test_true_when_steps_at_ceiling(self) -> None:
        ledger = _ledger(budget=_budget(max_iterations=5), steps=5)
        assert ledger.would_exceed_any()

    def test_true_when_llm_calls_at_ceiling(self) -> None:
        ledger = _ledger(budget=_budget(max_llm_calls=6), llm_calls=6)
        assert ledger.would_exceed_any()

    def test_true_when_tokens_at_ceiling(self) -> None:
        ledger = _ledger(budget=_budget(max_total_tokens=1000), tokens=1000)
        assert ledger.would_exceed_any()

    def test_true_when_tokens_beyond_ceiling(self) -> None:
        """Recorded tokens past the ceiling must trip routing exhaustion."""
        ledger = _ledger(budget=_budget(max_total_tokens=100), tokens=200_000)
        assert ledger.would_exceed_any()

    def test_false_when_tokens_just_below_ceiling(self) -> None:
        ledger = _ledger(budget=_budget(max_total_tokens=1000), tokens=999)
        assert not ledger.would_exceed_any()

    def test_true_when_both_at_ceiling(self) -> None:
        ledger = _ledger(budget=_budget(max_iterations=5, max_llm_calls=6), steps=5, llm_calls=6)
        assert ledger.would_exceed_any()


# ---------------------------------------------------------------------------
# BudgetLedger recording - immutability
# ---------------------------------------------------------------------------


class TestLedgerRecordStep:
    def test_returns_new_ledger(self) -> None:
        original = _ledger(steps=2)
        new = original.record_step()
        assert new is not original

    def test_increments_steps(self) -> None:
        original = _ledger(steps=2)
        new = original.record_step()
        assert new.steps_taken == 3

    def test_original_unchanged(self) -> None:
        original = _ledger(steps=2)
        original.record_step()
        assert original.steps_taken == 2

    def test_llm_calls_unchanged(self) -> None:
        original = _ledger(steps=2, llm_calls=3)
        new = original.record_step()
        assert new.llm_calls_made == 3

    def test_tokens_unchanged(self) -> None:
        original = _ledger(steps=2, tokens=500)
        new = original.record_step()
        assert new.tokens_used == 500


class TestLedgerRecordLlmCall:
    def test_returns_new_ledger(self) -> None:
        original = _ledger()
        resp = LlmResponse(text="x", input_tokens=10, output_tokens=5)
        new = original.record_llm_call(resp)
        assert new is not original

    def test_increments_llm_calls(self) -> None:
        original = _ledger(llm_calls=2)
        resp = LlmResponse(text="x", input_tokens=10, output_tokens=5)
        new = original.record_llm_call(resp)
        assert new.llm_calls_made == 3

    def test_accumulates_tokens(self) -> None:
        original = _ledger(tokens=100)
        resp = LlmResponse(text="x", input_tokens=10, output_tokens=5)
        new = original.record_llm_call(resp)
        assert new.tokens_used == 115

    def test_zero_token_response_still_increments_call_count(self) -> None:
        original = _ledger(llm_calls=0)
        resp = LlmResponse(text="", input_tokens=0, output_tokens=0)
        new = original.record_llm_call(resp)
        assert new.llm_calls_made == 1
        assert new.tokens_used == 0

    def test_steps_unchanged(self) -> None:
        original = _ledger(steps=3)
        resp = LlmResponse(text="x", input_tokens=10, output_tokens=5)
        new = original.record_llm_call(resp)
        assert new.steps_taken == 3


# ---------------------------------------------------------------------------
# BudgetLedger serialization
# ---------------------------------------------------------------------------


class TestLedgerSerialization:
    def test_round_trip_preserves_steps(self) -> None:
        original = _ledger(steps=3, llm_calls=2, tokens=500)
        restored = BudgetLedger.from_dict(original.to_dict())
        assert restored.steps_taken == 3

    def test_round_trip_preserves_llm_calls(self) -> None:
        original = _ledger(steps=3, llm_calls=2, tokens=500)
        restored = BudgetLedger.from_dict(original.to_dict())
        assert restored.llm_calls_made == 2

    def test_round_trip_preserves_tokens(self) -> None:
        original = _ledger(steps=3, llm_calls=2, tokens=500)
        restored = BudgetLedger.from_dict(original.to_dict())
        assert restored.tokens_used == 500

    def test_round_trip_preserves_budget_max_iterations(self) -> None:
        budget = _budget(max_iterations=7)
        original = _ledger(budget=budget)
        restored = BudgetLedger.from_dict(original.to_dict())
        assert restored.budget.max_iterations == 7

    def test_round_trip_preserves_budget_max_llm_calls(self) -> None:
        budget = _budget(max_llm_calls=9)
        original = _ledger(budget=budget)
        restored = BudgetLedger.from_dict(original.to_dict())
        assert restored.budget.max_llm_calls == 9

    def test_round_trip_preserves_budget_max_total_tokens(self) -> None:
        budget = _budget(max_total_tokens=65536)
        original = _ledger(budget=budget)
        restored = BudgetLedger.from_dict(original.to_dict())
        assert restored.budget.max_total_tokens == 65536

    def test_to_dict_is_json_serializable(self) -> None:
        import json
        original = _ledger(steps=1, llm_calls=1, tokens=50)
        json.dumps(original.to_dict())  # Should not raise


# ---------------------------------------------------------------------------
# BudgetedLlmClient
# ---------------------------------------------------------------------------


class TestBudgetedLlmClientRefusal:
    def test_raises_budget_error_when_llm_calls_exhausted(self) -> None:
        fake = _fake_client()
        # Set max_llm_calls=2, already used 2 calls
        budget = _budget(max_llm_calls=2)
        ledger = _ledger(budget=budget, llm_calls=2)
        client = BudgetedLlmClient(client=fake, ledger=ledger)

        with pytest.raises(BudgetError) as exc_info:
            client.complete(
                model="fake-model",
                messages=[{"role": "user", "content": "hello"}],
                temperature=0.0,
                max_tokens=100,
            )

        assert exc_info.value.kind == BeaconErrorKind.BUDGET

    def test_zero_underlying_calls_on_refusal(self) -> None:
        """The counting fake must show zero calls when the budget guard fires."""
        fake = _fake_client()
        budget = _budget(max_llm_calls=1)
        ledger = _ledger(budget=budget, llm_calls=1)
        client = BudgetedLlmClient(client=fake, ledger=ledger)

        with pytest.raises(BudgetError):
            client.complete(
                model="fake-model",
                messages=[{"role": "user", "content": "hello"}],
                temperature=0.0,
                max_tokens=100,
            )

        assert fake.call_count == 0

    def test_allows_call_when_headroom_remains(self) -> None:
        fake = _fake_client(input_tokens=10, output_tokens=5)
        budget = _budget(max_llm_calls=3)
        ledger = _ledger(budget=budget, llm_calls=2)
        client = BudgetedLlmClient(client=fake, ledger=ledger)

        response = client.complete(
            model="fake-model",
            messages=[{"role": "user", "content": "hello"}],
            temperature=0.0,
            max_tokens=100,
        )

        assert fake.call_count == 1
        assert response.text == "ok"

    def test_updates_ledger_after_successful_call(self) -> None:
        fake = _fake_client(input_tokens=10, output_tokens=5)
        budget = _budget(max_llm_calls=5)
        ledger = _ledger(budget=budget, llm_calls=0, tokens=0)
        client = BudgetedLlmClient(client=fake, ledger=ledger)

        client.complete(
            model="fake-model",
            messages=[{"role": "user", "content": "hello"}],
            temperature=0.0,
            max_tokens=100,
        )

        assert client.ledger.llm_calls_made == 1
        assert client.ledger.tokens_used == 15  # 10 + 5

    def test_refusal_on_first_call_when_zero_budget(self) -> None:
        """max_llm_calls=0 means no calls are ever permitted."""
        fake = _fake_client()
        budget = _budget(max_llm_calls=0)
        ledger = _ledger(budget=budget, llm_calls=0)
        client = BudgetedLlmClient(client=fake, ledger=ledger)

        with pytest.raises(BudgetError):
            client.complete(
                model="fake-model",
                messages=[{"role": "user", "content": "hello"}],
                temperature=0.0,
                max_tokens=100,
            )

        assert fake.call_count == 0

    def test_sequential_calls_accumulate_correctly(self) -> None:
        fake = _fake_client(input_tokens=10, output_tokens=5)
        budget = _budget(max_llm_calls=3)
        ledger = _ledger(budget=budget)
        client = BudgetedLlmClient(client=fake, ledger=ledger)

        for _ in range(3):
            client.complete(
                model="fake-model",
                messages=[{"role": "user", "content": "x"}],
                temperature=0.0,
                max_tokens=100,
            )

        # Now exhausted
        with pytest.raises(BudgetError):
            client.complete(
                model="fake-model",
                messages=[{"role": "user", "content": "x"}],
                temperature=0.0,
                max_tokens=100,
            )

        assert fake.call_count == 3
        assert client.ledger.llm_calls_made == 3
        assert client.ledger.tokens_used == 45  # 3 * 15

    def test_wraps_client_without_exposing_it(self) -> None:
        # The wrapper stores the raw client privately and exposes no public
        # accessor: a node holding the wrapper must not be able to reach the
        # unbudgeted client and bypass the ledger.
        fake = _fake_client()
        ledger = _ledger()
        client = BudgetedLlmClient(client=fake, ledger=ledger)
        assert client._client is fake
        assert not hasattr(client, "underlying")


class TestBudgetedLlmClientTokenRefusal:
    """Post-hoc token guard: the wrapper refuses the NEXT call once recorded
    tokens have reached or exceeded max_total_tokens. It cannot pre-refuse a
    first oversized call (usage is only known after a response), which is why
    graph routing also checks tokens."""

    def _complete(self, client: BudgetedLlmClient) -> None:
        client.complete(
            model="fake-model",
            messages=[{"role": "user", "content": "hello"}],
            temperature=0.0,
            max_tokens=100,
        )

    def test_raises_budget_error_when_tokens_at_ceiling(self) -> None:
        fake = _fake_client()
        budget = _budget(max_total_tokens=100)
        ledger = _ledger(budget=budget, tokens=100)
        client = BudgetedLlmClient(client=fake, ledger=ledger)

        with pytest.raises(BudgetError) as exc_info:
            self._complete(client)

        assert exc_info.value.kind == BeaconErrorKind.BUDGET

    def test_zero_underlying_calls_on_token_refusal(self) -> None:
        """The counting fake must show zero calls when the token guard fires."""
        fake = _fake_client()
        budget = _budget(max_total_tokens=100)
        ledger = _ledger(budget=budget, tokens=250)
        client = BudgetedLlmClient(client=fake, ledger=ledger)

        with pytest.raises(BudgetError):
            self._complete(client)

        assert fake.call_count == 0

    def test_call_before_reaching_ceiling_succeeds(self) -> None:
        fake = _fake_client(input_tokens=60, output_tokens=50)
        budget = _budget(max_total_tokens=100)
        ledger = _ledger(budget=budget, tokens=99)
        client = BudgetedLlmClient(client=fake, ledger=ledger)

        self._complete(client)

        assert fake.call_count == 1

    def test_next_call_refused_after_response_crosses_ceiling(self) -> None:
        """An oversized response is recorded post-hoc; the NEXT call is refused
        with no further provider contact."""
        fake = _fake_client(input_tokens=100_000, output_tokens=100_000)
        budget = _budget(max_total_tokens=100)
        ledger = _ledger(budget=budget)
        client = BudgetedLlmClient(client=fake, ledger=ledger)

        # First call succeeds (usage unknown until the response arrives)
        # and records 200000 tokens against the 100-token ceiling.
        self._complete(client)
        assert fake.call_count == 1
        assert client.ledger.tokens_used == 200_000

        # The overspend is now visible to the guard: refuse the next call.
        with pytest.raises(BudgetError):
            self._complete(client)

        assert fake.call_count == 1  # no further underlying calls


# ---------------------------------------------------------------------------
# Protocol compliance
# ---------------------------------------------------------------------------


class TestBudgetedLlmClientProtocol:
    def test_satisfies_llm_client_protocol(self) -> None:
        """BudgetedLlmClient must satisfy the LlmClient protocol at runtime."""
        import inspect
        # Verify complete method has the correct signature
        sig = inspect.signature(BudgetedLlmClient.complete)
        params = set(sig.parameters.keys())
        assert "model" in params
        assert "messages" in params
        assert "temperature" in params
        assert "max_tokens" in params
