"""One classified transient retry shares the structured two-attempt limit."""

from __future__ import annotations

import json

import pytest

from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.provider_failure import ProviderCallFailure
from mast_retrieval.rag import CostBudget, CostCapExceeded
from test_budgeted_subresearcher_trial import RUNNER, _MemoryStore


def _call(provider, budget, store=None):
    return RUNNER._structured_call(
        response_name="retry_fixture",
        response_type=RUNNER.CoordinatedAnswerPayload,
        system_prompt="Answer from synthetic evidence.",
        user_prompt="Synthetic evidence.",
        max_tokens=100,
        cache=LLMResponseCache(store or _MemoryStore(), namespace="retry-fixture"),
        provider_call=provider,
        cost_budget=budget,
    )


def _response(content=None):
    return {
        "model": RUNNER.MODEL_ID,
        "provider": "OpenAI",
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "cost": 0.00001},
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": content
                    or json.dumps({"answer": "Candidate", "cited_fact_ids": []})
                },
            }
        ],
    }


@pytest.mark.parametrize("precharged", [False, True])
def test_transient_retry_same_body_charged_once_and_cache_replays(
    monkeypatch, precharged
):
    monkeypatch.setattr(RUNNER.time, "sleep", lambda _: None)
    calls = []
    budget = CostBudget(1)
    store = _MemoryStore()

    def provider(body):
        calls.append(body)
        if len(calls) == 1:
            if precharged:
                budget.charge_unknown(RUNNER._maximum_request_cost_usd(body))
            raise ProviderCallFailure(
                reason_code="timeout",
                http_status=None,
                retryable=True,
                elapsed_ms=25,
                dispatched=True,
            )
        return _response(), 0.01

    result = _call(provider, budget, store)
    assert calls[0] == calls[1]
    assert result.provider_calls == 2
    assert result.cost_usd == pytest.approx(
        RUNNER._maximum_request_cost_usd(calls[0]) + 0.00001
    )
    assert budget.spent_usd == pytest.approx(result.cost_usd)
    assert result.record.attempt_diagnostics[0].reason_code == "timeout"
    assert result.record.attempt_diagnostics[0].elapsed_ms == 25

    def forbidden(_):
        raise AssertionError("cache replay used transport")

    assert _call(forbidden, CostBudget(1), store).cache_hit


def test_transient_retry_and_output_repair_share_two_attempts(monkeypatch):
    monkeypatch.setattr(RUNNER.time, "sleep", lambda _: None)
    calls = []

    def provider(body):
        calls.append(body)
        if len(calls) == 1:
            return _response("invalid JSON"), 0.01
        raise ProviderCallFailure(
            reason_code="timeout",
            http_status=None,
            retryable=True,
            elapsed_ms=1,
            dispatched=True,
        )

    with pytest.raises(RUNNER.ProviderTransportError):
        _call(provider, CostBudget(1))
    assert len(calls) == 2


def test_transient_retries_never_exceed_two_and_charge_both(monkeypatch):
    monkeypatch.setattr(RUNNER.time, "sleep", lambda _: None)
    calls = []
    budget = CostBudget(1)

    def provider(body):
        calls.append(body)
        raise ProviderCallFailure(
            reason_code="connection_error",
            http_status=None,
            retryable=True,
            elapsed_ms=1,
            dispatched=True,
        )

    with pytest.raises(RUNNER.ProviderTransportError):
        _call(provider, budget)
    assert len(calls) == 2
    assert budget.spent_usd == pytest.approx(
        2 * RUNNER._maximum_request_cost_usd(calls[0])
    )


@pytest.mark.parametrize(
    "reason,status,dispatched,expected",
    [
        ("http_error", 401, True, "ProviderConfigurationError"),
        ("configuration_error", None, False, "ProviderConfigurationError"),
        ("invalid_usage", None, True, "ProviderResponseError"),
    ],
)
def test_nontransient_failures_are_classified_not_retried(
    reason, status, dispatched, expected
):
    calls = []
    budget = CostBudget(1)

    def provider(body):
        calls.append(body)
        raise ProviderCallFailure(
            reason_code=reason,
            http_status=status,
            retryable=False,
            elapsed_ms=3,
            dispatched=dispatched,
        )

    with pytest.raises(getattr(RUNNER, expected)) as caught:
        _call(provider, budget)
    assert len(calls) == 1
    assert caught.value.diagnostics[0].reason_code == reason
    assert budget.spent_usd == pytest.approx(
        RUNNER._maximum_request_cost_usd(calls[0]) if dispatched else 0
    )


def test_retry_admission_preserves_research_final_reserve(monkeypatch):
    monkeypatch.setattr(RUNNER.time, "sleep", lambda _: None)
    calls = []
    body = RUNNER._build_structured_request(
        response_name="retry_fixture",
        response_type=RUNNER.CoordinatedAnswerPayload,
        system_prompt="Answer from synthetic evidence.",
        user_prompt="Synthetic evidence.",
        max_tokens=100,
        reasoning_effort="medium",
    )
    reservation = RUNNER._maximum_request_cost_usd(body)
    reserve = 0.05
    shared = CostBudget(reserve + reservation * 1.5)
    budget = RUNNER._ResearchBudget(shared, reserve)

    def provider(body):
        calls.append(body)
        raise ProviderCallFailure(
            reason_code="timeout",
            http_status=None,
            retryable=True,
            elapsed_ms=1,
            dispatched=True,
        )

    with pytest.raises(CostCapExceeded):
        _call(provider, budget)
    assert len(calls) == 1
    assert shared.cap_usd - shared.spent_usd >= reserve
