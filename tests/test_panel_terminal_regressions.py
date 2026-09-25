"""Failure containment must preserve evidence without hiding programming errors."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget
from test_budgeted_subresearcher_trial import (
    RUNNER,
    _MemoryStore,
    _OrderedProvider,
    _runtime_pool,
)


def _call(provider, budget):
    return RUNNER._structured_call(
        response_name="test_terminal",
        response_type=RUNNER.CoordinatedAnswerPayload,
        system_prompt="Synthetic system.",
        user_prompt="Synthetic user.",
        max_tokens=100,
        cache=LLMResponseCache(_MemoryStore(), namespace="test-terminal"),
        provider_call=provider,
        cost_budget=budget,
    )


@pytest.mark.parametrize("exception", [RuntimeError, TimeoutError, OSError])
@pytest.mark.parametrize("adapter_precharged", [False, True])
def test_transport_failure_charges_one_reservation(exception, adapter_precharged):
    budget = CostBudget(1.0)
    calls = []

    def fail(body):
        reservation = RUNNER._maximum_request_cost_usd(body)
        calls.append(reservation)
        if adapter_precharged:
            budget.charge_unknown(reservation)
        raise exception("synthetic transport failure")

    with pytest.raises(RUNNER.ProviderTransportError):
        _call(fail, budget)
    assert len(calls) == 1
    assert budget.spent_usd == pytest.approx(calls[0])


def test_malformed_usage_charges_unknown_once():
    budget = CostBudget(1.0)
    reservations = []

    def invalid_usage(body):
        reservations.append(RUNNER._maximum_request_cost_usd(body))
        return {"usage": {"cost": "invalid"}}, 0.001

    with pytest.raises(RUNNER.ProviderResponseError, match="usage"):
        _call(invalid_usage, budget)
    assert budget.spent_usd == pytest.approx(reservations[0])


def test_malformed_usage_still_records_dispatched_latency():
    observed = {}

    @RUNNER._observe_research_usage
    def invoke(*, cost_budget):
        try:
            _call(
                lambda _body: ({"usage": {"cost": "invalid"}}, 0.123),
                cost_budget,
            )
        finally:
            observed["usage"] = RUNNER._observed_usage_snapshot()

    with pytest.raises(RUNNER.ProviderResponseError, match="usage"):
        invoke(cost_budget=CostBudget(1.0))

    usage = observed["usage"]
    assert usage.provider_calls == 1
    assert usage.latency_ms == 123


def test_programming_assertion_is_not_converted_to_provider_failure():
    def broken_callback(_body):
        raise AssertionError("internal invariant violated")

    with pytest.raises(AssertionError, match="internal invariant"):
        _call(broken_callback, CostBudget(1.0))


def _finalizing_plan(pool, contradictions=()):
    return {
        "decision": "finalize",
        "requirements": [
            {
                "requirement_id": "R1",
                "need": pool.original_requirements[0].need,
                "status": "partial",
                "support_fact_ids": ["D0F1"],
                "contradictions": list(contradictions),
                "candidate_dispositions": [
                    {
                        "candidate_handle": "candidate-a",
                        "disposition": "support",
                        "fact_ids": ["D0F1"],
                    }
                ],
            }
        ],
        "assignment": None,
        "rationale": "Synthetic completion boundary.",
    }


def test_internal_checkpoint_error_is_not_hidden_by_terminal_handler(
    tmp_path: Path,
    monkeypatch,
):
    pool = _runtime_pool()
    provider = _OrderedProvider([_finalizing_plan(pool)])

    def broken_checkpoint(*_args, **_kwargs):
        raise ValueError("internal checkpoint defect")

    monkeypatch.setattr(RUNNER, "_checkpoint", broken_checkpoint)
    with pytest.raises(ValueError, match="internal checkpoint defect"):
        RUNNER.run_coordinated_qid(
            pool,
            run_dir=tmp_path,
            cache=LLMResponseCache(_MemoryStore(), namespace="test-terminal"),
            provider_call=provider,
            cost_budget=CostBudget(1.0),
        )
    assert not RUNNER._USAGE_SCOPES.get()
    assert RUNNER._STRUCTURED_FAILURE_DIR.get() is None


def test_failed_final_qualifies_disputed_evidence(tmp_path: Path, monkeypatch):
    pool = _runtime_pool()
    pool = replace(
        pool,
        original_requirements=(
            replace(
                pool.original_requirements[0],
                status="partial",
                support_fact_ids=("D0F1",),
            ),
        ),
    )
    # Supply a conflict already validated by a worker; the lead may only
    # preserve this record, not invent one in its assessment.
    initial_ledger = RUNNER._initial_requirement_ledger(pool)
    monkeypatch.setattr(
        RUNNER,
        "_initial_requirement_ledger",
        lambda _pool: tuple(
            replace(row, contradictions=("Counter-evidence remains unresolved.",))
            for row in initial_ledger
        ),
    )
    valid = _OrderedProvider(
        [
            _finalizing_plan(pool, ("Counter-evidence remains unresolved.",)),
        ]
    )

    def provider(body):
        schema = body["response_format"]["json_schema"]["name"]
        if schema == "coordinated_final_answer_v3":
            raise RuntimeError("synthetic HTTP failure")
        return valid(body)

    result = RUNNER.run_coordinated_qid(
        pool,
        run_dir=tmp_path,
        cache=LLMResponseCache(_MemoryStore(), namespace="test-terminal"),
        provider_call=provider,
        cost_budget=CostBudget(RUNNER._finalization_reserve() + 1.0),
    )
    assert result.stop_reason == "ProviderTransportError"
    assert result.answer.evidence_status == "partial"
    assert result.answer.answer == "Insufficient evidence."
    assert result.answer.answer_kind == "insufficient_evidence"
    assert result.answer.cited_fact_ids == ()
    assert result.requirement_ledger[0].contradictions
    assert result.usage.provider_calls == 2
    assert not RUNNER._USAGE_SCOPES.get()
    failure = json.loads((tmp_path / "finalization-failure.json").read_text())
    assert failure["error_type"] == "ProviderTransportError"
    assert failure["attempt_diagnostics"]
    assert "synthetic HTTP failure" not in json.dumps(failure)
