"""Recovery finalization must preserve useful evidence after expected failures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pytest

from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget
from mast_retrieval.subresearch import GlobalResearchLimits, SubresearcherLimits
from test_budgeted_subresearcher_trial import (
    RUNNER,
    _MemoryStore,
    _runtime_pool,
)


def _response(payload: dict[str, object]) -> dict[str, object]:
    return {
        "model": RUNNER.MODEL_ID,
        "provider": "OpenAI",
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "cost": 0.001,
        },
        "choices": [{"message": {"content": json.dumps(payload)}}],
    }


def _delegate_payload() -> dict[str, object]:
    return {
        "decision": "delegate",
        "requirements": [
            {
                "requirement_id": "R1",
                "need": "Find the funding award.",
                "status": "missing",
                "support_fact_ids": [],
                "contradictions": [],
                "candidate_dispositions": [],
            }
        ],
        "assignment": {
            "assignment_id": "A1",
            "parent_need_ids": ["R1"],
            "need": "Find direct evidence naming the funding award.",
            "initial_query": "alpha proof funding award",
        },
        "rationale": "The award is the remaining answer-critical need.",
    }


def _extraction_payload() -> dict[str, object]:
    return {
        "facts": [
            {
                "fact_id": "F1",
                "claim": "Alpha proof supports the identified paper.",
                "exact_quote": "Alpha proof",
                "passage_handle": "P1",
                "requirement_ids": ["R1"],
                "candidate_handle": "candidate-a",
                "candidate_disposition": "support",
            }
        ],
        "requirement_updates": [],
    }


def _final_payload() -> dict[str, object]:
    return {
        "answer": "Alpha proof",
        "cited_fact_ids": ["A1S1D1F1"],
        "candidate_handles": ["candidate-a"],
        "answer_candidate_handle": "candidate-a",
    }


class _RecoveryProvider:
    def __init__(
        self,
        *,
        worker_failure: Literal["transport", "response", "assertion"],
        final_failure: Literal["transport", "response", "assertion"] | None = None,
    ) -> None:
        self.worker_failure = worker_failure
        self.final_failure = final_failure
        self.requests: list[dict[str, object]] = []

    def __call__(self, body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        self.requests.append(body)
        name = body["response_format"]["json_schema"]["name"]
        if name == "coordinator_plan_v2":
            return _response(_delegate_payload()), 0.01
        if name == "document_extraction":
            return _response(_extraction_payload()), 0.01
        if name == "worker_reflection":
            return self._failure(self.worker_failure, "worker reflection")
        if name == "answer_grounding_audit_v1":
            return _response(
                {
                    "value_support": "supported",
                    "identity_support": "supported",
                    "premise_fact_ids": ["A1S1D1F1"],
                    "assumptions": [],
                    "rationale": "Source premises establish the value and candidate.",
                }
            ), 0.01
        if name == "coordinated_final_answer_v3":
            if self.final_failure is not None:
                return self._failure(self.final_failure, "coordinated finalizer")
            return _response(_final_payload()), 0.01
        raise AssertionError(f"unexpected response schema: {name}")

    @staticmethod
    def _failure(
        kind: Literal["transport", "response", "assertion"], stage: str
    ) -> tuple[dict[str, object], float]:
        if kind == "transport":
            raise RuntimeError(f"synthetic {stage} transport failure")
        if kind == "assertion":
            raise AssertionError(f"synthetic {stage} programming failure")
        return {}, 0.01


def _run(
    tmp_path: Path,
    provider: _RecoveryProvider,
    store: _MemoryStore,
    *,
    progress: dict[str, object] | None = None,
) -> object:
    return RUNNER.run_coordinated_qid(
        _runtime_pool(),
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(store, namespace="v9-recovery-finalization"),
        provider_call=provider,
        cost_budget=CostBudget(RUNNER._finalization_reserve() + 0.50),
        local_limits=SubresearcherLimits(1, 1, 1),
        global_limits=GlobalResearchLimits(2, 2, 1, 2),
        progress=progress,
    )


def test_coordinated_final_prompt_preserves_verified_native_question() -> None:
    pool = _runtime_pool()
    prompt = json.loads(
        RUNNER._coordinated_final_prompt(
            pool=pool,
            packets=(),
            accepted_facts=(),
            requirement_ledger=RUNNER._initial_requirement_ledger(pool),
        )
    )

    assert prompt["original_question"] == pool.question
    assert prompt["original_query_already_searched_unchanged"] is True
    assert "concise English requested value" in RUNNER._COORDINATED_FINAL_SYSTEM


@pytest.mark.parametrize("worker_failure", ["transport", "response"])
def test_expected_worker_failure_still_runs_independent_finalizer(
    tmp_path: Path,
    worker_failure: Literal["transport", "response"],
) -> None:
    provider = _RecoveryProvider(worker_failure=worker_failure)
    progress: dict[str, object] = {}

    result = _run(tmp_path, provider, _MemoryStore(), progress=progress)

    assert result.stop_reason is None
    assert progress["research_stop_reason"] in {
        "ProviderTransportError",
        "ProviderResponseError",
    }
    assert result.research_stop_reason == progress["research_stop_reason"]
    summary = RUNNER.summarize_coordinated_trial(result)
    assert summary["research_stop_reason"] == progress["research_stop_reason"]
    assert summary["finalization_status"] == "completed"
    assert any("Research ended early:" in gap for gap in result.answer.unresolved)
    assert result.accepted_facts[0]["fact_id"] == "A1S1D1F1"
    assert result.answer.cited_fact_ids == ("A1S1D1F1",)
    assert (
        sum(
            request["response_format"]["json_schema"]["name"]
            == "coordinated_final_answer_v3"
            for request in provider.requests
        )
        == 1
    )


@pytest.mark.parametrize("final_failure", ["transport", "response"])
def test_finalizer_failure_returns_typed_insufficient_evidence(
    tmp_path: Path,
    final_failure: Literal["transport", "response"],
) -> None:
    provider = _RecoveryProvider(
        worker_failure="transport", final_failure=final_failure
    )
    progress: dict[str, object] = {}

    result = _run(tmp_path, provider, _MemoryStore(), progress=progress)

    assert progress["research_stop_reason"] == "ProviderTransportError"
    assert result.answer.answer == "Insufficient evidence."
    assert result.answer.answer_kind == "insufficient_evidence"
    assert result.answer.cited_fact_ids == ()
    assert (
        sum(
            request["response_format"]["json_schema"]["name"]
            == "coordinated_final_answer_v3"
            for request in provider.requests
        )
        == 1
    )


def test_assertion_error_from_worker_is_not_swallowed(tmp_path: Path) -> None:
    provider = _RecoveryProvider(worker_failure="assertion")

    with pytest.raises(AssertionError, match="programming failure"):
        _run(tmp_path, provider, _MemoryStore())

    assert not any(
        request["response_format"]["json_schema"]["name"]
        == "coordinated_final_answer_v3"
        for request in provider.requests
    )


def test_assertion_error_from_finalizer_is_not_swallowed(tmp_path: Path) -> None:
    provider = _RecoveryProvider(worker_failure="transport", final_failure="assertion")

    with pytest.raises(AssertionError, match="programming failure"):
        _run(tmp_path, provider, _MemoryStore())


def test_successful_recovery_final_is_cached_and_replayable(tmp_path: Path) -> None:
    store = _MemoryStore()
    first_provider = _RecoveryProvider(worker_failure="transport")
    first_progress: dict[str, object] = {}
    first = _run(tmp_path / "first", first_provider, store, progress=first_progress)

    assert first.answer.answer == "Alpha proof"
    assert first_progress["research_stop_reason"] == "ProviderTransportError"

    replay_provider = _RecoveryProvider(
        worker_failure="transport", final_failure="assertion"
    )
    replay = _run(tmp_path / "replay", replay_provider, store)

    assert replay.answer.answer == first.answer.answer
    assert replay.answer.cited_fact_ids == ("A1S1D1F1",)
    assert not any(
        request["response_format"]["json_schema"]["name"]
        == "coordinated_final_answer_v3"
        for request in replay_provider.requests
    )


@pytest.mark.parametrize("failure_kind", ["authentication", "provenance"])
def test_nonrecoverable_provider_failures_skip_uncached_finalizer(
    tmp_path, failure_kind
):
    from mast_retrieval.provider_failure import ProviderCallFailure

    provider = _RecoveryProvider(worker_failure="transport")
    calls = []

    def guarded(body):
        name = body["response_format"]["json_schema"]["name"]
        calls.append(name)
        if name == "document_extraction":
            if failure_kind == "authentication":
                raise ProviderCallFailure(
                    reason_code="http_error",
                    http_status=401,
                    elapsed_ms=1,
                    dispatched=True,
                    retryable=False,
                )
            response = _response(_extraction_payload())
            response["model"] = "unexpected-model"
            return response, 0.01
        return provider(body)

    result = _run(tmp_path, guarded, _MemoryStore())
    assert "coordinated_final_answer_v3" not in calls
    assert result.stop_reason == (
        "ProviderConfigurationError"
        if failure_kind == "authentication"
        else "ProviderProvenanceError"
    )
