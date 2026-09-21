from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget
from test_requirement_contract_regressions import _pool

RUNNER_PATH = Path(__file__).parents[1] / "scripts/run_budgeted_subresearcher_trial.py"
SPEC = importlib.util.spec_from_file_location("v9_fact_handles_runner", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)


class _MemoryStore:
    namespace = "test-v1"

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def read_validated(self, object_key: str, decoder: object) -> object | None:
        payload = self.objects.get(object_key)
        if payload is None:
            return None
        return decoder(payload)  # type: ignore[operator]

    def write(self, object_key: str, payload: bytes) -> bool:
        self.objects[object_key] = payload
        return True

    def evict_local(self, object_key: str) -> None:
        self.objects.pop(object_key, None)


class _Provider:
    def __init__(self, responses: list[dict[str, object]]) -> None:
        self.responses = list(responses)
        self.bodies: list[dict[str, object]] = []

    def __call__(self, body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        self.bodies.append(body)
        return self.responses.pop(0), 0.01


def _response(payload: dict[str, object]) -> dict[str, object]:
    return {
        "model": RUNNER.MODEL_ID,
        "provider": "OpenAI",
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001},
        "choices": [
            {
                "finish_reason": "stop",
                "native_finish_reason": "stop",
                "message": {"content": json.dumps(payload), "refusal": None},
            }
        ],
    }


def _plan(*, support_fact_ids: tuple[str, ...]) -> object:
    return RUNNER.CoordinatorPlan(
        decision="finalize",
        requirements=(
            RUNNER.RequirementAssessmentPayload(
                requirement_id="R1",
                need="Find the candidate.",
                status="partial",
                support_fact_ids=support_fact_ids,
                contradictions=(),
                candidate_dispositions=(
                    RUNNER.CandidateDispositionPayload(
                        "candidate-a", "support", support_fact_ids, ()
                    ),
                ),
            ),
        ),
        assignment=None,
        rationale="Keep the evidence status explicit.",
    )


def _current_pool() -> object:
    source = _pool()
    return RUNNER.CachedPassagePool(
        qid=source.qid,
        question=source.question,
        question_sha256=source.question_sha256,
        original_query_verified=source.original_query_verified,
        passages=source.passages,
        original_fact_ids=source.original_fact_ids,
        original_documents=source.original_documents,
        original_facts=tuple(
            RUNNER.OriginalFact(
                fact.fact_id,
                fact.claim,
                fact.exact_quote,
                fact.passage_id,
                fact.requirement_ids,
            )
            for fact in source.original_facts
        ),
        original_requirements=tuple(
            RUNNER.OriginalRequirement(
                row.requirement_id,
                row.need,
                row.status,
                row.support_fact_ids,
                row.acceptance_condition,
            )
            for row in source.original_requirements
        ),
    )


def test_coordinator_fact_handles_round_trip_exact_long_ids() -> None:
    pool = _pool()
    pool = replace(
        pool,
        original_fact_ids=("source-document-with-a-long-fact-id",),
        original_facts=(
            replace(
                pool.original_facts[0],
                fact_id="source-document-with-a-long-fact-id",
            ),
        ),
    )
    handles = RUNNER._coordinator_fact_handle_map(pool)
    encoded = RUNNER._encode_coordinator_plan(
        _plan(support_fact_ids=("source-document-with-a-long-fact-id",)), handles
    )

    assert encoded.requirements[0].support_fact_ids == handles.fact_handles
    decoded = RUNNER._decode_coordinator_plan(encoded, handles)
    assert decoded.requirements[0].support_fact_ids == (
        "source-document-with-a-long-fact-id",
    )


def test_unknown_and_cross_case_handles_are_rejected_without_guessing() -> None:
    pool = _pool()
    handles = RUNNER._coordinator_fact_handle_map(pool)
    other_pool = replace(pool, qid="other-case")
    other_handles = RUNNER._coordinator_fact_handle_map(other_pool)

    with pytest.raises(ValueError, match="unknown|invalid"):
        RUNNER._decode_coordinator_plan(
            _plan(support_fact_ids=("fh_unknown",)), handles
        )
    with pytest.raises(ValueError, match="unknown|cross|invalid"):
        RUNNER._decode_coordinator_plan(
            _plan(support_fact_ids=(other_handles.fact_handles[0],)), handles
        )


def test_duplicate_original_fact_ids_are_rejected_before_aliasing() -> None:
    pool = _pool()
    pool = replace(
        pool, original_facts=(pool.original_facts[0], pool.original_facts[0])
    )
    with pytest.raises(ValueError, match="duplicated"):
        RUNNER._coordinator_fact_handle_map(pool)


def test_missing_evidence_text_cannot_be_promoted_to_coordinator_contradiction() -> (
    None
):
    pool = _pool()
    ledger = RUNNER._initial_requirement_ledger(pool)
    assessment = RUNNER.RequirementAssessmentPayload(
        "R1",
        "Find the candidate.",
        "partial",
        ("F1",),
        ("No single candidate is established.",),
    )
    with pytest.raises(ValueError, match="candidate judgment|contradiction|grounded"):
        RUNNER._validate_requirement_assessments(
            (assessment,), current_ledger=ledger, pool=pool
        )


def test_coordinator_prompt_mapping_identity_changes_cache_request() -> None:
    pool = _pool()
    first = RUNNER._coordinator_prompt(
        pool=pool,
        coordinator_step=1,
        packets=(),
        accepted_facts=(),
        attempted_queries=(),
        remaining_searches=2,
        remaining_documents=3,
        researched_requirement_ids=set(),
        requirement_ledger=RUNNER._initial_requirement_ledger(pool),
        delegation_allowed=True,
        question_level_no_progress_stop_reached=False,
    )
    changed = replace(pool, qid="different-case")
    second = RUNNER._coordinator_prompt(
        pool=changed,
        coordinator_step=1,
        packets=(),
        accepted_facts=(),
        attempted_queries=(),
        remaining_searches=2,
        remaining_documents=3,
        researched_requirement_ids=set(),
        requirement_ledger=RUNNER._initial_requirement_ledger(changed),
        delegation_allowed=True,
        question_level_no_progress_stop_reached=False,
    )
    assert (
        json.loads(first)["fact_handle_mapping_sha256"]
        != json.loads(second)["fact_handle_mapping_sha256"]
    )
    assert json.loads(first)["validated_original_facts"][0]["fact_id"].startswith("fh_")
    assert json.loads(first)["requirement_evidence_ledger"][0]["support_fact_ids"] == []


def test_unknown_handle_retry_has_bounded_identifier_only_witness() -> None:
    pool = _pool()
    handles = RUNNER._coordinator_fact_handle_map(pool)
    unknown_handle = f"fh_{handles.case_scope}_999"
    with pytest.raises(ValueError) as raised:
        RUNNER._decode_coordinator_plan(
            _plan(support_fact_ids=(unknown_handle,)), handles
        )
    hint = RUNNER._domain_repair_hint(raised.value)
    assert hint.reason_code == "coordinator_fact_handle_unknown"
    assert unknown_handle in hint.invalid_ids
    assert hint.field_path == "requirements[0].support_fact_ids"
    assert "Candidate A" not in hint.instruction
    secret_error = RUNNER.StructuredValidationError(
        "coordinator_fact_handle_unknown",
        field_path="requirements[0].support_fact_ids",
        invalid_ids=("credential-like-secret",),
        allowed_ids=handles.fact_handles,
    )
    secret_hint = RUNNER._domain_repair_hint(secret_error)
    assert "credential-like-secret" not in secret_hint.instruction
    assert secret_hint.invalid_ids == ()


def test_structured_retry_guidance_contains_only_bounded_handle_witness() -> None:
    pool = _pool()
    handles = RUNNER._coordinator_fact_handle_map(pool)
    ledger = RUNNER._initial_requirement_ledger(pool)
    valid = RUNNER._encode_coordinator_plan(_plan(support_fact_ids=("F1",)), handles)
    unknown_handle = f"fh_{handles.case_scope}_999"
    invalid = RUNNER.msgspec.to_builtins(_plan(support_fact_ids=(unknown_handle,)))
    provider = _Provider(
        [_response(invalid), _response(RUNNER.msgspec.to_builtins(valid))]
    )
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)

    def validate(payload: object) -> object:
        return RUNNER._validate_model_coordinator_plan(
            payload,
            fact_handles=handles,
            pool=pool,
            current_ledger=ledger,
            attempted_queries=set(),
            used_assignment_ids=set(),
            researched_requirement_ids=set(),
        )

    result = RUNNER._structured_call(
        response_name="coordinator_plan_v2",
        response_type=RUNNER.CoordinatorPlan,
        system_prompt=RUNNER._COORDINATOR_SYSTEM,
        user_prompt=RUNNER._coordinator_prompt(
            pool=pool,
            coordinator_step=1,
            packets=(),
            accepted_facts=(),
            attempted_queries=(),
            remaining_searches=2,
            remaining_documents=3,
            researched_requirement_ids=set(),
            requirement_ledger=ledger,
            delegation_allowed=True,
            question_level_no_progress_stop_reached=False,
        ),
        max_tokens=1_000,
        cache=cache,
        provider_call=provider,
        cost_budget=CostBudget(0.1),
        payload_validator=validate,
    )

    assert result.payload.requirements[0].support_fact_ids == ("F1",)
    retry_prompt = provider.bodies[1]["messages"][1]["content"]
    assert isinstance(retry_prompt, str)
    assert "requirements[0].support_fact_ids" in retry_prompt
    assert handles.fact_handles[0] in retry_prompt
    assert unknown_handle in retry_prompt
    assert '"answer"' not in retry_prompt
    diagnostic = result.record.attempt_diagnostics[0]
    assert diagnostic.reason_code == "coordinator_fact_handle_unknown"
    assert diagnostic.field_path == "requirements[0].support_fact_ids"
    assert diagnostic.invalid_ids == (unknown_handle,)
    assert diagnostic.allowed_ids == handles.fact_handles
    assert len(store.objects) == 2


def test_coordinator_domain_fallback_decodes_then_reencodes_aliases(
    tmp_path: Path,
) -> None:
    pool = _current_pool()
    handles = RUNNER._coordinator_fact_handle_map(pool)
    invalid_canonical = RUNNER.CoordinatorPlan(
        "finalize",
        (_plan(support_fact_ids=("F1",)).requirements[0],),
        RUNNER.AssignmentPlan("invalid", ("R1",), "unused", "unused query"),
        "The assessment is final but the assignment is invalid.",
    )
    invalid_alias = RUNNER._encode_coordinator_plan(invalid_canonical, handles)
    provider = _Provider(
        [
            _response(RUNNER.msgspec.to_builtins(invalid_alias)),
            _response(RUNNER.msgspec.to_builtins(invalid_alias)),
            _response(
                {
                    "answer": "Candidate A",
                    "cited_fact_ids": ["F1"],
                    "candidate_handles": ["candidate-a"],
                    "answer_candidate_handle": "candidate-a",
                    "basis": "inferred",
                    "derivation": "The fixture premises identify the candidate.",
                }
            ),
            _response(
                {
                    "value_support": "supported",
                    "identity_support": "supported",
                    "premise_fact_ids": ["F1"],
                    "assumptions": [],
                    "rationale": "The fixture premises establish the value.",
                }
            ),
        ]
    )
    result = RUNNER.run_coordinated_qid(
        pool,
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
        provider_call=provider,
        cost_budget=CostBudget(RUNNER._finalization_reserve() + 0.5),
    )
    assert result.answer.answer == "Candidate A"
    assert result.requirement_ledger[0].support_fact_ids == ("F1",)
    assert len(provider.bodies) == 4


def test_alias_response_is_cached_and_replayed_with_same_mapping() -> None:
    pool = _pool()
    handles = RUNNER._coordinator_fact_handle_map(pool)
    prompt = RUNNER._coordinator_prompt(
        pool=pool,
        coordinator_step=1,
        packets=(),
        accepted_facts=(),
        attempted_queries=(),
        remaining_searches=2,
        remaining_documents=3,
        researched_requirement_ids=set(),
        requirement_ledger=RUNNER._initial_requirement_ledger(pool),
        delegation_allowed=True,
        question_level_no_progress_stop_reached=False,
    )
    payload = RUNNER._encode_coordinator_plan(_plan(support_fact_ids=("F1",)), handles)
    provider = _Provider([_response(RUNNER.msgspec.to_builtins(payload))])
    # Keep this test at the structured-call boundary: the prompt and alias
    # response are the cache identity, while decoding remains caller-owned.
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    first = RUNNER._structured_call(
        response_name="coordinator_plan_v2",
        response_type=RUNNER.CoordinatorPlan,
        system_prompt=RUNNER._COORDINATOR_SYSTEM,
        user_prompt=prompt,
        max_tokens=1_000,
        cache=cache,
        provider_call=provider,
        cost_budget=CostBudget(0.1),
    )
    assert first.payload.requirements[0].support_fact_ids == handles.fact_handles
    replay = RUNNER._structured_call(
        response_name="coordinator_plan_v2",
        response_type=RUNNER.CoordinatorPlan,
        system_prompt=RUNNER._COORDINATOR_SYSTEM,
        user_prompt=prompt,
        max_tokens=1_000,
        cache=cache,
        provider_call=_Provider([]),
        cost_budget=CostBudget(0.1),
    )
    assert replay.cache_hit is True
    assert RUNNER._decode_coordinator_plan(replay.payload, handles).requirements[
        0
    ].support_fact_ids == ("F1",)
