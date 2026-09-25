from __future__ import annotations

from functools import partial

import msgspec
import pytest

from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget
from test_structured_call_audit_regressions import (
    RUNNER,
    _MemoryStore,
    _Provider,
    _response,
)


def _structured_call(*, response_type: type[object], payload: object, validator):
    provider = _Provider(
        [
            _response(msgspec.to_builtins(payload)),
            _response(msgspec.to_builtins(payload)),
        ]
    )
    result = RUNNER._structured_call(
        response_name="v21_local_normalization",
        response_type=response_type,
        system_prompt="System prompt.",
        user_prompt="User prompt.",
        max_tokens=1_000,
        cache=LLMResponseCache(_MemoryStore(), namespace="v21-test"),
        provider_call=provider,
        cost_budget=CostBudget(0.10),
        payload_validator=validator,
    )
    return result, provider


def _candidate(
    *,
    basis: str = "direct",
    rationale: str = "Role is explicit.",
    fact_ids: tuple[str, ...] = ("F1",),
    relationship_ids: tuple[str, ...] = (),
):
    return RUNNER.CandidateDispositionPayload(
        candidate_handle="candidate-a",
        disposition="support",
        fact_ids=fact_ids,
        relationship_ids=relationship_ids,
        basis=basis,
        assumptions=("The candidate role remains unresolved.",),
        rationale=rationale,
    )


def test_extraction_validator_returns_locally_normalized_payload_without_retry():
    quote = "Candidate A was founded in 1900."
    payload = RUNNER.ExtractionPayload(
        facts=(
            RUNNER.FactPayload(
                fact_id="F1",
                claim=quote,
                exact_quote=quote,
                passage_handle="P1",
                requirement_ids=("R1",),
                candidate_handle="candidate-a",
                candidate_disposition="support",
                basis="direct",
                assumptions=("The candidate role remains unresolved.",),
                rationale="The quote states the date; the candidate role is inferred.",
            ),
        ),
        requirement_updates=(),
    )
    result, provider = _structured_call(
        response_type=RUNNER.ExtractionPayload,
        payload=payload,
        validator=partial(
            RUNNER._validate_extraction_payload,
            requirement_ids={"R1"},
            passages={"P1": quote},
        ),
    )

    assert result.provider_calls == 1
    assert provider.calls == 1
    assert result.payload.facts[0].basis == "inferred"


def test_reflection_validator_returns_locally_normalized_payload_without_retry():
    payload = RUNNER.WorkerReflection(
        status="partial",
        relevant_fact_ids=("F1",),
        candidate_updates=(),
        contradictions=(),
        remaining_gap="The candidate role remains unresolved.",
        next_query=None,
        closing_search_justification=None,
        candidate_dispositions=(_candidate(),),
    )
    result, provider = _structured_call(
        response_type=RUNNER.WorkerReflection,
        payload=payload,
        validator=partial(
            RUNNER._validate_reflection_payload,
            allowed_fact_ids={"F1"},
            attempted_queries=(),
            original_question="Which candidate?",
        ),
    )

    assert result.provider_calls == 1
    assert provider.calls == 1
    assert result.payload.candidate_dispositions[0].basis == "inferred"


def test_packet_validator_returns_locally_normalized_payload_without_retry():
    payload = RUNNER.PacketSynthesis(
        status="partial",
        accepted_fact_ids=("F1",),
        candidate_updates=(),
        candidate_rejections=(),
        contradictions=(),
        remaining_gap="The candidate role remains unresolved.",
        suggested_next_investigation=None,
        candidate_dispositions=(_candidate(),),
        candidate_fact_ids=("F1",),
    )
    result, provider = _structured_call(
        response_type=RUNNER.PacketSynthesis,
        payload=payload,
        validator=partial(
            RUNNER._validate_packet_synthesis,
            relevant_fact_ids={"F1"},
        ),
    )

    assert result.provider_calls == 1
    assert provider.calls == 1
    assert result.payload.candidate_dispositions[0].basis == "inferred"


def test_missing_rationale_retains_observation_but_withholds_candidate_judgment():
    payload = RUNNER.WorkerReflection(
        status="partial",
        relevant_fact_ids=("F1",),
        candidate_updates=(),
        contradictions=(),
        remaining_gap="The candidate role remains unresolved.",
        next_query=None,
        closing_search_justification=None,
        candidate_dispositions=(_candidate(basis="inferred", rationale=""),),
    )
    result, provider = _structured_call(
        response_type=RUNNER.WorkerReflection,
        payload=payload,
        validator=partial(
            RUNNER._validate_reflection_payload,
            allowed_fact_ids={"F1"},
            attempted_queries=(),
            original_question="Which candidate?",
        ),
    )

    assert result.provider_calls == 1
    assert provider.calls == 1
    assert result.payload.relevant_fact_ids == ("F1",)
    assert result.payload.candidate_dispositions == ()


def test_coordinator_normalization_returns_canonical_payload_and_audit():
    fact = {
        "fact_id": "F1",
        "claim": "Candidate A was founded in 1900.",
        "exact_quote": "Candidate A was founded in 1900.",
        "passage_id": "P1",
        "requirement_ids": ("R1",),
        "candidate_handle": "candidate-a",
        "candidate_disposition": "support",
        "relationship_ids": (),
        "deterministic_rejection": False,
        "basis": "unspecified",
        "assumptions": (),
        "rationale": "",
    }
    handles = RUNNER.CoordinatorFactHandleMap(
        case_scope="case",
        pairs=(("fh_0000000001_1", "F1"),),
        mapping_sha256="x",
    )
    disposition = msgspec.structs.replace(
        _candidate(), fact_ids=("fh_0000000001_1",)
    )
    wire = RUNNER.CoordinatorPlanWire(
        decision="finalize",
        requirements=(
            RUNNER.CoordinatorRequirementAssessmentWire(
                "R1", "partial", (disposition,)
            ),
        ),
        assignment=None,
        rationale="The evidence remains partial.",
    )
    current = (
        RUNNER.RequirementEvidence(
            "R1", "Identify the requested answer.", status="missing"
        ),
    )

    normalized = RUNNER._normalize_wire_coordinator_plan(
        wire,
        fact_handles=handles,
        canonical_facts={"F1": fact},
        current_ledger=current,
    )

    assert normalized.requirements[0].candidate_dispositions[0].basis == "inferred"


def test_cached_normalized_payload_is_replayed_without_provider_call():
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace="v21-cache")
    payload = RUNNER.WorkerReflection(
        status="partial",
        relevant_fact_ids=("F1",),
        candidate_updates=(),
        contradictions=(),
        remaining_gap="The candidate role remains unresolved.",
        next_query=None,
        closing_search_justification=None,
        candidate_dispositions=(_candidate(),),
    )
    validator = partial(
        RUNNER._validate_reflection_payload,
        allowed_fact_ids={"F1"},
        attempted_queries=(),
        original_question="Which candidate?",
    )
    first_provider = _Provider([_response(msgspec.to_builtins(payload))])
    first = RUNNER._structured_call(
        response_name="v21_cache_replay",
        response_type=RUNNER.WorkerReflection,
        system_prompt="System prompt.",
        user_prompt="User prompt.",
        max_tokens=1_000,
        cache=cache,
        provider_call=first_provider,
        cost_budget=CostBudget(0.10),
        payload_validator=validator,
    )
    replay = RUNNER._structured_call(
        response_name="v21_cache_replay",
        response_type=RUNNER.WorkerReflection,
        system_prompt="System prompt.",
        user_prompt="User prompt.",
        max_tokens=1_000,
        cache=cache,
        provider_call=lambda _body: (_ for _ in ()).throw(
            AssertionError("cached normalization performed a provider call")
        ),
        cost_budget=CostBudget(0.10),
        payload_validator=validator,
    )

    assert first.payload.candidate_dispositions[0].basis == "inferred"
    assert replay.payload.candidate_dispositions[0].basis == "inferred"
    assert replay.cache_hit is True
    assert replay.provider_calls == 0


def test_unknown_fact_id_remains_a_domain_failure_with_one_targeted_retry():
    payload = RUNNER.WorkerReflection(
        status="partial",
        relevant_fact_ids=("F1",),
        candidate_updates=(),
        contradictions=(),
        remaining_gap="The candidate role remains unresolved.",
        next_query=None,
        closing_search_justification=None,
        candidate_dispositions=(
            msgspec.structs.replace(_candidate(), fact_ids=("UNKNOWN",)),
        ),
    )
    provider = _Provider(
        [
            _response(msgspec.to_builtins(payload)),
            _response(msgspec.to_builtins(payload)),
        ]
    )
    with pytest.raises(RUNNER.ProviderResponseError):
        RUNNER._structured_call(
            response_name="v21_unknown_id",
            response_type=RUNNER.WorkerReflection,
            system_prompt="System prompt.",
            user_prompt="User prompt.",
            max_tokens=1_000,
            cache=LLMResponseCache(_MemoryStore(), namespace="v21-test"),
            provider_call=provider,
            cost_budget=CostBudget(0.10),
            payload_validator=partial(
                RUNNER._validate_reflection_payload,
                allowed_fact_ids={"F1"},
                attempted_queries=(),
                original_question="Which candidate?",
            ),
        )
    assert provider.calls == 2


def test_unsupported_quote_remains_a_domain_failure_with_one_targeted_retry():
    payload = RUNNER.ExtractionPayload(
        facts=(
            RUNNER.FactPayload(
                fact_id="F1",
                claim="Candidate A was founded in 1900.",
                exact_quote="Invented source text.",
                passage_handle="P1",
                requirement_ids=("R1",),
            ),
        ),
        requirement_updates=(),
    )
    provider = _Provider(
        [
            _response(msgspec.to_builtins(payload)),
            _response(msgspec.to_builtins(payload)),
        ]
    )
    with pytest.raises(RUNNER.ProviderResponseError):
        RUNNER._structured_call(
            response_name="v21_unsupported_quote",
            response_type=RUNNER.ExtractionPayload,
            system_prompt="System prompt.",
            user_prompt="User prompt.",
            max_tokens=1_000,
            cache=LLMResponseCache(_MemoryStore(), namespace="v21-test"),
            provider_call=provider,
            cost_budget=CostBudget(0.10),
            payload_validator=partial(
                RUNNER._validate_extraction_payload,
                requirement_ids={"R1"},
                passages={"P1": "Candidate A was founded in 1900."},
            ),
        )
    assert provider.calls == 2


def test_unknown_relationship_id_is_rejected_by_the_host_allowlist():
    with pytest.raises(ValueError, match="unknown relationship ID"):
        RUNNER._normalize_candidate_disposition_payload(
            msgspec.structs.replace(
                _candidate(), relationship_ids=("invented-relationship",)
            ),
            allowed_fact_ids={"F1"},
            allowed_relationship_ids={"known-relationship"},
        )


def test_host_transition_failure_does_not_buy_a_repair_retry():
    payload = RUNNER.FinalAnswerPayload(
        answer="Candidate A",
        evidence_status="best_effort",
        cited_fact_ids=(),
        unresolved=("Evidence remains incomplete.",),
    )
    provider = _Provider(
        [
            _response(msgspec.to_builtins(payload)),
            _response(msgspec.to_builtins(payload)),
        ]
    )

    def fail_host(_payload: object) -> object:
        raise RUNNER.HostInvariantError("synthetic host transition failure")

    with pytest.raises(RUNNER.ProviderResponseError) as error:
        RUNNER._structured_call(
            response_name="v21_host_transition",
            response_type=RUNNER.FinalAnswerPayload,
            system_prompt="System prompt.",
            user_prompt="User prompt.",
            max_tokens=1_000,
            cache=LLMResponseCache(_MemoryStore(), namespace="v21-test"),
            provider_call=provider,
            cost_budget=CostBudget(0.10),
            payload_validator=fail_host,
        )

    assert provider.calls == 1
    assert error.value.attempt_diagnostics[-1].stage == "host_transition"
    assert error.value.attempt_diagnostics[-1].reason_code == (
        "host_transition_failure"
    )


def test_extraction_validator_fails_closed_for_unknown_relationship_ids():
    quote = "Candidate A was founded in 1900."
    payload = RUNNER.ExtractionPayload(
        facts=(
            RUNNER.FactPayload(
                "F1",
                quote,
                quote,
                "P1",
                ("R1",),
                "candidate-a",
                "support",
                ("invented-relationship",),
            ),
        ),
        requirement_updates=(),
    )
    with pytest.raises(ValueError, match="unknown relationship ID"):
        RUNNER._validate_extraction_payload(
            payload,
            requirement_ids={"R1"},
            passages={"P1": quote},
            allowed_relationship_ids=set(),
        )


def test_reflection_validator_fails_closed_for_unknown_relationship_ids():
    payload = RUNNER.WorkerReflection(
        "partial",
        ("F1",),
        (),
        (),
        "The role remains unresolved.",
        None,
        None,
        candidate_dispositions=(
            _candidate(relationship_ids=("invented-relationship",)),
        ),
    )
    with pytest.raises(ValueError, match="unknown relationship ID"):
        RUNNER._validate_reflection_payload(
            payload,
            allowed_fact_ids={"F1"},
            allowed_relationship_ids=set(),
            attempted_queries=(),
            original_question="Which candidate?",
        )


def test_packet_validator_fails_closed_for_unknown_relationship_ids():
    payload = RUNNER.PacketSynthesis(
        "partial",
        ("F1",),
        (),
        (),
        (),
        "The role remains unresolved.",
        None,
        candidate_dispositions=(_candidate(relationship_ids=("invented",)),),
        candidate_fact_ids=("F1",),
    )
    with pytest.raises(ValueError, match="unknown relationship ID"):
        RUNNER._validate_packet_synthesis(
            payload,
            relevant_fact_ids={"F1"},
            allowed_relationship_ids=set(),
        )


def test_coordinator_validator_fails_closed_for_unknown_relationship_ids():
    handles = RUNNER.CoordinatorFactHandleMap(
        case_scope="case",
        pairs=(("fh_0000000001_1", "F1"),),
        mapping_sha256="x",
    )
    wire = RUNNER.CoordinatorPlanWire(
        "finalize",
        (
            RUNNER.CoordinatorRequirementAssessmentWire(
                "R1",
                "partial",
                (
                    _candidate(
                        fact_ids=("fh_0000000001_1",),
                        relationship_ids=("invented",),
                    ),
                ),
            ),
        ),
        None,
        "The role remains unresolved.",
    )
    current = (
        RUNNER.RequirementEvidence("R1", "Identify the requested answer."),
    )
    fact = {
        "fact_id": "F1",
        "claim": "Candidate A was founded in 1900.",
        "exact_quote": "Candidate A was founded in 1900.",
        "passage_id": "P1",
        "requirement_ids": ("R1",),
        "candidate_handle": "candidate-a",
        "candidate_disposition": "support",
        "relationship_ids": (),
        "deterministic_rejection": False,
        "basis": "unspecified",
        "assumptions": (),
        "rationale": "",
    }
    with pytest.raises(ValueError, match="unknown relationship ID"):
        RUNNER._normalize_wire_coordinator_plan(
            wire,
            fact_handles=handles,
            canonical_facts={"F1": fact},
            current_ledger=current,
        )


def test_domain_fallback_returns_canonical_reflection_without_extra_provider_call():
    invalid = RUNNER.WorkerReflection(
        "partial",
        ("F1",),
        (),
        (),
        "The role remains unresolved.",
        "Which candidate should be selected?",
        None,
        candidate_dispositions=(),
    )
    repaired = RUNNER.WorkerReflection(
        "partial",
        ("F1",),
        (),
        (),
        "The role remains unresolved.",
        None,
        None,
        candidate_dispositions=(_candidate(),),
    )
    provider = _Provider(
        [
            _response(msgspec.to_builtins(invalid)),
            _response(msgspec.to_builtins(invalid)),
        ]
    )
    audit: list[dict[str, object]] = []
    result = RUNNER._structured_call(
        response_name="v21_reflection_domain_fallback",
        response_type=RUNNER.WorkerReflection,
        system_prompt="System prompt.",
        user_prompt="User prompt.",
        max_tokens=1_000,
        cache=LLMResponseCache(_MemoryStore(), namespace="v21-test"),
        provider_call=provider,
        cost_budget=CostBudget(0.10),
        payload_validator=partial(
            RUNNER._validate_reflection_payload,
            allowed_fact_ids={"F1"},
            allowed_relationship_ids=set(),
            attempted_queries=(),
            original_question="Which candidate should be selected?",
            audit=audit,
        ),
        domain_fallback=lambda _payload: repaired,
    )

    assert result.payload.candidate_dispositions[0].basis == "inferred"
    assert result.record.fallback_reason == "domain_fallback"
    assert result.provider_calls == 2
    assert provider.calls == 2
    assert result.record.attempt_diagnostics[-1].reason_code == (
        "focused_query_repeats_original"
    )
    assert all(
        set(row) <= {"context", "original", "normalized", "reasons"}
        for row in audit
    )


@pytest.mark.parametrize("validator_name", ("reflection", "packet"))
def test_duplicate_candidate_disposition_is_audited(validator_name: str):
    duplicate = _candidate()
    audit: list[dict[str, object]] = []
    if validator_name == "reflection":
        normalized = RUNNER._validate_reflection_payload(
            RUNNER.WorkerReflection(
                "partial",
                ("F1",),
                (),
                (),
                "The role remains unresolved.",
                None,
                None,
                candidate_dispositions=(duplicate, duplicate),
            ),
            allowed_fact_ids={"F1"},
            allowed_relationship_ids=set(),
            attempted_queries=(),
            original_question="Which candidate?",
            audit=audit,
        )
        rows = normalized.candidate_dispositions
    else:
        normalized = RUNNER._validate_packet_synthesis(
            RUNNER.PacketSynthesis(
                "partial",
                ("F1",),
                (),
                (),
                (),
                "The role remains unresolved.",
                None,
                candidate_dispositions=(duplicate, duplicate),
                candidate_fact_ids=("F1",),
            ),
            relevant_fact_ids={"F1"},
            allowed_relationship_ids=set(),
            audit=audit,
        )
        rows = normalized.candidate_dispositions

    assert len(rows) == 1
    events = [
        row
        for row in audit
        if "deduplicated_candidate_disposition" in row.get("reasons", ())
    ]
    assert len(events) == 1
    assert events[0]["original"]["candidate_handle"] == "candidate-a"
    assert "rationale" not in events[0]["original"]
