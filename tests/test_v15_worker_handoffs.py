from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import msgspec

from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget
from mast_retrieval.subresearch import GlobalResearchLimits, SubresearcherLimits
from test_budgeted_subresearcher_trial import _MemoryStore
from test_requirement_contract_regressions import RUNNER
from test_requirement_contract_regressions import _pool as _contract_pool


def _invalid_direct_assessment() -> object:
    return RUNNER.CandidateDispositionPayload(
        candidate_handle="candidate-a",
        disposition="support",
        fact_ids=("F1",),
        basis="direct",
        assumptions=("The candidate role remains unresolved.",),
        rationale="The quote is direct, but the candidate role is inferred.",
    )


def test_reflection_repair_normalizes_direct_assumption_and_keeps_audit() -> None:
    reflection = RUNNER.WorkerReflection(
        status="partial",
        relevant_fact_ids=("F1",),
        candidate_updates=(),
        contradictions=(),
        remaining_gap="The candidate role remains unresolved.",
        next_query=None,
        closing_search_justification=None,
        candidate_dispositions=(_invalid_direct_assessment(),),
    )
    audit: list[dict[str, object]] = []

    repaired = RUNNER._repair_worker_reflection(
        reflection,
        allowed_fact_ids={"F1"},
        audit=audit,
    )

    row = repaired.candidate_dispositions[0]
    assert row.basis == "inferred"
    assert row.assumptions == ("The candidate role remains unresolved.",)
    assert row.rationale == "The quote is direct, but the candidate role is inferred."
    RUNNER._validate_reflection_payload(
        repaired,
        allowed_fact_ids={"F1"},
        attempted_queries=(),
        original_question="Which candidate?",
    )
    assert audit[0]["original"]["basis"] == "direct"
    assert audit[0]["normalized"]["basis"] == "inferred"


def test_packet_repair_normalizes_direct_assumption_and_keeps_audit() -> None:
    synthesis = RUNNER.PacketSynthesis(
        status="partial",
        accepted_fact_ids=("F1",),
        candidate_updates=(),
        candidate_rejections=(),
        contradictions=(),
        remaining_gap="The candidate role remains unresolved.",
        suggested_next_investigation=None,
        candidate_dispositions=(_invalid_direct_assessment(),),
        candidate_fact_ids=("F1",),
    )
    audit: list[dict[str, object]] = []

    repaired = RUNNER._repair_packet_synthesis(
        synthesis,
        relevant_fact_ids={"F1"},
        audit=audit,
    )

    row = repaired.candidate_dispositions[0]
    assert row.basis == "inferred"
    assert row.assumptions == ("The candidate role remains unresolved.",)
    RUNNER._validate_packet_synthesis(
        repaired,
        relevant_fact_ids={"F1"},
    )
    assert audit[0]["original"]["basis"] == "direct"
    assert audit[0]["normalized"]["basis"] == "inferred"


def test_missing_rationale_withholds_authoritative_candidate_judgment() -> None:
    row = msgspec.structs.replace(
        _invalid_direct_assessment(),
        basis="inferred",
        rationale="",
    )
    reflection = RUNNER.WorkerReflection(
        "partial",
        ("F1",),
        (),
        (),
        "The candidate role remains unresolved.",
        None,
        None,
        candidate_dispositions=(row,),
    )

    repaired = RUNNER._repair_worker_reflection(
        reflection,
        allowed_fact_ids={"F1"},
    )

    assert repaired.candidate_dispositions == ()
    RUNNER._validate_reflection_payload(
        repaired,
        allowed_fact_ids={"F1"},
        attempted_queries=(),
        original_question="Which candidate?",
    )


def test_unknown_candidate_fact_is_dropped_and_audited() -> None:
    row = msgspec.structs.replace(
        _invalid_direct_assessment(),
        fact_ids=("F_UNKNOWN",),
    )
    reflection = RUNNER.WorkerReflection(
        "partial",
        ("F1",),
        (),
        (),
        "The candidate role remains unresolved.",
        None,
        None,
        candidate_dispositions=(row,),
    )
    audit: list[dict[str, object]] = []

    repaired = RUNNER._repair_worker_reflection(
        reflection,
        allowed_fact_ids={"F1"},
        audit=audit,
    )

    assert repaired.candidate_dispositions == ()
    assert audit[0]["normalized"] is None
    RUNNER._validate_reflection_payload(
        repaired,
        allowed_fact_ids={"F1"},
        attempted_queries=(),
        original_question="Which candidate?",
    )


def test_extraction_repair_keeps_quote_but_clears_unknown_requirement_scope() -> None:
    quote = "Candidate A was founded in 1900."
    fact = RUNNER.FactPayload(
        fact_id="F1",
        claim=quote,
        exact_quote=quote,
        passage_handle="P1",
        requirement_ids=("UNKNOWN_REQUIREMENT",),
        candidate_handle="candidate-a",
        candidate_disposition="support",
        basis="direct",
    )
    audit: list[dict[str, object]] = []

    repaired = RUNNER._repair_extraction_payload(
        RUNNER.ExtractionPayload((fact,), ()),
        requirement_ids={"R1"},
        passages={"P1": quote},
        audit=audit,
    )

    assert len(repaired.facts) == 1
    kept = repaired.facts[0]
    assert kept.requirement_ids == ()
    assert kept.candidate_disposition == "uncertain"
    assert kept.basis == "unspecified"
    assert audit[0]["original"]["requirement_ids"] == ("UNKNOWN_REQUIREMENT",)
    assert audit[0]["normalized"]["requirement_ids"] == ()
    RUNNER._validate_extraction_payload(
        repaired,
        requirement_ids={"R1"},
        passages={"P1": quote},
    )


def test_extraction_repair_drops_forged_quote_even_with_valid_scope() -> None:
    fact = RUNNER.FactPayload(
        fact_id="F1",
        claim="Candidate A was founded in 1900.",
        exact_quote="Forged source text.",
        passage_handle="P1",
        requirement_ids=("R1",),
    )

    repaired = RUNNER._repair_extraction_payload(
        RUNNER.ExtractionPayload((fact,), ()),
        requirement_ids={"R1"},
        passages={"P1": "Candidate A was founded in 1900."},
    )

    assert repaired.facts == ()


def test_local_protocol_failure_requires_only_validation_diagnostics() -> None:
    local = RUNNER.ProviderResponseError(
        diagnostics=(
            RUNNER.StructuredCallDiagnostic(1, "schema_validation", "invalid"),
            RUNNER.StructuredCallDiagnostic(2, "domain_validation", "invalid"),
        )
    )
    assert RUNNER._is_local_protocol_failure(
        local, stage="worker_reflection"
    )
    assert not RUNNER._is_local_protocol_failure(local, stage="document_search")

    provenance = RUNNER.ProviderProvenanceError(
        diagnostics=(
            RUNNER.StructuredCallDiagnostic(1, "domain_validation", "unexpected"),
        )
    )
    assert not RUNNER._is_local_protocol_failure(
        provenance, stage="worker_reflection"
    )

    mixed = RUNNER.ProviderResponseError(
        diagnostics=(
            RUNNER.StructuredCallDiagnostic(1, "schema_validation", "invalid"),
            RUNNER.StructuredCallDiagnostic(2, "provider_response", "invalid_json"),
        )
    )
    assert not RUNNER._is_local_protocol_failure(mixed, stage="evidence_packet")


class _QueuedProvider:
    def __init__(self, payloads: list[dict[str, object]]) -> None:
        self.payloads = list(payloads)
        self.calls = 0

    def __call__(self, body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        self.calls += 1
        payload = self.payloads.pop(0)
        return (
            {
                "model": RUNNER.MODEL_ID,
                "provider": "OpenAI",
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001},
                "choices": [{"message": {"content": json.dumps(payload)}}],
            },
            0.01,
        )


def _two_requirement_pool() -> object:
    base = _contract_pool()
    question = base.question
    p2_text = "The first source names the award recipient."
    p3_text = "The second source confirms the award record."
    p2 = replace(
        base.passages[0],
        passage_id="P2",
        docid="D2",
        end_char=len(p2_text),
        text=p2_text,
        text_sha256=hashlib.sha256(p2_text.encode()).hexdigest(),
    )
    p3 = replace(
        base.passages[0],
        passage_id="P3",
        docid="D3",
        end_char=len(p3_text),
        text=p3_text,
        text_sha256=hashlib.sha256(p3_text.encode()).hexdigest(),
    )
    second = RUNNER.OriginalRequirement(
        requirement_id="R2",
        need="Find the confirming award record.",
        acceptance_condition="A quote confirms the award record.",
    )
    return replace(
        base,
        passages=(*base.passages, p2, p3),
        original_requirements=(*base.original_requirements, second),
        question_sha256=hashlib.sha256(question.encode()).hexdigest(),
    )


def _wire_plan(
    *,
    statuses: tuple[tuple[str, str], ...],
    assignment: tuple[str, str, str] | None,
) -> dict[str, object]:
    assignment_payload = None
    if assignment is not None:
        assignment_payload = {
            "assignment_id": assignment[0],
            "parent_need_ids": [assignment[1]],
            "need": assignment[2],
            "initial_query": (
                "alpha first evidence"
                if assignment[1] == "R1"
                else "beta second evidence"
            ),
        }
    return {
        "decision": "delegate" if assignment_payload else "finalize",
        "requirements": [
            {
                "requirement_id": requirement_id,
                "status": status,
                "candidate_dispositions": [],
            }
            for requirement_id, status in statuses
        ],
        "assignment": assignment_payload,
        "rationale": "Continue bounded evidence review.",
        "corrections": [],
    }


def _extraction_payload(
    *, fact_id: str, requirement_id: str, quote: str
) -> dict[str, object]:
    return {
        "facts": [
            {
                "fact_id": fact_id,
                "claim": quote,
                "exact_quote": quote,
                "passage_handle": "P1",
                "requirement_ids": [requirement_id],
                "candidate_handle": "candidate-a",
                "candidate_disposition": "support",
            }
        ],
        "requirement_updates": [],
    }


def _reflection_payload(fact_id: str, *, gap: str) -> dict[str, object]:
    return {
        "status": "partial",
        "relevant_fact_ids": [fact_id],
        "candidate_updates": [],
        "contradictions": [],
        "remaining_gap": gap,
        "next_query": None,
        "closing_search_justification": None,
        "candidate_dispositions": [
            {
                "candidate_handle": "candidate-a",
                "disposition": "support",
                "fact_ids": [fact_id],
                "relationship_ids": [],
            }
        ],
    }


def _packet_payload(fact_id: str) -> dict[str, object]:
    return {
        "status": "supported",
        "accepted_fact_ids": [fact_id],
        "candidate_updates": [],
        "candidate_rejections": [],
        "contradictions": [],
        "remaining_gap": None,
        "suggested_next_investigation": None,
        "candidate_fact_ids": [fact_id],
        "candidate_dispositions": [
            {
                "candidate_handle": "candidate-a",
                "disposition": "support",
                "fact_ids": [fact_id],
                "relationship_ids": [],
            }
        ],
    }


def test_coordinator_continues_after_local_worker_protocol_failure(
    tmp_path: Path, monkeypatch
) -> None:
    pool = _two_requirement_pool()
    first_fact = "A1S1D1F1"
    second_fact = "A2S1D1F2"
    provider = _QueuedProvider(
        [
            _wire_plan(
                statuses=(("R1", "missing"), ("R2", "missing")),
                assignment=("A1", "R1", "Find first source."),
            ),
            _extraction_payload(
                fact_id="F1", requirement_id="R1", quote="first source names"
            ),
            _reflection_payload(first_fact, gap="The first source remains incomplete."),
            _reflection_payload(first_fact, gap="The first source remains incomplete."),
            _wire_plan(
                statuses=(("R1", "partial"), ("R2", "missing")),
                assignment=("A2", "R2", "Find second source."),
            ),
            _extraction_payload(
                fact_id="F2", requirement_id="R2", quote="second source confirms"
            ),
            _reflection_payload(second_fact, gap="The second source was scoped."),
            _packet_payload(second_fact),
            _wire_plan(
                statuses=(("R1", "partial"), ("R2", "supported")), assignment=None
            ),
            {
                "answer": "Insufficient evidence.",
                "cited_fact_ids": [],
                "answer_kind": "insufficient_evidence",
            },
        ]
    )
    original_validator = RUNNER._validate_reflection_payload

    def fail_first_reflection(reflection, **kwargs):
        if first_fact in reflection.relevant_fact_ids:
            raise ValueError("synthetic exhausted reflection domain failure")
        return original_validator(reflection, **kwargs)

    monkeypatch.setattr(RUNNER, "_validate_reflection_payload", fail_first_reflection)

    def search(_pool, query, *, seen_docids, limit):
        assert limit == 1
        passage = pool.passages[1] if query.startswith("alpha") else pool.passages[2]
        if passage.docid in seen_docids:
            return ()
        return (
            RUNNER.CachedDocument(
                passage.docid,
                passage.docid,
                1.0,
                passage.passage_id,
                (passage.passage_id,),
                (passage,),
            ),
        )

    result = RUNNER.run_coordinated_qid(
        pool,
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="v15-integration"),
        provider_call=provider,
        cost_budget=CostBudget(RUNNER._finalization_reserve() + 0.50),
        document_search=search,
        local_limits=SubresearcherLimits(1, 1, 1),
        global_limits=GlobalResearchLimits(3, 3, 2, 2),
    )

    assert result.stop_reason is None
    assert result.subresearchers == 2
    assert result.coordinator_steps == 3
    assert result.answer.evidence_status == "best_effort"
    interruption_path = (
        tmp_path / "run" / "step-01" / "worker" / "research-interruption.json"
    )
    interruption = json.loads(
        interruption_path.read_text()
    )
    assert interruption["stop_reason"] == "LocalProtocolFailure"
    assert interruption["error_type"] == "ProviderResponseError"
    assert {row["stage"] for row in interruption["attempt_diagnostics"]} == {
        "domain_validation"
    }


def test_auth_and_budget_failures_are_not_local_protocol_failures() -> None:
    auth = RUNNER.ProviderConfigurationError(
        diagnostics=(
            RUNNER.StructuredCallDiagnostic(1, "domain_validation", "auth_error"),
        )
    )
    assert not RUNNER._is_local_protocol_failure(auth, stage="worker_reflection")
    assert not RUNNER._is_local_protocol_failure(
        RUNNER.CostCapExceeded("budget", spent_usd=0.1),
        stage="worker_reflection",
    )
