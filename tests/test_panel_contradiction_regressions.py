from __future__ import annotations

import hashlib

import pytest

from mast_retrieval.subresearch import (
    CandidateDisposition,
    EvidencePacket,
    RequirementEvidence,
    ResearchUsage,
    merge_requirement_evidence,
)


def _load_runner():
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts/run_budgeted_subresearcher_trial.py"
    spec = importlib.util.spec_from_file_location(
        "panel_contradiction_budgeted_runner", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


RUNNER = _load_runner()


def _canonical_facts(*fact_ids: str) -> dict[str, dict[str, object]]:
    return {
        fact_id: {
            "fact_id": fact_id,
            "claim": f"Claim {fact_id}",
            "exact_quote": f"Quote {fact_id}",
            "passage_id": f"passage-{fact_id}",
            "requirement_ids": ("R1",),
            "candidate_handle": None,
            "candidate_disposition": None,
            "relationship_ids": (),
            "deterministic_rejection": False,
            "basis": "unspecified",
            "assumptions": (),
            "rationale": "",
        }
        for fact_id in fact_ids
    }


def _pool():
    question = "Which candidate received the award?"
    fact = RUNNER.OriginalFact(
        fact_id="F1",
        claim="Candidate A received the award.",
        exact_quote="Candidate A received the award.",
        passage_id="P1",
        requirement_ids=("R1",),
    )
    return RUNNER.CachedPassagePool(
        qid="en-1",
        question=question,
        question_sha256=hashlib.sha256(question.encode()).hexdigest(),
        original_query_verified=True,
        passages=(),
        original_fact_ids=("F1",),
        original_documents=(),
        original_facts=(fact,),
        original_requirements=(),
    )


def _current_ledger() -> tuple[RequirementEvidence, ...]:
    return (
        RequirementEvidence(
            requirement_id="R1",
            need="Find the candidate.",
            status="partial",
            support_fact_ids=("F1",),
            contradictions=("An earlier source names Candidate B.",),
            candidate_dispositions=(
                CandidateDisposition("candidate-a", "support", ("F1",), ()),
            ),
        ),
    )


def _assessment(*, status: str, contradictions: tuple[str, ...]):
    return (
        RUNNER.RequirementAssessmentPayload(
            requirement_id="R1",
            need="Find the candidate.",
            status=status,
            support_fact_ids=("F1",),
            contradictions=contradictions,
            candidate_dispositions=(
                RUNNER.CandidateDispositionPayload(
                    "candidate-a", "support", ("F1",), ()
                ),
            ),
        ),
    )


def test_assessment_cannot_omit_prior_contradiction() -> None:
    with pytest.raises(ValueError, match="contradiction"):
        RUNNER._validate_requirement_assessments(
            _assessment(status="supported", contradictions=()),
            current_ledger=_current_ledger(),
            pool=_pool(),
        )


def test_partial_reassessment_preserves_prior_counterevidence_in_ledger() -> None:
    current = _current_ledger()
    normalized = RUNNER._validate_requirement_assessments(
        _assessment(status="partial", contradictions=()),
        current_ledger=current,
        pool=_pool(),
    )

    assert normalized[0].contradictions == current[0].contradictions
    updated = RUNNER._assessed_requirement_ledger(
        normalized,
        current_ledger=current,
    )
    assert updated[0].contradictions == current[0].contradictions
    assert updated[0].status == "partial"


def test_supported_assessment_requires_resolved_prior_contradiction() -> None:
    prior = _current_ledger()[0].contradictions
    with pytest.raises(ValueError, match="resolved|contradiction"):
        RUNNER._validate_requirement_assessments(
            _assessment(status="supported", contradictions=prior),
            current_ledger=_current_ledger(),
            pool=_pool(),
        )


def test_status_only_contradiction_survives_partial_reassessment() -> None:
    current = (
        RequirementEvidence(
            requirement_id="R1",
            need="Find the candidate.",
                status="contradicted",
                support_fact_ids=("F1",),
                candidate_dispositions=(
                    CandidateDisposition("candidate-a", "support", ("F1",), ()),
                ),
        ),
    )

    assert current[0].contradictions

    normalized = RUNNER._validate_requirement_assessments(
        _assessment(status="partial", contradictions=()),
        current_ledger=current,
        pool=_pool(),
    )
    updated = RUNNER._assessed_requirement_ledger(
        normalized,
        current_ledger=current,
    )

    assert updated[0].status == "partial"
    assert updated[0].contradictions == current[0].contradictions
    with pytest.raises(ValueError, match="resolved|contradiction"):
        RUNNER._validate_requirement_assessments(
            _assessment(status="supported", contradictions=()),
            current_ledger=updated,
            pool=_pool(),
        )


def test_status_only_contradicted_packet_keeps_dispute_with_prior_support() -> None:
    current = RequirementEvidence(
        requirement_id="R1",
        need="Find the candidate.",
            status="partial",
            support_fact_ids=("F1",),
            candidate_dispositions=(
                CandidateDisposition("candidate-a", "support", ("F1",), ()),
            ),
    )
    packet = EvidencePacket(
        assignment_id="A1",
        need="Find the candidate.",
        status="contradicted",
        attempted_queries=(),
        documents=(),
        accepted_fact_ids=(),
        candidate_updates=(),
        candidate_rejections=(),
        contradictions=(),
        remaining_gap="The conflicting evidence is not resolved.",
        suggested_next_investigation=None,
        suggested_strategy_justified=False,
        usage=ResearchUsage(),
    )

    updated = merge_requirement_evidence(
        current,
        assignment_id="A1",
        packet=packet,
        canonical_facts=_canonical_facts("F1"),
    )
    marker = RequirementEvidence(
        requirement_id="R1",
        need="Find the candidate.",
        status="contradicted",
        support_fact_ids=("F1",),
    ).contradictions

    assert updated.status == "partial"
    assert updated.contradictions == marker
