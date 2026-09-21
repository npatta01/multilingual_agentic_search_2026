from __future__ import annotations

from dataclasses import asdict

import pytest

from mast_retrieval.subresearch import (
    CandidateDisposition,
    EvidencePacket,
    RequirementEvidence,
    ResearchUsage,
    SubresearcherLimits,
    merge_candidate_assessments,
    merge_requirement_evidence,
    unresolved_assumptions,
    validate_evidence_packet,
)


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


def _packet(
    *,
    status: str = "supported",
    accepted_fact_ids: tuple[str, ...] = ("F1",),
    candidate_dispositions: tuple[CandidateDisposition, ...] = (),
    remaining_gap: str | None = None,
) -> EvidencePacket:
    return EvidencePacket(
        assignment_id="A1",
        need="Identify the requested candidate.",
        status=status,
        attempted_queries=(),
        documents=(),
        accepted_fact_ids=accepted_fact_ids,
        candidate_updates=(),
        candidate_rejections=(),
        contradictions=(),
        remaining_gap=remaining_gap,
        suggested_next_investigation=None,
        suggested_strategy_justified=False,
        usage=ResearchUsage(),
        candidate_dispositions=candidate_dispositions,
    )


def test_legacy_unspecified_and_grounded_inference() -> None:
    legacy = CandidateDisposition("candidate-a", "support", ("F1",), ())
    grounded = CandidateDisposition(
        "candidate-a",
        "support",
        ("F1",),
        (),
        "inferred",
        (),
        "The source observation identifies this candidate.",
    )

    assert legacy.basis == "unspecified"
    assert grounded.assumptions == ()
    current = RequirementEvidence(
        "R1",
        "Identify the requested candidate.",
        "missing",
    )
    updated = merge_requirement_evidence(
        current,
        assignment_id="A1",
        packet=_packet(candidate_dispositions=(grounded,)),
        canonical_facts=_canonical_facts("F1"),
    )
    assert updated.status == "partial"
    assert updated.support_fact_ids == ("F1",)


def test_unresolved_supporting_assumptions_downgrade_supported_requirement() -> None:
    assessment = CandidateDisposition(
        "candidate-a",
        "support",
        ("F1",),
        (),
        "inferred",
        ("the two names refer to the same person",),
        "The linkage is inferred from the source context.",
    )
    current = RequirementEvidence(
        "R1",
        "Identify the requested candidate.",
        "supported",
        ("F1",),
        candidate_dispositions=(assessment,),
    )

    updated = merge_requirement_evidence(
        current,
        assignment_id="A1",
        packet=_packet(),
        canonical_facts=_canonical_facts("F1"),
    )

    assert updated.status == "partial"
    assert unresolved_assumptions(updated.candidate_dispositions, ("F1",)) == (
        "the two names refer to the same person",
    )


def test_unrelated_uncertain_alternative_does_not_downgrade_support() -> None:
    supporting = CandidateDisposition("candidate-a", "support", ("F1",), ())
    alternative = CandidateDisposition(
        "candidate-b",
        "uncertain",
        ("F2",),
        (),
        "inferred",
        ("the alternative identity is unresolved",),
        "The source leaves another candidate possible.",
    )
    current = RequirementEvidence(
        "R1",
        "Identify the requested candidate.",
        "supported",
        ("F1",),
        candidate_dispositions=(supporting,),
    )

    updated = merge_requirement_evidence(
        current,
        assignment_id="A1",
        packet=_packet(candidate_dispositions=(alternative,)),
        canonical_facts=_canonical_facts("F1", "F2"),
    )

    assert updated.status == "supported"
    assert unresolved_assumptions(updated.candidate_dispositions, ("F1",)) == ()


def test_explicit_revision_records_displaced_assessment() -> None:
    old = CandidateDisposition(
        "candidate-a",
        "support",
        ("F1",),
        (),
        "inferred",
        ("the two records refer to the same person",),
        "The identity link was provisional.",
    )
    replacement = CandidateDisposition(
        "candidate-a",
        "support",
        ("F2",),
        (),
        "direct",
        (),
        "A direct source resolves the identity.",
        True,
    )
    active, displaced = merge_candidate_assessments((old,), (replacement,))

    assert active == (replacement,)
    assert displaced == (old,)
    assert unresolved_assumptions(active, ("F2",)) == ()

    current = RequirementEvidence(
        "R1",
        "Identify the requested candidate.",
        "partial",
        ("F1",),
        candidate_dispositions=(old,),
    )
    updated = merge_requirement_evidence(
        current,
        assignment_id="A1",
        packet=_packet(
            status="partial",
            accepted_fact_ids=("F2",),
            candidate_dispositions=(replacement,),
            remaining_gap="The prior linkage has been replaced.",
        ),
        canonical_facts=_canonical_facts("F1", "F2"),
    )

    assert updated.candidate_dispositions == (replacement,)
    assert updated.assessment_history == (old,)
    assert updated.support_fact_ids == ("F2",)


def test_revision_keeps_reject_until_requirement_correction() -> None:
    rejected = CandidateDisposition("candidate-a", "reject", ("F1",), ())
    replacement = CandidateDisposition(
        "candidate-a",
        "support",
        ("F1",),
        (),
        "direct",
        (),
        "A later source states the candidate directly.",
        True,
    )
    active, displaced = merge_candidate_assessments((rejected,), (replacement,))
    assert active == (rejected, replacement)
    assert displaced == ()
    updated = merge_requirement_evidence(
        RequirementEvidence(
            "R1",
            "Identify the requested candidate.",
            candidate_dispositions=(rejected,),
        ),
        assignment_id="A1",
        packet=_packet(
            status="partial",
            accepted_fact_ids=("F1",),
            candidate_dispositions=(replacement,),
            remaining_gap="The prior rejection needs explicit correction.",
        ),
        canonical_facts=_canonical_facts("F1"),
    )

    assert updated.support_fact_ids == ()
    assert updated.candidate_dispositions == (rejected, replacement)
    assert updated.assessment_history == ()


def test_audit_reject_does_not_block_corrected_support() -> None:
    rejected = CandidateDisposition("candidate-a", "reject", ("F1",), ())
    updated = merge_requirement_evidence(
        RequirementEvidence(
            "R1",
            "Identify the requested candidate.",
            assessment_history=(rejected,),
        ),
        assignment_id="A1",
        packet=_packet(
            status="partial",
            accepted_fact_ids=("F1",),
            candidate_dispositions=(
                CandidateDisposition("candidate-a", "support", ("F1",), ()),
            ),
            remaining_gap="The requirement still needs broader coverage.",
        ),
        canonical_facts=_canonical_facts("F1"),
    )

    assert updated.support_fact_ids == ("F1",)
    assert updated.assessment_history == (rejected,)


@pytest.mark.parametrize(
    "changes",
    (
        {"revises_prior": True, "fact_ids": ("F1",)},
        {"revises_prior": True, "rationale": "reason", "fact_ids": ()},
    ),
)
def test_explicit_revision_requires_reason_and_fact_provenance(
    changes: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="revision|rationale|fact"):
        CandidateDisposition("candidate-a", "support", **changes)


def test_evidence_packet_round_trips_assessment_metadata() -> None:
    payload: dict[str, object] = {
        "assignment_id": "A1",
        "need": "Identify the requested candidate.",
        "status": "partial",
        "attempted_queries": [],
        "documents": [],
        "accepted_fact_ids": ["F1"],
        "candidate_updates": [],
        "candidate_rejections": [],
        "contradictions": [],
        "remaining_gap": "The linkage remains unresolved.",
        "suggested_next_investigation": None,
        "suggested_strategy_justified": False,
        "usage": {
            "searches": 0,
            "documents": 0,
            "provider_calls": 0,
            "cache_hits": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": 0,
            "cost_usd": 0.0,
        },
        "candidate_dispositions": [
            {
                "candidate_handle": "candidate-a",
                "disposition": "support",
                "fact_ids": ["F1"],
                "relationship_ids": [],
                "basis": "inferred",
                "assumptions": ["the two records refer to the same person"],
                "rationale": "The linkage is inferred from the source context.",
                "revises_prior": False,
            }
        ],
    }

    packet = validate_evidence_packet(
        payload,
        allowed_fact_ids={"F1"},
        limits=SubresearcherLimits(),
    )
    serialized = asdict(packet)
    reparsed = validate_evidence_packet(
        {
            **serialized,
            "attempted_queries": [],
            "documents": [],
            "candidate_dispositions": [asdict(packet.candidate_dispositions[0])],
        },
        allowed_fact_ids={"F1"},
        limits=SubresearcherLimits(),
    )
    assert reparsed.candidate_dispositions == packet.candidate_dispositions
