from __future__ import annotations

import pytest

from mast_retrieval.subresearch import (
    CandidateDisposition,
    EvidencePacket,
    RequirementEvidence,
    ResearchUsage,
    reduce_requirement_evidence,
)


def _fact(
    fact_id: str,
    *,
    candidate_handle: str | None = None,
    candidate_disposition: str | None = None,
    deterministic_rejection: bool = False,
) -> dict[str, object]:
    return {
        "fact_id": fact_id,
        "claim": f"Canonical claim for {fact_id}.",
        "exact_quote": f"Canonical quote for {fact_id}.",
        "passage_id": f"passage-{fact_id}",
        "requirement_ids": ("R1",),
        "candidate_handle": candidate_handle,
        "candidate_disposition": candidate_disposition,
        "relationship_ids": (),
        "deterministic_rejection": deterministic_rejection,
        "basis": "unspecified",
        "assumptions": (),
        "rationale": "",
    }


def _support(candidate: str, *fact_ids: str, **kwargs: object) -> CandidateDisposition:
    basis = kwargs.pop("basis", "inferred")
    assumptions = kwargs.pop("assumptions", ())
    rationale = kwargs.pop(
        "rationale", "The canonical source relationship is explicit."
    )
    revises_prior = kwargs.pop("revises_prior", False)
    assert not kwargs
    return CandidateDisposition(
        candidate,
        "support",
        tuple(fact_ids),
        basis=basis,
        assumptions=assumptions,
        rationale=rationale,
        revises_prior=revises_prior,
    )


def _reject(candidate: str, *fact_ids: str) -> CandidateDisposition:
    return CandidateDisposition(candidate, "reject", tuple(fact_ids))


def _packet(
    *,
    status: str = "partial",
    accepted_fact_ids: tuple[str, ...] = ("F1",),
    candidate_dispositions: tuple[CandidateDisposition, ...] = (),
) -> EvidencePacket:
    return EvidencePacket(
        assignment_id="A1",
        need="Identify the requested answer.",
        status=status,
        attempted_queries=(),
        documents=(),
        accepted_fact_ids=accepted_fact_ids,
        candidate_updates=(),
        candidate_rejections=(),
        contradictions=(),
        remaining_gap="The requested answer remains unresolved.",
        suggested_next_investigation=None,
        suggested_strategy_justified=False,
        usage=ResearchUsage(),
        candidate_dispositions=candidate_dispositions,
    )


def test_worker_merge_requires_explicit_canonical_facts() -> None:
    current = RequirementEvidence("R1", "Identify the requested answer.")
    packet = _packet(candidate_dispositions=(_support("answer-a", "F1"),))

    try:
        from mast_retrieval.subresearch import merge_requirement_evidence

        merge_requirement_evidence(current, assignment_id="A1", packet=packet)
    except TypeError as exc:
        assert "canonical_facts" in str(exc)
    else:
        raise AssertionError("canonical facts must be mandatory")


@pytest.mark.parametrize(
    "missing_field", ("exact_quote", "passage_id", "requirement_ids")
)
def test_reducer_withholds_fact_missing_required_provenance(missing_field: str) -> None:
    fact = _fact("F1")
    del fact[missing_field]

    transition = reduce_requirement_evidence(
        RequirementEvidence("R1", "Identify the requested answer."),
        canonical_facts={"F1": fact},
        proposed_dispositions=(_support("answer-a", "F1"),),
        proposed_support_fact_ids=("F1",),
        proposed_status="partial",
    )

    assert transition.requirement.support_fact_ids == ()
    assert transition.withheld_support_fact_ids == ("F1",)


def test_reducer_keeps_rejection_scoped_to_candidate_and_fact_pair() -> None:
    facts = {
        "F1": _fact("F1", candidate_handle="candidate-a"),
        "F2": _fact("F2", candidate_handle="candidate-a"),
    }
    proposed = (
        _reject("candidate-a", "F1"),
        _support("candidate-a", "F2", basis="direct"),
    )

    transition = reduce_requirement_evidence(
        RequirementEvidence("R1", "Identify the requested answer."),
        canonical_facts=facts,
        proposed_dispositions=proposed,
        proposed_support_fact_ids=("F1", "F2"),
        proposed_status="partial",
    )

    assert transition.requirement.support_fact_ids == ("F2",)
    assert transition.withheld_support_fact_ids == ("F1",)


def test_reducer_uses_complete_canonical_metadata_for_support() -> None:
    facts = {
        "F1": _fact("F1", candidate_handle="source-a"),
        "F2": _fact(
            "F2", candidate_handle="source-b", candidate_disposition="uncertain"
        ),
        "F3": _fact("F3", candidate_handle="source-c", candidate_disposition="other"),
        "F4": _fact("F4", candidate_handle="source-d", candidate_disposition="reject"),
        "F5": _fact("F5", candidate_handle="source-e", deterministic_rejection=True),
    }
    proposed = tuple(_support("answer-a", fact_id) for fact_id in facts)

    transition = reduce_requirement_evidence(
        RequirementEvidence("R1", "Identify the requested answer."),
        canonical_facts=facts,
        proposed_dispositions=proposed,
        proposed_support_fact_ids=("F1", "F2", "F3", "F4", "F5"),
        proposed_status="partial",
    )

    assert transition.requirement.support_fact_ids == ("F1",)
    assert transition.withheld_support_fact_ids == ("F2", "F3", "F4", "F5")
    assert transition.displaced_assessments == ()


def test_reducer_withholds_support_when_fact_metadata_is_missing() -> None:
    facts = {
        "F1": _fact("F1", candidate_handle="source-a"),
        "F2": {"fact_id": "F2"},
    }
    proposed = (_support("answer-a", "F1", "F2"),)

    transition = reduce_requirement_evidence(
        RequirementEvidence("R1", "Identify the requested answer."),
        canonical_facts=facts,
        proposed_dispositions=proposed,
        proposed_support_fact_ids=("F1", "F2"),
        proposed_status="partial",
    )

    assert transition.requirement.support_fact_ids == ("F1",)
    assert transition.withheld_support_fact_ids == ("F2",)


def test_reducer_allows_only_explicit_cross_candidate_inference() -> None:
    facts = {"F1": _fact("F1", candidate_handle="source-a")}
    direct = CandidateDisposition("answer-a", "support", ("F1",), basis="direct")
    inferred = _support("answer-a", "F1")

    direct_transition = reduce_requirement_evidence(
        RequirementEvidence("R1", "Identify the requested answer."),
        canonical_facts=facts,
        proposed_dispositions=(direct,),
        proposed_support_fact_ids=("F1",),
        proposed_status="partial",
    )
    inferred_transition = reduce_requirement_evidence(
        RequirementEvidence("R1", "Identify the requested answer."),
        canonical_facts=facts,
        proposed_dispositions=(inferred,),
        proposed_support_fact_ids=("F1",),
        proposed_status="partial",
    )

    assert direct_transition.requirement.support_fact_ids == ()
    assert direct_transition.withheld_support_fact_ids == ("F1",)
    assert inferred_transition.requirement.support_fact_ids == ("F1",)


def test_reducer_keeps_rejection_scoped_to_candidate_fact_pair() -> None:
    facts = {"F1": _fact("F1", candidate_handle="source-a")}
    proposed = (_reject("answer-a", "F1"), _support("answer-b", "F1"))

    transition = reduce_requirement_evidence(
        RequirementEvidence("R1", "Identify the requested answer."),
        canonical_facts=facts,
        proposed_dispositions=proposed,
        proposed_support_fact_ids=("F1",),
        proposed_status="partial",
    )

    assert transition.requirement.support_fact_ids == ("F1",)
    assert transition.requirement.candidate_dispositions == proposed


def test_reducer_requires_source_candidate_revision_for_rejected_fact() -> None:
    facts = {
        "F1": _fact(
            "F1", candidate_handle="source-a", candidate_disposition="reject"
        )
    }
    target_revision = _support("answer-a", "F1", revises_prior=True)
    source_revision = _support("source-a", "F1", revises_prior=True)

    target_transition = reduce_requirement_evidence(
        RequirementEvidence("R1", "Identify the requested answer."),
        canonical_facts=facts,
        proposed_dispositions=(target_revision,),
        proposed_support_fact_ids=("F1",),
        proposed_status="partial",
    )
    source_transition = reduce_requirement_evidence(
        RequirementEvidence("R1", "Identify the requested answer."),
        canonical_facts=facts,
        proposed_dispositions=(source_revision,),
        proposed_support_fact_ids=("F1",),
        proposed_status="partial",
    )

    assert target_transition.requirement.support_fact_ids == ()
    assert source_transition.requirement.support_fact_ids == ("F1",)


def test_reducer_preserves_contradictions_and_downgrades_status() -> None:
    current = RequirementEvidence(
        "R1",
        "Identify the requested answer.",
        status="supported",
        support_fact_ids=("F1",),
        contradictions=("Earlier sources disagree.",),
        candidate_dispositions=(_support("answer-a", "F1"),),
    )

    transition = reduce_requirement_evidence(
        current,
        canonical_facts={"F1": _fact("F1")},
        proposed_dispositions=(),
        proposed_support_fact_ids=(),
        proposed_status="supported",
        contradictions=("A new source remains unresolved.",),
    )

    assert transition.requirement.support_fact_ids == ("F1",)
    assert transition.requirement.status == "partial"
    assert transition.requirement.contradictions == (
        "Earlier sources disagree.",
        "A new source remains unresolved.",
    )


def test_reducer_retains_previously_valid_support_when_new_packet_is_missing() -> None:
    current = RequirementEvidence(
        "R1",
        "Identify the requested answer.",
        status="partial",
        support_fact_ids=("F1",),
        candidate_dispositions=(_support("answer-a", "F1"),),
    )

    transition = reduce_requirement_evidence(
        current,
        canonical_facts={"F1": _fact("F1")},
        proposed_dispositions=(),
        proposed_support_fact_ids=(),
        proposed_status="missing",
        assignment_id="A1",
    )

    assert transition.requirement.support_fact_ids == ("F1",)
    assert transition.requirement.status == "partial"
    assert transition.requirement.assignment_ids == ("A1",)


def test_reducer_records_displaced_assessment_and_withheld_ids() -> None:
    old = _support(
        "answer-a",
        "F1",
        basis="inferred",
        assumptions=("The identity remains conditional.",),
        rationale="The source linkage is conditional.",
    )
    replacement = _support(
        "answer-a",
        "F2",
        basis="direct",
        rationale="The source names it directly.",
        revises_prior=True,
    )
    current = RequirementEvidence(
        "R1",
        "Identify the requested answer.",
        status="partial",
        support_fact_ids=("F1",),
        candidate_dispositions=(old,),
    )

    transition = reduce_requirement_evidence(
        current,
        canonical_facts={"F1": _fact("F1"), "F2": _fact("F2")},
        proposed_dispositions=(replacement,),
        proposed_support_fact_ids=("F2", "F3"),
        proposed_status="partial",
    )

    assert transition.requirement.support_fact_ids == ("F2",)
    assert transition.withheld_support_fact_ids == ("F3",)
    assert transition.displaced_assessments == (old,)
    assert transition.requirement.assessment_history == (old,)
