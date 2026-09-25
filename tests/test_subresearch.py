from __future__ import annotations

import pytest

from mast_retrieval.subresearch import (
    AssignmentState,
    CandidateDisposition,
    EvidencePacket,
    GlobalResearchLimits,
    RequirementEvidence,
    ResearchUsage,
    SearchOutcome,
    SubresearcherLimits,
    classify_requirement_evidence,
    merge_requirement_evidence,
    next_assignment_action,
    reached_zero_yield_stop,
    validate_evidence_packet,
    validate_research_answer,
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


def _state(
    *, outcomes: tuple[SearchOutcome, ...] = ()
) -> AssignmentState:
    return AssignmentState(
        assignment_id="A1",
        parent_need_ids=("R1",),
        need="Find the missing target fact.",
        outcomes=outcomes,
    )


def _packet_payload(**changes: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "assignment_id": "A1",
        "need": "Find the missing target fact.",
        "status": "supported",
        "attempted_queries": [
            {
                "query": "candidate exact target",
                "purpose": "Locate direct answer evidence.",
                "outcome": "Found direct support.",
            }
        ],
        "documents": [
            {
                "document_id": "D1",
                "source_locator": "https://example.test/d1",
                "relevant": True,
                "reason": "Contains the answer statement.",
            }
        ],
        "accepted_fact_ids": ["F1"],
        "candidate_updates": ["Candidate A is now supported."],
        "candidate_rejections": [],
        "contradictions": [],
        "remaining_gap": None,
        "suggested_next_investigation": None,
        "suggested_strategy_justified": False,
        "usage": {
            "searches": 1,
            "documents": 1,
            "provider_calls": 3,
            "cache_hits": 1,
            "prompt_tokens": 120,
            "completion_tokens": 40,
            "latency_ms": 250,
            "cost_usd": 0.01,
        },
    }
    payload.update(changes)
    if payload["status"] == "supported" and payload["accepted_fact_ids"]:
        fact_ids = list(payload["accepted_fact_ids"])
        payload.setdefault("candidate_fact_ids", fact_ids)
        payload.setdefault(
            "candidate_dispositions",
            [
                {
                    "candidate_handle": "candidate-a",
                    "disposition": "support",
                    "fact_ids": fact_ids,
                    "relationship_ids": [],
                }
            ],
        )
    return payload


def test_default_budgets_match_approved_design() -> None:
    assert SubresearcherLimits() == SubresearcherLimits(
        max_searches=3,
        documents_per_search=5,
        max_documents=15,
    )
    assert GlobalResearchLimits() == GlobalResearchLimits(
        max_searches=13,
        max_documents=65,
        max_subresearchers=8,
        max_consecutive_zero_yield_subresearchers=2,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    (("max_searches", 0), ("documents_per_search", -1), ("max_documents", 0)),
)
def test_subresearcher_limits_must_be_positive(field: str, value: int) -> None:
    values = {
        "max_searches": 3,
        "documents_per_search": 5,
        "max_documents": 15,
    }
    values[field] = value

    with pytest.raises(ValueError, match=field):
        SubresearcherLimits(**values)


def test_third_search_stops_without_grounded_or_semantic_progress() -> None:
    state = _state(
        outcomes=(
            SearchOutcome("q1", ("D1",), (), False),
            SearchOutcome("q2", ("D2",), (), False),
        )
    )

    assert next_assignment_action(state, SubresearcherLimits()) == "return"


def test_third_search_is_allowed_after_grounded_progress() -> None:
    state = _state(
        outcomes=(
            SearchOutcome("q1", ("D1",), ("F1",), False),
            SearchOutcome("q2", ("D2",), (), False),
        )
    )

    assert next_assignment_action(state, SubresearcherLimits()) == "search"


@pytest.mark.parametrize(
    "semantic_signal",
    (
        {"contradiction_found": True},
        {"new_strategy_proposed": True},
    ),
)
def test_third_search_is_allowed_after_semantic_progress(
    semantic_signal: dict[str, bool],
) -> None:
    state = _state(
        outcomes=(
            SearchOutcome("q1", ("D1",), (), False),
            SearchOutcome(
                "q2",
                ("D2",),
                (),
                False,
                **semantic_signal,
            ),
        )
    )

    assert next_assignment_action(state, SubresearcherLimits()) == "search"


def test_candidate_restatement_does_not_unlock_third_search() -> None:
    state = _state(
        outcomes=(
            SearchOutcome("q1", ("D1",), (), False),
            SearchOutcome(
                "q2", ("D2",), (), False, candidate_changed=True
            ),
        )
    )

    assert next_assignment_action(state, SubresearcherLimits()) == "return"


def test_two_consecutive_zero_yield_workers_stop_question() -> None:
    zero_yield = validate_evidence_packet(
        _packet_payload(
            status="missing",
            accepted_fact_ids=[],
            candidate_updates=[],
            remaining_gap="No relevant evidence was found.",
            documents=[
                {
                    "document_id": "D1",
                    "source_locator": "https://example.test/d1",
                    "relevant": False,
                    "reason": "Contains no evidence for the assigned need.",
                }
            ],
        ),
        allowed_fact_ids=set(),
        limits=SubresearcherLimits(),
    )
    useful = validate_evidence_packet(
        _packet_payload(),
        allowed_fact_ids={"F1"},
        limits=SubresearcherLimits(),
    )

    assert not reached_zero_yield_stop(
        (zero_yield,), limits=GlobalResearchLimits()
    )
    assert reached_zero_yield_stop(
        (zero_yield, zero_yield), limits=GlobalResearchLimits()
    )
    assert not reached_zero_yield_stop(
        (zero_yield, zero_yield, useful), limits=GlobalResearchLimits()
    )


def test_resolved_assignment_returns_immediately() -> None:
    state = _state(
        outcomes=(SearchOutcome("q1", ("D1",), ("F1",), True),)
    )

    assert next_assignment_action(state, SubresearcherLimits()) == "return"


def test_assignment_rejects_search_after_resolution() -> None:
    state = _state(
        outcomes=(
            SearchOutcome("q1", ("D1",), ("F1",), True),
            SearchOutcome("q2", ("D2",), (), False),
        )
    )

    with pytest.raises(ValueError, match="after resolution"):
        next_assignment_action(state, SubresearcherLimits())


def test_assignment_rejects_repeated_documents_across_searches() -> None:
    state = _state(
        outcomes=(
            SearchOutcome("q1", ("D1",), (), False),
            SearchOutcome("q2", ("D1",), (), False),
        )
    )

    with pytest.raises(ValueError, match="document IDs"):
        next_assignment_action(state, SubresearcherLimits())


def test_requirement_ledger_keeps_prior_support_after_missing_packet() -> None:
    prior = RequirementEvidence(
        requirement_id="R1",
        need="Find the funding award.",
        status="partial",
        support_fact_ids=("F0",),
        candidate_dispositions=(
            CandidateDisposition("candidate-a", "support", ("F0",), ()),
        ),
    )
    packet = validate_evidence_packet(
        _packet_payload(
            status="missing",
            accepted_fact_ids=[],
            candidate_updates=[],
            remaining_gap="The exact award is still missing.",
        ),
        allowed_fact_ids=set(),
        limits=SubresearcherLimits(),
    )

    updated = merge_requirement_evidence(
        prior,
        assignment_id="A1",
        packet=packet,
        canonical_facts=_canonical_facts("F0"),
    )

    assert updated.status == "partial"
    assert updated.support_fact_ids == ("F0",)
    assert updated.assignment_ids == ("A1",)


def test_supported_packet_resolves_a_prior_contradiction() -> None:
    prior = RequirementEvidence(
        requirement_id="R1",
        need="Find the funding award.",
        status="contradicted",
        contradictions=("Earlier sources disagreed.",),
    )
    packet = validate_evidence_packet(
        _packet_payload(
            candidate_updates=[],
            contradictions=[],
        ),
        allowed_fact_ids={"F1"},
        limits=SubresearcherLimits(),
    )

    updated = merge_requirement_evidence(
        prior,
        assignment_id="A1",
        packet=packet,
        canonical_facts=_canonical_facts("F1"),
    )

    assert updated.status == "partial"
    assert updated.support_fact_ids == ("F1",)
    assert updated.contradictions == ("Earlier sources disagreed.",)


@pytest.mark.parametrize("status", ("missing", "contradicted"))
def test_non_support_packet_facts_do_not_become_requirement_support(
    status: str,
) -> None:
    packet = validate_evidence_packet(
        _packet_payload(
            status=status,
            accepted_fact_ids=["F1"],
            candidate_updates=[],
            contradictions=(
                ["The fact contradicts the candidate."]
                if status == "contradicted"
                else []
            ),
            remaining_gap="Direct support remains missing.",
        ),
        allowed_fact_ids={"F1"},
        limits=SubresearcherLimits(),
    )

    updated = merge_requirement_evidence(
        RequirementEvidence("R1", "Find the award."),
        assignment_id="A1",
        packet=packet,
        canonical_facts=_canonical_facts("F1"),
    )

    assert updated.support_fact_ids == ()
    assert updated.status == status


def test_requirement_ledger_derives_question_evidence_status() -> None:
    supported = RequirementEvidence(
        "R1", "Find the entity.", "supported", ("F1",)
    )
    partial = RequirementEvidence(
        "R2", "Find the award.", "partial", ("F2",)
    )
    missing = RequirementEvidence("R3", "Find the year.", "missing")

    assert classify_requirement_evidence((supported,)) == "supported"
    assert classify_requirement_evidence((supported, partial)) == "partial"
    assert (
        classify_requirement_evidence((supported, partial, missing))
        == "partial"
    )
    assert classify_requirement_evidence((missing,)) == "best_effort"


def test_evidence_packet_preserves_queries_and_document_audit() -> None:
    packet = validate_evidence_packet(
        _packet_payload(),
        allowed_fact_ids={"F1"},
        limits=SubresearcherLimits(),
    )

    assert isinstance(packet, EvidencePacket)
    assert packet.attempted_queries[0].query == "candidate exact target"
    assert packet.documents[0].document_id == "D1"
    assert packet.documents[0].relevant is True
    assert packet.usage.searches == 1


def test_evidence_packet_rejects_unknown_fact_id() -> None:
    with pytest.raises(ValueError, match="unknown fact"):
        validate_evidence_packet(
            _packet_payload(),
            allowed_fact_ids={"F2"},
            limits=SubresearcherLimits(),
        )


def test_evidence_packet_rejects_usage_that_disagrees_with_audit_log() -> None:
    payload = _packet_payload()
    payload["usage"] = {
        "searches": 2,
        "documents": 1,
        "provider_calls": 3,
        "cache_hits": 0,
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "latency_ms": 1,
        "cost_usd": 0.0,
    }

    with pytest.raises(ValueError, match="search usage"):
        validate_evidence_packet(
            payload,
            allowed_fact_ids={"F1"},
            limits=SubresearcherLimits(),
        )


def test_supported_answer_requires_known_citation() -> None:
    with pytest.raises(ValueError, match="citation"):
        validate_research_answer(
            {
                "answer": "Candidate",
                "evidence_status": "supported",
                "cited_fact_ids": [],
                "unresolved": [],
            },
            allowed_fact_ids={"F1"},
        )


def test_partial_answer_requires_known_citation() -> None:
    with pytest.raises(ValueError, match="unknown fact"):
        validate_research_answer(
            {
                "answer": "Candidate",
                "evidence_status": "partial",
                "cited_fact_ids": ["F2"],
                "unresolved": ["A linkage clue remains unresolved."],
            },
            allowed_fact_ids={"F1"},
        )


def test_best_effort_answer_may_have_no_citation() -> None:
    result = validate_research_answer(
        {
            "answer": "Insufficient evidence.",
            "answer_kind": "insufficient_evidence",
            "evidence_status": "best_effort",
            "cited_fact_ids": [],
            "unresolved": ["No grounded answer evidence was recovered."],
        },
        allowed_fact_ids=set(),
    )

    assert result.answer == "Insufficient evidence."
    assert result.usage == ResearchUsage()


def test_answer_is_always_required() -> None:
    with pytest.raises(ValueError, match="answer"):
        validate_research_answer(
            {
                "answer": "",
                "evidence_status": "best_effort",
                "cited_fact_ids": [],
                "unresolved": ["Nothing found."],
            },
            allowed_fact_ids=set(),
        )


def test_best_effort_without_citation_must_explain_gap() -> None:
    with pytest.raises(ValueError, match="unresolved"):
        validate_research_answer(
            {
                "answer": "Candidate",
                "answer_kind": "insufficient_evidence",
                "evidence_status": "best_effort",
                "cited_fact_ids": [],
                "unresolved": [],
            },
            allowed_fact_ids=set(),
        )
