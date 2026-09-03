from __future__ import annotations

import pytest

from mast_retrieval.subresearch import (
    AssignmentState,
    EvidencePacket,
    GlobalResearchLimits,
    ResearchUsage,
    SearchOutcome,
    SubresearcherLimits,
    can_unlock_second_wave,
    next_assignment_action,
    validate_evidence_packet,
    validate_research_answer,
)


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
        max_workers_per_wave=2,
        max_waves=2,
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


def test_third_search_requires_prior_assignment_support() -> None:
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


def test_second_wave_requires_new_grounded_support() -> None:
    packet = validate_evidence_packet(
        _packet_payload(
            status="missing",
            accepted_fact_ids=[],
            candidate_updates=[],
            remaining_gap="Direct answer evidence remains missing.",
        ),
        allowed_fact_ids=set(),
        limits=SubresearcherLimits(),
    )

    assert not can_unlock_second_wave(
        (packet,), completed_waves=1, limits=GlobalResearchLimits()
    )


def test_second_wave_unlocks_after_grounded_support() -> None:
    packet = validate_evidence_packet(
        _packet_payload(),
        allowed_fact_ids={"F1"},
        limits=SubresearcherLimits(),
    )

    assert can_unlock_second_wave(
        (packet,), completed_waves=1, limits=GlobalResearchLimits()
    )


def test_third_wave_is_never_unlocked() -> None:
    packet = validate_evidence_packet(
        _packet_payload(),
        allowed_fact_ids={"F1"},
        limits=SubresearcherLimits(),
    )

    assert not can_unlock_second_wave(
        (packet,), completed_waves=2, limits=GlobalResearchLimits()
    )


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
    with pytest.raises(ValueError, match="supported answer"):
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
            "answer": "Candidate",
            "evidence_status": "best_effort",
            "cited_fact_ids": [],
            "unresolved": ["No grounded answer evidence was recovered."],
        },
        allowed_fact_ids=set(),
    )

    assert result.answer == "Candidate"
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
                "evidence_status": "best_effort",
                "cited_fact_ids": [],
                "unresolved": [],
            },
            allowed_fact_ids=set(),
        )
