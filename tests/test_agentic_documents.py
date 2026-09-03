from __future__ import annotations

import hashlib

import pytest

from mast_retrieval.agentic_documents import (
    AgenticLimits,
    QueryResearchState,
    RankedPassageRef,
    advance_after_reflection,
    is_document_absence_claim,
    next_search_text,
    select_unseen_documents,
    validate_answer,
    validate_extraction,
    validate_reflection,
)


def _state(**changes: object) -> QueryResearchState:
    values: dict[str, object] = {
        "qid": "en-1",
        "question": "Which award funded the identified paper?",
        "question_sha256": hashlib.sha256(
            b"Which award funded the identified paper?"
        ).hexdigest(),
    }
    values.update(changes)
    return QueryResearchState(**values)  # type: ignore[arg-type]


def test_limits_reject_document_budget_above_search_capacity() -> None:
    with pytest.raises(ValueError, match="document budget exceeds"):
        AgenticLimits(max_searches=2, documents_per_search=3, max_documents=7)


def test_first_search_uses_untouched_original_question() -> None:
    state = _state()

    assert next_search_text(state, AgenticLimits()) == state.question


def test_later_search_requires_controller_focused_query() -> None:
    state = _state(search_count=1, focused_query=None)

    with pytest.raises(ValueError, match="focused query"):
        next_search_text(state, AgenticLimits())


def test_selects_five_distinct_unseen_documents_by_best_passage_rank() -> None:
    ranked = tuple(
        RankedPassageRef(f"P{rank}", docid, rank)
        for rank, docid in enumerate(
            ("seen", "A", "A", "B", "C", "D", "E", "F"), start=1
        )
    )

    selected = select_unseen_documents(ranked, seen_docids={"seen"}, limit=5)

    assert [(row.docid, row.best_passage_rank) for row in selected] == [
        ("A", 2),
        ("B", 4),
        ("C", 5),
        ("D", 6),
        ("E", 7),
    ]


def test_extraction_drops_fact_without_exact_quote_in_selected_passage() -> None:
    payload = {
        "facts": [
            {
                "fact_id": "F1",
                "claim": "The award was K12.",
                "exact_quote": "award was K12",
                "passage_handle": "P001",
                "requirement_ids": ["R1"],
            },
            {
                "fact_id": "F2",
                "claim": "The award was R01.",
                "exact_quote": "award was R01",
                "passage_handle": "P001",
                "requirement_ids": ["R1"],
            },
        ],
        "requirement_updates": [],
    }

    validated = validate_extraction(
        payload,
        requirement_ids={"R1"},
        passages={"P001": "The funding award was K12."},
    )

    assert [row["fact_id"] for row in validated["facts"]] == ["F1"]
    assert validated["rejected_fact_count"] == 1


def test_document_absence_is_not_treated_as_a_fact() -> None:
    payload = {
        "facts": [
            {
                "fact_id": "F1",
                "claim": "The document does not state the requested award name.",
                "exact_quote": "The study was supported by the university.",
                "passage_handle": "P001",
                "requirement_ids": ["R1"],
            }
        ],
        "requirement_updates": [],
    }

    validated = validate_extraction(
        payload,
        requirement_ids={"R1"},
        passages={"P001": "The study was supported by the university."},
    )

    assert is_document_absence_claim(payload["facts"][0]["claim"])
    assert validated["facts"] == []
    assert validated["rejected_fact_count"] == 1


def test_real_negative_fact_is_not_document_absence() -> None:
    assert not is_document_absence_claim("The candidate did not win the 2019 election.")


def test_answer_ready_allows_ancillary_partial_with_strong_identity_link() -> None:
    payload = {
        "requirements": [
            {
                "id": "R1",
                "need": "Identify the actor.",
                "status": "supported",
                "support_fact_ids": ["D1F1"],
            },
            {
                "id": "R2",
                "need": "Verify a marriage clue.",
                "status": "partial",
                "support_fact_ids": ["D2F1"],
            },
            {
                "id": "R3",
                "need": "Find the last movie.",
                "status": "supported",
                "support_fact_ids": ["D1F2"],
            },
        ],
        "answer_target_requirement_id": "R3",
        "identity_link_status": "strong",
        "identity_link_fact_ids": ["D1F1", "D1F2"],
        "decision": "answer_ready",
        "missing_need": None,
        "focused_query": None,
    }

    validated = validate_reflection(
        payload,
        allowed_fact_ids={"D1F1", "D1F2", "D2F1"},
        original_question="What was the actor's last movie?",
    )

    assert validated["decision"] == "answer_ready"


def test_answer_ready_allows_partially_bundled_answer_target() -> None:
    payload = {
        "requirements": [
            {
                "id": "R1",
                "need": (
                    "Identify the reviewer and verify an ancillary affiliation clue."
                ),
                "status": "partial",
                "support_fact_ids": ["D1F1", "D1F2"],
            }
        ],
        "answer_target_requirement_id": "R1",
        "identity_link_status": "strong",
        "identity_link_fact_ids": ["D1F1", "D1F2"],
        "decision": "answer_ready",
        "missing_need": None,
        "focused_query": None,
    }

    validated = validate_reflection(
        payload,
        allowed_fact_ids={"D1F1", "D1F2"},
        original_question="Who reviewed the identified book?",
    )

    assert validated["decision"] == "answer_ready"


def test_answer_ready_normalizes_missing_ancillary_commentary() -> None:
    payload = {
        "requirements": [
            {
                "id": "R1",
                "need": "Verify a nonessential spouse clue.",
                "status": "missing",
                "support_fact_ids": [],
            },
            {
                "id": "R2",
                "need": "Find the car named in the identified interview.",
                "status": "supported",
                "support_fact_ids": ["D2F6"],
            },
        ],
        "answer_target_requirement_id": "R2",
        "identity_link_status": "strong",
        "identity_link_fact_ids": ["D2F1", "D2F6"],
        "decision": "answer_ready",
        "missing_need": "The ancillary spouse clue is unverified.",
        "focused_query": None,
    }

    validated = validate_reflection(
        payload,
        allowed_fact_ids={"D2F1", "D2F6"},
        original_question="Which car was named?",
    )

    assert validated["decision"] == "answer_ready"
    assert validated["missing_need"] is None


def test_answer_ready_rejects_uncertain_identity_link() -> None:
    payload = {
        "requirements": [
            {
                "id": "R1",
                "need": "Find the award.",
                "status": "supported",
                "support_fact_ids": ["D1F1"],
            }
        ],
        "answer_target_requirement_id": "R1",
        "identity_link_status": "uncertain",
        "identity_link_fact_ids": ["D1F1"],
        "decision": "answer_ready",
        "missing_need": None,
        "focused_query": None,
    }

    with pytest.raises(ValueError, match="answer-ready"):
        validate_reflection(
            payload,
            allowed_fact_ids={"D1F1"},
            original_question="Which award?",
        )


def test_reflection_normalizes_status_from_fact_citation_presence() -> None:
    payload = {
        "requirements": [
            {
                "id": "R1",
                "need": "Identify the book.",
                "status": "missing",
                "support_fact_ids": ["D1F1"],
            },
            {
                "id": "R2",
                "need": "Identify the reviewer.",
                "status": "partial",
                "support_fact_ids": [],
            },
        ],
        "answer_target_requirement_id": "R2",
        "identity_link_status": "missing",
        "identity_link_fact_ids": [],
        "decision": "follow_up",
        "missing_need": "The reviewer is missing.",
        "focused_query": "identified book review author",
    }

    validated = validate_reflection(
        payload,
        allowed_fact_ids={"D1F1"},
        original_question="Who reviewed the identified book?",
    )

    assert [row["status"] for row in validated["requirements"]] == [
        "partial",
        "missing",
    ]


def test_advance_marks_budget_exhausted_after_eighth_search() -> None:
    state = _state(search_count=7, read_docids=tuple(f"D{i}" for i in range(35)))
    reflection = {
        "requirements": [
            {
                "id": "R1",
                "need": "Find the award.",
                "status": "missing",
                "support_fact_ids": [],
            }
        ],
        "answer_target_requirement_id": "R1",
        "identity_link_status": "strong",
        "identity_link_fact_ids": ["D1F1"],
        "decision": "follow_up",
        "missing_need": "The award name is missing.",
        "focused_query": "identified paper funding award",
    }

    advanced = advance_after_reflection(
        state,
        reflection=reflection,
        new_docids=("D35", "D36", "D37", "D38", "D39"),
        new_fact_ids=("D1F1",),
        limits=AgenticLimits(),
    )

    assert advanced.search_count == 8
    assert advanced.decision == "budget_exhausted"
    assert advanced.focused_query is None


def test_final_answer_rejects_unknown_fact_citation() -> None:
    payload = {
        "exact_answer": "The K12 award.",
        "explanation": "The acknowledgment names it.",
        "cited_fact_ids": ["D9F9"],
    }

    with pytest.raises(ValueError, match="unknown fact"):
        validate_answer(payload, allowed_fact_ids={"D1F1"})
