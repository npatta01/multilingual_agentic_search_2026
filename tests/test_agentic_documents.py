from __future__ import annotations

import hashlib
import json

import pytest

from mast_retrieval.agentic_documents import (
    GENERIC_ANSWER_SYSTEM_PROMPT,
    GENERIC_EXTRACTION_SYSTEM_PROMPT,
    GENERIC_PLANNING_SYSTEM_PROMPT,
    GENERIC_REFLECTION_SYSTEM_PROMPT,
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


def _obligation(
    oid: str,
    *,
    status: str = "unresolved",
    evidence_ids: tuple[str, ...] = (),
    critical: bool = True,
    need: str = "Find the requested value.",
    acceptance: str = "One explicit source quote states the value.",
    supersedes: str | None = None,
    revision_reason: str | None = None,
) -> dict[str, object]:
    return {
        "id": oid,
        "need": need,
        "acceptance_condition": acceptance,
        "critical": critical,
        "status": status,
        "evidence_ids": list(evidence_ids),
        "supersedes": supersedes,
        "revision_reason": revision_reason,
    }


def _state(**changes: object) -> QueryResearchState:
    question = "Which synthetic battery lasts longer?"
    values: dict[str, object] = {
        "qid": "en-synthetic",
        "question": question,
        "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
        "obligations": (_obligation("O1"),),
    }
    values.update(changes)
    return QueryResearchState(**values)  # type: ignore[arg-type]


def _links(
    *rows: tuple[str, str, str] | tuple[str, str, str, str],
) -> tuple[dict[str, object], ...]:
    result: list[dict[str, object]] = []
    for row in rows:
        evidence_id, obligation_id, relation = row[:3]
        source_docid = row[3] if len(row) == 4 else "D1"
        result.append(
            {
                "evidence_id": evidence_id,
                "obligation_ids": [obligation_id],
                "relation": relation,
                "source_docid": source_docid,
                "passage_handle": f"{source_docid}:P1",
                "quote_sha256": hashlib.sha256(
                    f"synthetic quote {evidence_id}".encode()
                ).hexdigest(),
            }
        )
    return tuple(result)


def _fact(
    evidence_id: str,
    obligation_id: str,
    relation: str = "support",
    source_docid: str = "D1",
) -> dict[str, object]:
    return {
        "fact_id": evidence_id,
        "obligation_ids": [obligation_id],
        "relation": relation,
        "source_docid": source_docid,
        "passage_handle": f"{source_docid}:P1",
        "exact_quote": f"synthetic quote {evidence_id}",
    }


def _final_reflection(
    *,
    obligations: list[dict[str, object]],
    evidence_status: str = "supported",
    derived_conclusions: list[dict[str, object]] | None = None,
    gap_diagnosis: str | None = None,
) -> dict[str, object]:
    return {
        "obligations": obligations,
        "derived_conclusions": derived_conclusions or [],
        "decision": "finalize",
        "evidence_status": evidence_status,
        "selected_obligation_id": None,
        "strategy": None,
        "strategy_family": None,
        "gap_diagnosis": gap_diagnosis,
        "focused_query": None,
    }


def test_limits_freeze_one_global_eight_by_five_budget() -> None:
    assert AgenticLimits() == AgenticLimits(
        max_searches=8,
        documents_per_search=5,
        max_documents=40,
    )
    with pytest.raises(ValueError, match="document budget exceeds"):
        AgenticLimits(max_searches=2, documents_per_search=3, max_documents=7)
    with pytest.raises(ValueError, match="hard safety ceiling"):
        AgenticLimits(max_searches=9, documents_per_search=5, max_documents=40)
    with pytest.raises(ValueError, match="hard safety ceiling"):
        AgenticLimits(max_searches=8, documents_per_search=6, max_documents=40)
    with pytest.raises(ValueError, match="hard safety ceiling"):
        AgenticLimits(max_searches=8, documents_per_search=5, max_documents=41)


def test_generic_prompts_preserve_intent_and_do_not_require_identity_state() -> None:
    combined = "\n".join(
        (
            GENERIC_PLANNING_SYSTEM_PROMPT,
            GENERIC_EXTRACTION_SYSTEM_PROMPT,
            GENERIC_REFLECTION_SYSTEM_PROMPT,
            GENERIC_ANSWER_SYSTEM_PROMPT,
        )
    )

    assert "Preserve the original question and intent exactly" in combined
    assert "support, contradict, or qualify" in combined
    assert "supported, partial, or best_effort" in combined
    assert "candidate_updates" not in combined
    assert "identity_link" not in combined


def test_first_search_uses_untouched_original_question() -> None:
    state = _state()

    assert next_search_text(state, AgenticLimits()) == state.question


def test_follow_up_state_requires_controller_focused_query() -> None:
    with pytest.raises(ValueError, match="follow-up query state"):
        _state(
            search_count=1,
            decision="follow_up",
            focused_query=None,
            selected_obligation_id="O1",
            strategy="focused comparison",
            attempts=(
                {
                    "round": 1,
                    "query": "Which synthetic battery lasts longer?",
                    "strategy": "original dense search",
                    "strategy_family": "original_dense",
                    "assigned_obligation_id": None,
                    "docids": (),
                    "document_decisions": (),
                    "accepted_evidence_ids": (),
                },
            ),
        )


def test_selects_five_distinct_unseen_documents_by_best_passage_rank() -> None:
    ranked = tuple(
        RankedPassageRef(f"P{rank}", docid, rank)
        for rank, docid in enumerate(
            ("seen", "A", "A", "B", "C", "D", "E", "F"), start=1
        )
    )

    selected = select_unseen_documents(
        ranked, seen_docids={"seen"}, limits=AgenticLimits()
    )

    assert [(row.docid, row.best_passage_rank) for row in selected] == [
        ("A", 2),
        ("B", 4),
        ("C", 5),
        ("D", 6),
        ("E", 7),
    ]


def test_extraction_returns_generic_grounded_evidence_relation_and_context() -> None:
    payload = {
        "facts": [
            {
                "fact_id": "E1",
                "claim": "Battery A lasted 18 hours in Test Z.",
                "exact_quote": "In Test Z, battery A operated for 18 hours.",
                "passage_handle": "P1",
                "obligation_ids": ["O1"],
                "relation": "support",
                "context": "scope: Test Z",
                "evidence_kind": "positive",
                "source_scope": None,
            }
        ],
        "obligation_updates": [],
    }

    validated = validate_extraction(
        payload,
        obligation_ids={"O1"},
        passages={"P1": "In Test Z, battery A operated for 18 hours."},
        passage_docids={"P1": "D1"},
    )

    assert validated["facts"] == [{**payload["facts"][0], "source_docid": "D1"}]
    assert validated["rejected_fact_count"] == 0


def test_extraction_keeps_legacy_requirement_ids_compatible() -> None:
    payload = {
        "facts": [
            {
                "fact_id": "F1",
                "claim": "The award was K12.",
                "exact_quote": "The funding award was K12.",
                "passage_handle": "P1",
                "requirement_ids": ["R1"],
            }
        ],
        "requirement_updates": [],
    }

    validated = validate_extraction(
        payload,
        requirement_ids={"R1"},
        passages={"P1": "The funding award was K12."},
    )

    assert validated["facts"][0]["requirement_ids"] == ["R1"]
    assert "relation" not in validated["facts"][0]


def test_document_nonmention_is_rejected_but_scoped_negative_evidence_is_not() -> None:
    assert is_document_absence_claim(
        "The document does not state the requested award name."
    )
    assert not is_document_absence_claim(
        "The complete event log for 1–7 June contains no occurrence."
    )
    assert is_document_absence_claim(
        "This article never mentions the requested award name."
    )


def test_generic_extraction_cannot_enter_legacy_or_unscoped_negative_mode() -> None:
    base = {
        "facts": [
            {
                "fact_id": "E1",
                "claim": "No battery failure occurred during Test Z.",
                "exact_quote": "No battery failure occurred during Test Z.",
                "passage_handle": "P1",
                "obligation_ids": ["O1"],
                "relation": "support",
                "evidence_kind": "explicit_negative",
                "source_scope": "the complete Test Z event log",
            }
        ],
        "obligation_updates": [],
    }
    passages = {"P1": "No battery failure occurred during Test Z."}

    validated = validate_extraction(
        base,
        obligation_ids={"O1"},
        passages=passages,
        passage_docids={"P1": "D1"},
    )
    assert validated["facts"][0]["source_scope"] == "the complete Test Z event log"

    base["facts"][0].pop("source_scope")
    with pytest.raises(ValueError, match="bounded source scope"):
        validate_extraction(
            base,
            obligation_ids={"O1"},
            passages=passages,
            passage_docids={"P1": "D1"},
        )

    base["facts"][0].pop("obligation_ids")
    base["facts"][0]["requirement_ids"] = []
    with pytest.raises(ValueError, match="wrong contract link field"):
        validate_extraction(
            base,
            obligation_ids={"O1"},
            passages=passages,
            passage_docids={"P1": "D1"},
        )


def test_non_entity_question_can_finalize_without_identity_fields() -> None:
    payload = _final_reflection(
        obligations=[_obligation("O1", status="supported", evidence_ids=("E1",))]
    )

    validated = validate_reflection(
        payload,
        evidence_links=_links(("E1", "O1", "support", "R1D0")),
        original_question="What material is named?",
    )

    assert validated["decision"] == "finalize"
    assert validated["evidence_status"] == "supported"
    assert "identity_link_status" not in validated
    assert "candidate_updates" not in validated


def test_supported_finalization_requires_every_current_critical_obligation() -> None:
    payload = _final_reflection(
        obligations=[
            _obligation("O1", status="supported", evidence_ids=("E1",)),
            _obligation("O2"),
        ]
    )

    with pytest.raises(ValueError, match="does not match obligation coverage"):
        validate_reflection(
            payload,
            evidence_links=_links(("E1", "O1", "support")),
            original_question="Compare the two values.",
        )


def test_follow_up_selects_one_unresolved_obligation_and_free_text_strategy() -> None:
    payload = {
        "obligations": [_obligation("O1")],
        "derived_conclusions": [],
        "decision": "follow_up",
        "evidence_status": None,
        "selected_obligation_id": "O1",
        "strategy": "version-specific comparison",
        "strategy_family": "version_comparison",
        "gap_diagnosis": "The newer value is missing.",
        "focused_query": "synthetic policy 2024 2025 eligibility thresholds",
    }

    validated = validate_reflection(
        payload,
        evidence_links=(),
        original_question="What changed in the synthetic policy?",
    )

    assert validated["selected_obligation_id"] == "O1"
    assert validated["strategy"] == "version-specific comparison"


def test_two_zero_yield_batches_require_a_different_strategy_or_obligation() -> None:
    attempts = (
        {
            "round": 1,
            "assigned_obligation_id": "O1",
            "strategy": "focused dense retrieval",
            "strategy_family": "focused_dense",
            "accepted_evidence_ids": [],
        },
        {
            "round": 2,
            "assigned_obligation_id": "O1",
            "strategy": "focused dense retrieval",
            "strategy_family": "focused_dense",
            "accepted_evidence_ids": [],
        },
    )
    payload = {
        "obligations": [_obligation("O1")],
        "derived_conclusions": [],
        "decision": "follow_up",
        "evidence_status": None,
        "selected_obligation_id": "O1",
        "strategy": "focused dense retrieval",
        "strategy_family": "focused_dense",
        "gap_diagnosis": "No relevant evidence was found.",
        "focused_query": "another synthetic focused dense retrieval",
    }

    with pytest.raises(ValueError, match="zero-evidence batches"):
        validate_reflection(
            payload,
            evidence_links=(),
            original_question="What changed?",
            attempts=attempts,
        )

    payload["strategy"] = "focused dense retrieval."
    with pytest.raises(ValueError, match="zero-evidence batches"):
        validate_reflection(
            payload,
            evidence_links=(),
            original_question="What changed?",
            attempts=attempts,
        )

    payload["strategy"] = "direct source title search"
    payload["strategy_family"] = "direct_source"
    validated = validate_reflection(
        payload,
        evidence_links=(),
        original_question="What changed?",
        attempts=attempts,
    )
    assert validated["strategy"] == "direct source title search"


def test_obligation_revision_preserves_superseded_need_and_reason() -> None:
    prior = (_obligation("O1"),)
    revised = [
        _obligation("O1", status="superseded"),
        _obligation(
            "O1v2",
            need="Compare the 2024 and 2025 thresholds.",
            acceptance="Cited sources state both year-specific thresholds.",
            supersedes="O1",
            revision_reason="The first batch established the relevant versions.",
        ),
    ]
    payload = {
        "obligations": revised,
        "derived_conclusions": [],
        "decision": "follow_up",
        "evidence_status": None,
        "selected_obligation_id": "O1v2",
        "strategy": "version-specific comparison",
        "strategy_family": "version_comparison",
        "gap_diagnosis": "The year-specific values are missing.",
        "focused_query": "synthetic policy 2024 2025 thresholds",
    }

    validated = validate_reflection(
        payload,
        evidence_links=(),
        original_question="What changed in the synthetic policy?",
        prior_obligations=prior,
    )

    assert validated["obligations"][0]["status"] == "superseded"
    assert validated["obligations"][1]["supersedes"] == "O1"

    payload["obligations"] = [revised[1]]
    with pytest.raises(ValueError, match="must be preserved"):
        validate_reflection(
            payload,
            evidence_links=(),
            original_question="What changed in the synthetic policy?",
            prior_obligations=prior,
        )


def test_obligation_revision_rejects_downgrade_branch_cycle() -> None:
    prior = (_obligation("O1"),)
    downgraded = [
        _obligation("O1", status="superseded"),
        _obligation(
            "O1v2",
            critical=False,
            supersedes="O1",
            revision_reason="Attempted downgrade.",
        ),
    ]
    payload = {
        "obligations": downgraded,
        "derived_conclusions": [],
        "decision": "finalize",
        "evidence_status": "supported",
        "selected_obligation_id": None,
        "strategy": None,
        "strategy_family": None,
        "gap_diagnosis": None,
        "focused_query": None,
    }
    with pytest.raises(ValueError, match="preserve criticality"):
        validate_reflection(
            payload,
            evidence_links=(),
            original_question="What changed?",
            prior_obligations=prior,
        )

    payload["obligations"] = [
        _obligation(
            "A",
            status="superseded",
            supersedes="B",
            revision_reason="cycle A",
        ),
        _obligation(
            "B",
            status="superseded",
            supersedes="A",
            revision_reason="cycle B",
        ),
    ]
    with pytest.raises(ValueError, match="cycle"):
        validate_reflection(
            payload,
            evidence_links=(),
            original_question="What changed?",
        )

    payload["obligations"] = [
        _obligation("O1", status="superseded"),
        _obligation(
            "O1v2",
            supersedes="O1",
            revision_reason="first branch",
        ),
        _obligation(
            "O1v3",
            supersedes="O1",
            revision_reason="second branch",
        ),
    ]
    with pytest.raises(ValueError, match="exactly one replacement"):
        validate_reflection(
            payload,
            evidence_links=(),
            original_question="What changed?",
        )


def test_derived_conclusion_must_cite_known_evidence_inputs() -> None:
    payload = _final_reflection(
        obligations=[_obligation("O1", status="supported", evidence_ids=("E1",))],
        derived_conclusions=[
            {
                "id": "C1",
                "conclusion": "Battery B lasted five hours longer.",
                "input_evidence_ids": ["E1", "E2"],
                "operation": "23 - 18 = 5 hours",
            }
        ],
    )

    with pytest.raises(ValueError, match="derivation evidence"):
        validate_reflection(
            payload,
            evidence_links=_links(("E1", "O1", "support")),
            original_question="Which battery lasts longer?",
        )

    payload["obligations"] = [
        _obligation("O1", status="supported", evidence_ids=("E1", "E2"))
    ]
    validated = validate_reflection(
        payload,
        evidence_links=_links(
            ("E1", "O1", "support"),
            ("E2", "O1", "qualify"),
        ),
        original_question="Which battery lasts longer?",
    )
    assert validated["derived_conclusions"][0]["id"] == "C1"


def test_advance_records_complete_attempt_and_next_strategy() -> None:
    state = _state()
    reflection = {
        "obligations": [_obligation("O1", evidence_ids=("E1",))],
        "derived_conclusions": [],
        "decision": "follow_up",
        "evidence_status": None,
        "selected_obligation_id": "O1",
        "strategy": "focused comparison",
        "strategy_family": "focused_comparison",
        "gap_diagnosis": "The second value is missing.",
        "focused_query": "synthetic battery B duration Test Z",
    }

    advanced = advance_after_reflection(
        state,
        reflection=reflection,
        new_docids=("D1", "D2", "D3", "D4", "D5"),
        new_evidence=(_fact("E1", "O1"),),
        document_decisions=(
            "D1 relevant",
            "D2 irrelevant",
            "D3 irrelevant",
            "D4 irrelevant",
            "D5 irrelevant",
        ),
        limits=AgenticLimits(),
    )

    assert advanced.search_count == 1
    assert advanced.evidence_ids == ("E1",)
    assert advanced.attempts[0]["query"] == state.question
    assert advanced.attempts[0]["strategy"] == "original dense search"
    assert advanced.attempts[0]["strategy_family"] == "original_dense"
    assert advanced.focused_query == "synthetic battery B duration Test Z"
    assert advanced.strategy == "focused comparison"
    assert advanced.strategy_family == "focused_comparison"


def test_eighth_follow_up_becomes_best_available_terminal_answer() -> None:
    attempts = tuple(
        {
            "round": index,
            "query": (
                "Which synthetic battery lasts longer?"
                if index == 1
                else f"focused query {index}"
            ),
            "strategy": "original dense search" if index == 1 else f"strategy {index}",
            "strategy_family": "original_dense" if index == 1 else f"strategy_{index}",
            "assigned_obligation_id": None if index == 1 else "O1",
            "docids": tuple(f"R{index}D{item}" for item in range(5)),
            "document_decisions": tuple("irrelevant" for _ in range(5)),
            "accepted_evidence_ids": ("E1",) if index == 1 else (),
        }
        for index in range(1, 8)
    )
    state = _state(
        search_count=7,
        read_docids=tuple(
            f"R{index}D{item}" for index in range(1, 8) for item in range(5)
        ),
        evidence_ids=("E1",),
        evidence_links=_links(("E1", "O1", "support", "R1D0")),
        obligations=(
            _obligation("O1", status="supported", evidence_ids=("E1",)),
            _obligation("O2"),
        ),
        attempts=attempts,
        selected_obligation_id="O2",
        strategy="final alternate strategy",
        strategy_family="final_alternate",
        focused_query="final synthetic alternate evidence query",
        decision="follow_up",
    )
    reflection = {
        "obligations": [
            _obligation("O1", status="supported", evidence_ids=("E1",)),
            _obligation("O2"),
        ],
        "derived_conclusions": [],
        "decision": "follow_up",
        "evidence_status": None,
        "selected_obligation_id": "O2",
        "strategy": "another strategy",
        "strategy_family": "another_strategy",
        "gap_diagnosis": "The decisive value remains missing.",
        "focused_query": "another impossible follow up query",
    }

    advanced = advance_after_reflection(
        state,
        reflection=reflection,
        new_docids=("R8D0", "R8D1", "R8D2", "R8D3", "R8D4"),
        new_evidence=(),
        document_decisions=tuple("irrelevant" for _ in range(5)),
        limits=AgenticLimits(),
    )

    assert advanced.search_count == 8
    assert advanced.decision == "finalize"
    assert advanced.evidence_status == "partial"
    assert advanced.stop_reason == "budget_exhausted"
    assert advanced.focused_query is None


def test_budget_exhaustion_forces_best_effort_terminal_state() -> None:
    attempts = tuple(
        {
            "round": index,
            "query": (
                "Which synthetic battery lasts longer?"
                if index == 1
                else f"focused query {index}"
            ),
            "strategy": (
                "original dense search"
                if index == 1
                else "stalled strategy"
                if index >= 6
                else f"strategy {index}"
            ),
            "strategy_family": "stalled"
            if index >= 6
            else ("original_dense" if index == 1 else f"strategy_{index}"),
            "assigned_obligation_id": None if index == 1 else "O1",
            "docids": tuple(f"R{index}D{item}" for item in range(5)),
            "document_decisions": tuple("irrelevant" for _ in range(5)),
            "accepted_evidence_ids": ("E1",) if index == 1 else (),
        }
        for index in range(1, 8)
    )
    state = _state(
        search_count=7,
        read_docids=tuple(
            f"R{index}D{item}" for index in range(1, 8) for item in range(5)
        ),
        evidence_ids=("E1",),
        evidence_links=_links(("E1", "N1", "support", "R1D0")),
        obligations=(
            _obligation("O1"),
            _obligation("N1", status="supported", evidence_ids=("E1",), critical=False),
        ),
        attempts=attempts,
        selected_obligation_id="O1",
        strategy="last chance strategy",
        strategy_family="last_chance",
        focused_query="final stalled strategy query",
        decision="follow_up",
    )
    reflection = {
        "obligations": [
            _obligation("O1"),
            _obligation("N1", status="supported", evidence_ids=("E1",), critical=False),
        ],
        "derived_conclusions": [],
        "decision": "follow_up",
        "evidence_status": None,
        "selected_obligation_id": "O1",
        "strategy": "another requested search",
        "strategy_family": "another_search",
        "gap_diagnosis": "No evidence was found.",
        "focused_query": "one more stalled strategy query",
    }

    advanced = advance_after_reflection(
        state,
        reflection=reflection,
        new_docids=("R8D0", "R8D1", "R8D2", "R8D3", "R8D4"),
        new_evidence=(),
        document_decisions=tuple("irrelevant" for _ in range(5)),
        limits=AgenticLimits(),
    )

    assert advanced.decision == "finalize"
    assert advanced.evidence_status == "best_effort"
    assert advanced.stop_reason == "budget_exhausted"


def test_final_answer_validates_evidence_derivations_and_unresolved_status() -> None:
    final_state = _state(
        search_count=1,
        read_docids=("D1",),
        evidence_ids=("E1", "E2"),
        evidence_links=_links(
            ("E1", "O1", "support"),
            ("E2", "O1", "support"),
        ),
        obligations=(_obligation("O1", status="supported", evidence_ids=("E1", "E2")),),
        derivations=(
            {
                "id": "C1",
                "conclusion": "Battery B lasted five hours longer.",
                "input_evidence_ids": ["E1", "E2"],
                "operation": "23 - 18 = 5 hours",
            },
        ),
        attempts=(
            {
                "round": 1,
                "query": "Which synthetic battery lasts longer?",
                "strategy": "original dense search",
                "strategy_family": "original_dense",
                "assigned_obligation_id": None,
                "docids": ("D1",),
                "document_decisions": ("relevant",),
                "accepted_evidence_ids": ("E1", "E2"),
            },
        ),
        decision="finalize",
        evidence_status="supported",
        stop_reason="sufficient_evidence",
        strategy=None,
        strategy_family=None,
    )
    payload = {
        "answer": "Battery B lasts five hours longer.",
        "explanation": "The cited Test Z durations differ by five hours.",
        "evidence_status": "supported",
        "cited_evidence_ids": ["E1", "E2"],
        "cited_derivation_ids": ["C1"],
        "unresolved_obligation_ids": [],
    }

    validated = validate_answer(payload, state=final_state)

    assert validated["evidence_status"] == "supported"
    assert validated["cited_derivation_ids"] == ["C1"]

    payload["cited_derivation_ids"] = ["C9"]
    with pytest.raises(ValueError, match="unknown derivation"):
        validate_answer(payload, state=final_state)


def test_answer_rejects_status_upgrade_and_invented_obligation() -> None:
    state = _state(
        search_count=1,
        read_docids=("D1",),
        attempts=(
            {
                "round": 1,
                "query": "Which synthetic battery lasts longer?",
                "strategy": "original dense search",
                "strategy_family": "original_dense",
                "assigned_obligation_id": None,
                "docids": ("D1",),
                "document_decisions": ("no useful evidence",),
                "accepted_evidence_ids": (),
            },
        ),
        decision="finalize",
        evidence_status="best_effort",
        stop_reason="budget_exhausted",
        strategy=None,
        strategy_family=None,
    )
    payload = {
        "answer": "No supported comparison is available.",
        "explanation": "The decisive duration remains unresolved.",
        "evidence_status": "supported",
        "cited_evidence_ids": [],
        "cited_derivation_ids": [],
        "unresolved_obligation_ids": [],
    }

    with pytest.raises(ValueError, match="does not match terminal state"):
        validate_answer(payload, state=state)

    payload["evidence_status"] = "best_effort"
    payload["unresolved_obligation_ids"] = ["INVENTED"]
    with pytest.raises(ValueError, match="do not match terminal state"):
        validate_answer(payload, state=state)


def test_rehydrated_terminal_state_rejects_false_supported_status() -> None:
    with pytest.raises(ValueError, match="does not match obligation coverage"):
        _state(
            search_count=1,
            attempts=(
                {
                    "round": 1,
                    "query": "Which synthetic battery lasts longer?",
                    "strategy": "original dense search",
                    "strategy_family": "original_dense",
                    "assigned_obligation_id": None,
                    "docids": (),
                    "document_decisions": (),
                    "accepted_evidence_ids": (),
                },
            ),
            decision="finalize",
            evidence_status="supported",
            stop_reason="incorrectly claimed sufficient",
            strategy=None,
            strategy_family=None,
        )

    with pytest.raises(ValueError, match="original-query attempt"):
        _state(
            decision="finalize",
            evidence_status="best_effort",
            stop_reason="incorrectly skipped retrieval",
            strategy=None,
            strategy_family=None,
        )


def test_contradictory_extraction_cannot_settle_obligation_as_supported() -> None:
    extraction = validate_extraction(
        {
            "facts": [
                {
                    "fact_id": "E1",
                    "claim": "Battery A did not last longer in Test Z.",
                    "exact_quote": "Battery A did not last longer in Test Z.",
                    "passage_handle": "P1",
                    "obligation_ids": ["O1"],
                    "relation": "contradict",
                    "evidence_kind": "explicit_negative",
                    "source_scope": "the complete Test Z result",
                }
            ],
            "obligation_updates": [],
        },
        obligation_ids={"O1"},
        passages={"P1": "Battery A did not last longer in Test Z."},
        passage_docids={"P1": "D1"},
    )
    reflection = _final_reflection(
        obligations=[_obligation("O1", status="supported", evidence_ids=("E1",))]
    )

    with pytest.raises(ValueError, match="uncontradicted support"):
        advance_after_reflection(
            _state(),
            reflection=reflection,
            new_docids=("D1",),
            new_evidence=tuple(extraction["facts"]),
            document_decisions=("contradicts the proposed answer",),
            limits=AgenticLimits(),
        )


def test_extracted_evidence_must_belong_to_a_document_read_in_that_batch() -> None:
    extraction = validate_extraction(
        {
            "facts": [
                {
                    "fact_id": "E1",
                    "claim": "Battery A lasted 18 hours.",
                    "exact_quote": "Battery A lasted 18 hours.",
                    "passage_handle": "UNREAD:P1",
                    "obligation_ids": ["O1"],
                    "relation": "support",
                    "evidence_kind": "positive",
                    "source_scope": None,
                }
            ],
            "obligation_updates": [],
        },
        obligation_ids={"O1"},
        passages={"UNREAD:P1": "Battery A lasted 18 hours."},
        passage_docids={"UNREAD:P1": "UNREAD"},
    )
    reflection = _final_reflection(
        obligations=[_obligation("O1", status="supported", evidence_ids=("E1",))]
    )

    with pytest.raises(ValueError, match="selected document"):
        advance_after_reflection(
            _state(),
            reflection=reflection,
            new_docids=("D1",),
            new_evidence=tuple(extraction["facts"]),
            document_decisions=("irrelevant",),
            limits=AgenticLimits(),
        )
    with pytest.raises(ValueError, match="selected document"):
        advance_after_reflection(
            _state(),
            reflection=reflection,
            new_docids=(),
            new_evidence=tuple(extraction["facts"]),
            document_decisions=(),
            limits=AgenticLimits(),
        )


def test_rehydrated_state_validates_ledger_and_deep_freezes_nested_records() -> None:
    attempt = {
        "round": 1,
        "query": "Which synthetic battery lasts longer?",
        "strategy": "original dense search",
        "strategy_family": "original_dense",
        "assigned_obligation_id": None,
        "docids": ["D1"],
        "document_decisions": ["irrelevant"],
        "accepted_evidence_ids": [],
    }
    state = _state(
        search_count=1,
        read_docids=("D1",),
        attempts=(attempt,),
        decision="follow_up",
        selected_obligation_id="O1",
        strategy="focused comparison",
        strategy_family="focused_comparison",
        focused_query="synthetic battery duration comparison",
    )
    attempt["round"] = 99
    assert state.attempts[0]["round"] == 1
    with pytest.raises(TypeError):
        state.attempts[0]["round"] = 2  # type: ignore[index]

    invalid = dict(attempt)
    invalid["round"] = 1
    invalid["query"] = "rewritten first query"
    with pytest.raises(ValueError, match="untouched original question"):
        _state(
            search_count=1,
            read_docids=("D1",),
            attempts=(invalid,),
            decision="follow_up",
            selected_obligation_id="O1",
            strategy="focused comparison",
            strategy_family="focused_comparison",
            focused_query="synthetic battery duration comparison",
        )


def test_state_has_validated_json_round_trip_and_rechecks_focused_query() -> None:
    state = _state(
        search_count=1,
        read_docids=("D1",),
        attempts=(
            {
                "round": 1,
                "query": "Which synthetic battery lasts longer?",
                "strategy": "original dense search",
                "strategy_family": "original_dense",
                "assigned_obligation_id": None,
                "docids": ("D1",),
                "document_decisions": ("irrelevant",),
                "accepted_evidence_ids": (),
            },
        ),
        decision="follow_up",
        selected_obligation_id="O1",
        strategy="focused comparison",
        strategy_family="focused_comparison",
        focused_query="synthetic battery duration comparison",
    )
    encoded = json.dumps(state.to_dict(), sort_keys=True)
    restored = QueryResearchState.from_dict(json.loads(encoded))
    assert restored.to_dict() == state.to_dict()
    assert next_search_text(restored, AgenticLimits()) == state.focused_query

    checkpoint = state.to_dict()
    checkpoint["focused_query"] = state.question
    with pytest.raises(ValueError, match="repeats the original question"):
        QueryResearchState.from_dict(checkpoint)
    checkpoint["focused_query"] = "oneword"
    with pytest.raises(ValueError, match="3 to 24 words"):
        QueryResearchState.from_dict(checkpoint)

    checkpoint = state.to_dict()
    checkpoint["search_count"] = 2
    checkpoint["attempts"].append(
        {
            "round": 2,
            "query": "x",
            "strategy": "focused comparison",
            "strategy_family": "focused_comparison",
            "assigned_obligation_id": "O1",
            "docids": [],
            "document_decisions": [],
            "accepted_evidence_ids": [],
        }
    )
    with pytest.raises(ValueError, match="3 to 24 words"):
        QueryResearchState.from_dict(checkpoint)


def test_rehydration_enforces_no_progress_and_persisted_budget() -> None:
    checkpoint = _state().to_dict()
    checkpoint.update(
        {
            "search_count": 3,
            "decision": "follow_up",
            "selected_obligation_id": "O1",
            "strategy": "cosmetically renamed strategy",
            "strategy_family": "focused_dense",
            "focused_query": "another valid focused evidence query",
            "read_docids": [],
            "attempts": [
                {
                    "round": 1,
                    "query": "Which synthetic battery lasts longer?",
                    "strategy": "original dense search",
                    "strategy_family": "original_dense",
                    "assigned_obligation_id": None,
                    "docids": [],
                    "document_decisions": [],
                    "accepted_evidence_ids": [],
                },
                {
                    "round": 2,
                    "query": "first valid focused evidence query",
                    "strategy": "focused dense retrieval",
                    "strategy_family": "focused_dense",
                    "assigned_obligation_id": "O1",
                    "docids": [],
                    "document_decisions": [],
                    "accepted_evidence_ids": [],
                },
                {
                    "round": 3,
                    "query": "second valid focused evidence query",
                    "strategy": "focused dense retrieval.",
                    "strategy_family": "focused_dense",
                    "assigned_obligation_id": "O1",
                    "docids": [],
                    "document_decisions": [],
                    "accepted_evidence_ids": [],
                },
            ],
        }
    )
    with pytest.raises(ValueError, match="zero-evidence batches"):
        QueryResearchState.from_dict(checkpoint)

    checkpoint["search_count"] = 4
    checkpoint["strategy"] = "materially different next strategy"
    checkpoint["strategy_family"] = "different_next"
    checkpoint["attempts"].append(
        {
            "round": 4,
            "query": "third repeated focused evidence query",
            "strategy": "focused dense retrieval renamed",
            "strategy_family": "focused_dense",
            "assigned_obligation_id": "O1",
            "docids": [],
            "document_decisions": [],
            "accepted_evidence_ids": [],
        }
    )
    with pytest.raises(ValueError, match="historical attempt repeats"):
        QueryResearchState.from_dict(checkpoint)

    checkpoint = _state().to_dict()
    checkpoint.update(
        {
            "budget_max_searches": 1,
            "budget_max_documents": 5,
            "search_count": 1,
            "decision": "follow_up",
            "selected_obligation_id": "O1",
            "strategy": "focused comparison",
            "strategy_family": "focused_comparison",
            "focused_query": "valid focused evidence query",
            "attempts": [
                {
                    "round": 1,
                    "query": "Which synthetic battery lasts longer?",
                    "strategy": "original dense search",
                    "strategy_family": "original_dense",
                    "assigned_obligation_id": None,
                    "docids": [],
                    "document_decisions": [],
                    "accepted_evidence_ids": [],
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="exhausted its research budget"):
        QueryResearchState.from_dict(checkpoint)
