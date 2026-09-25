import json

from mast_retrieval.final_evidence import project_final_evidence


def _complete_facts(facts):
    """Model the complete Task 1 canonical fact contract in projection fixtures."""
    return [
        {
            "claim": "A canonical source claim.",
            "requirement_ids": [],
            "candidate_handle": None,
            "candidate_disposition": None,
            "relationship_ids": [],
            "deterministic_rejection": False,
            "basis": "unspecified",
            "assumptions": [],
            "rationale": "",
            **fact,
        }
        for fact in facts
    ]


def _facts():
    return _complete_facts([
        {
            "fact_id": "F1",
            "claim": "candidate A was born in Northport",
            "exact_quote": "A was born in Northport.",
            "passage_id": "doc-a:1",
            "source_docid": "doc-a",
            "requirement_ids": ["answer-target"],
            "candidate_handle": "A",
            "candidate_disposition": "support",
            "basis": "direct",
        },
        {
            "fact_id": "F2",
            "claim": "candidate A held the requested role",
            "exact_quote": "A served as the requested minister.",
            "passage_id": "doc-a:2",
            "source_docid": "doc-a",
            "requirement_ids": ["R2"],
            "candidate_handle": "A",
            "candidate_disposition": "support",
            "basis": "direct",
        },
        {
            "fact_id": "F3",
            "claim": "candidate B has a different birthplace",
            "exact_quote": "B was born elsewhere.",
            "passage_id": "doc-b:1",
            "source_docid": "doc-b",
            "requirement_ids": ["answer-target"],
            "candidate_handle": "B",
            "candidate_disposition": "reject",
            "deterministic_rejection": True,
            "basis": "direct",
        },
        {
            "fact_id": "F4",
            "claim": "unrelated optional observation",
            "exact_quote": "An unrelated fact.",
            "passage_id": "doc-x:1",
            "source_docid": "doc-x",
            "requirement_ids": ["R3"],
            "basis": "direct",
        },
    ])


def _ledger():
    return [
        {
            "requirement_id": "answer-target",
            "need": "Identify the requested candidate.",
            "status": "partial",
            "support_fact_ids": ["F1"],
            "contradictions": [],
            "acceptance_condition": "The candidate must satisfy the native clues.",
            "candidate_rejections": ["B is not the requested candidate."],
            "candidate_dispositions": [
                {
                    "candidate_handle": "A",
                    "disposition": "support",
                    "fact_ids": ["F1"],
                    "relationship_ids": [],
                    "basis": "direct",
                    "assumptions": [],
                    "rationale": "The quote names A and the requested value.",
                    "revises_prior": False,
                },
                {
                    "candidate_handle": "B",
                    "disposition": "reject",
                    "fact_ids": ["F3"],
                    "relationship_ids": [],
                    "basis": "direct",
                    "assumptions": [],
                    "rationale": "The quote rules out B.",
                    "revises_prior": False,
                },
            ],
            "assessment_history": [
                {
                    "candidate_handle": "A",
                    "disposition": "support",
                    "fact_ids": ["F1"],
                    "rationale": "old duplicate judgment " * 30,
                }
            ],
            "interpretation_history": [{"reason": "old interpretation"}],
        },
        {
            "requirement_id": "R2",
            "need": "Verify the requested role.",
            "status": "supported",
            "support_fact_ids": ["F2"],
            "contradictions": [],
            "acceptance_condition": "The role appears in a source.",
            "candidate_rejections": [],
            "candidate_dispositions": [
                {
                    "candidate_handle": "A",
                    "disposition": "support",
                    "fact_ids": ["F2"],
                    "relationship_ids": [],
                    "basis": "direct",
                    "assumptions": [],
                    "rationale": "The quote states the role.",
                    "revises_prior": False,
                }
            ],
            "assessment_history": [],
            "interpretation_history": [],
        },
    ]


def _packets():
    return [
        {
            "assignment_id": "A1",
            "status": "partial",
            "accepted_fact_ids": ["F1"],
            "candidate_fact_ids": ["F1"],
            "candidate_updates": ["duplicate packet judgment"],
            "candidate_rejections": [],
            "contradictions": [],
            "remaining_gap": "The requested role remains uncertain.",
            "candidate_dispositions": _ledger()[0]["candidate_dispositions"],
        },
        {
            "assignment_id": "A1",
            "status": "partial",
            "accepted_fact_ids": ["F1"],
            "candidate_fact_ids": ["F1"],
            "candidate_updates": ["duplicate packet judgment"],
            "candidate_rejections": [],
            "contradictions": [],
            "remaining_gap": "The requested role remains uncertain.",
            "candidate_dispositions": _ledger()[0]["candidate_dispositions"],
        },
    ]


def _registry():
    return [
        {"candidate_id": "cand-a", "label": "A"},
        {"candidate_id": "cand-b", "label": "B"},
    ]


def test_projection_preserves_useful_quotes_and_all_eligible_requirements():
    result = project_final_evidence(
        facts=_facts(),
        accepted_facts=[],
        packets=_packets(),
        requirement_ledger=_ledger(),
        candidate_registry=_registry(),
        base_payload={"original_question": "Who was born in Northport?"},
    )

    visible = {row["fact_id"] for row in result["validated_original_facts"]}
    assert {"F1", "F2", "F3"} <= visible
    assert "F4" in visible
    assert result["eligible_answer_candidates"] == [
        {"candidate_id": "cand-a", "label": "A", "fact_ids": ["F1"]}
    ]
    contextual = {row["fact_id"]: row for row in result["contextual_facts"]}
    assert contextual["F2"]["citable"] is False
    assert all("claim" not in row for row in result["validated_original_facts"])
    assert all(
        "requirement_ids" not in row for row in result["validated_original_facts"]
    )
    assert result["evidence_packets"] == [
        {
            "assignment_id": "A1",
            "status": "partial",
            "accepted_fact_ids": ["F1"],
            "candidate_fact_ids": ["F1"],
            "contradictions": [],
            "remaining_gap": "The requested role remains uncertain.",
        }
    ]


def test_projection_keeps_inferred_premise_closure_or_omits_whole_candidate():
    facts = [
        {
            "fact_id": "P1",
            "claim": "premise one",
            "exact_quote": "Premise one " + "x" * 100,
            "passage_id": "d:1",
            "candidate_handle": "A",
            "requirement_ids": ["answer-target"],
        },
        {
            "fact_id": "P2",
            "claim": "premise two",
            "exact_quote": "Premise two " + "y" * 100,
            "passage_id": "d:2",
            "candidate_handle": "A",
            "requirement_ids": ["answer-target"],
        },
    ]
    disposition = {
        "candidate_handle": "A",
        "disposition": "support",
        "fact_ids": ["P1", "P2"],
        "basis": "inferred",
        "assumptions": ["Both premises refer to the same candidate."],
        "rationale": "The premises jointly establish the answer.",
    }
    ledger = [
        {
            "requirement_id": "answer-target",
            "need": "Identify A",
            "status": "partial",
            "support_fact_ids": ["P1", "P2"],
            "candidate_dispositions": [disposition],
        }
    ]
    result = project_final_evidence(
        facts=_complete_facts(facts),
        accepted_facts=[],
        packets=[],
        requirement_ledger=ledger,
        candidate_registry=[{"candidate_id": "cand-a", "label": "A"}],
        base_payload={"original_question": "Which candidate?"},
        max_bytes=1500,
    )
    assert (
        len(
            json.dumps(
                result, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode()
        )
        <= 1500
    )
    if result["eligible_answer_candidates"]:
        ids = {row["fact_id"] for row in result["validated_original_facts"]}
        assert {"P1", "P2"} <= ids
        assert not result["candidate_omissions"]
    else:
        assert result["capacity_abstention"]
        omission = result["candidate_omissions"][0]
        assert omission["omitted_premise_ids"] == ["P1", "P2"]


def test_projection_is_deterministic_and_scopes_unselected_omissions():
    kwargs = dict(
        facts=list(reversed(_facts())),
        accepted_facts=[],
        packets=list(reversed(_packets())),
        requirement_ledger=list(reversed(_ledger())),
        candidate_registry=list(reversed(_registry())),
        base_payload={"original_question": "Who was born in Northport?"},
    )
    first = project_final_evidence(**kwargs)
    second = project_final_evidence(**kwargs)
    assert first == second
    assert first["candidate_omissions"] == []
    assert first["omitted_fact_count"] == 0


def test_projection_retains_selected_candidate_rejection_and_reports_capacity():
    result = project_final_evidence(
        facts=_facts(),
        accepted_facts=[],
        packets=[],
        requirement_ledger=_ledger(),
        candidate_registry=_registry(),
        base_payload={"original_question": "Q"},
        max_bytes=900,
    )
    assert (
        len(
            json.dumps(
                result, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode()
        )
        <= 900
    )
    if result["eligible_answer_candidates"]:
        ledger = result["requirement_evidence_ledger"]
        dispositions = [d for row in ledger for d in row["candidate_dispositions"]]
        assert any(d["candidate_handle"] == "A" for d in dispositions)
    else:
        assert result["capacity_abstention"] is not None
        assert result["eligible_answer_candidates"] == []


def test_selected_candidate_bundle_keeps_unreferenced_same_subject_rejection():
    facts = [
        {
            "fact_id": "S1",
            "claim": "A has the requested value",
            "exact_quote": "A is Northport's minister.",
            "passage_id": "d:1",
            "candidate_handle": "A",
            "candidate_disposition": "support",
        },
        {
            "fact_id": "S2",
            "claim": "A is excluded by a separate source observation",
            "exact_quote": (
                "A was explicitly ruled out by the later source. " + "z" * 900
            ),
            "passage_id": "d:2",
            "candidate_handle": "A",
            "candidate_disposition": "reject",
            "deterministic_rejection": True,
        },
    ]
    ledger = [
        {
            "requirement_id": "answer-target",
            "need": "Identify the requested candidate.",
            "status": "partial",
            "support_fact_ids": ["S1"],
            "candidate_dispositions": [
                {
                    "candidate_handle": "A",
                    "disposition": "support",
                    "fact_ids": ["S1"],
                    "basis": "direct",
                    "rationale": "",
                }
            ],
        }
    ]
    result = project_final_evidence(
        facts=_complete_facts(facts),
        accepted_facts=[],
        packets=[],
        requirement_ledger=ledger,
        candidate_registry=[{"candidate_id": "cand-a", "label": "A"}],
        base_payload={"original_question": "Which candidate?"},
    )
    assert {row["fact_id"] for row in result["validated_original_facts"]} == {
        "S1",
        "S2",
    }
    assert result["eligible_answer_candidates"][0]["fact_ids"] == ["S1"]


def test_inferred_binding_keeps_related_revision_premises_before_advertising():
    facts = [
        {
            "fact_id": "R1",
            "exact_quote": "The source describes S.",
            "passage_id": "d:1",
            "candidate_handle": "S",
            "candidate_disposition": "reject",
        },
        {
            "fact_id": "R2",
            "exact_quote": "A later source revises the identification: " + "q" * 800,
            "passage_id": "d:2",
            "candidate_handle": "X",
            "candidate_disposition": "uncertain",
            "assumptions": ["The later source refers to the same subject."],
        },
        {
            "fact_id": "R3",
            "exact_quote": "A source-only observation about X.",
            "passage_id": "d:3",
            "candidate_handle": "X",
            "candidate_disposition": "uncertain",
            "assumptions": ["X remains a possible source subject."],
        },
    ]
    ledger = [
        {
            "requirement_id": "answer-target",
            "need": "Identify the requested candidate.",
            "status": "partial",
            "support_fact_ids": ["R1"],
            "candidate_dispositions": [
                {
                    "candidate_handle": "A",
                    "disposition": "support",
                    "fact_ids": ["R1"],
                    "basis": "inferred",
                    "rationale": "The source subject is linked to A.",
                },
                {
                    "candidate_handle": "S",
                    "disposition": "support",
                    "fact_ids": ["R1", "R2"],
                    "basis": "inferred",
                    "assumptions": ["The revision resolves the source rejection."],
                    "rationale": (
                        "The later source revises the earlier subject judgment."
                    ),
                    "revises_prior": True,
                },
            ],
        }
    ]
    result = project_final_evidence(
        facts=_complete_facts(facts),
        accepted_facts=[],
        packets=[],
        requirement_ledger=ledger,
        candidate_registry=[
            {"candidate_id": "cand-a", "label": "A"},
            {"candidate_id": "cand-s", "label": "S"},
        ],
        base_payload={"original_question": "Which candidate?"},
    )
    if result["eligible_answer_candidates"]:
        assert {row["fact_id"] for row in result["validated_original_facts"]} == {
            "R1",
            "R2",
            "R3",
        }
        active = [
            disposition
            for row in result["requirement_evidence_ledger"]
            for disposition in row["candidate_dispositions"]
        ]
        assert any(
            row["candidate_handle"] == "S"
            and set(row["fact_ids"]) == {"R1", "R2"}
            and row["revises_prior"]
            for row in active
        )
    else:
        assert result["capacity_abstention"] is not None


def test_selected_bundle_retains_empty_premise_source_subject_judgment():
    facts = [
        {
            "fact_id": "N1",
            "exact_quote": "The source identifies subject S.",
            "passage_id": "d:1",
            "candidate_handle": "S",
            "candidate_disposition": "reject",
        }
    ]
    ledger = [
        {
            "requirement_id": "answer-target",
            "need": "Identify the candidate.",
            "status": "partial",
            "support_fact_ids": ["N1"],
            "candidate_dispositions": [
                {
                    "candidate_handle": "A",
                    "disposition": "support",
                    "fact_ids": ["N1"],
                    "basis": "inferred",
                    "rationale": "The source subject is linked to A.",
                },
                {
                    "candidate_handle": "S",
                    "disposition": "support",
                    "fact_ids": ["N1"],
                    "basis": "inferred",
                    "rationale": "The source revision revises the earlier rejection.",
                    "revises_prior": True,
                },
                {
                    "candidate_handle": "S",
                    "disposition": "uncertain",
                    "fact_ids": [],
                    "basis": "inferred",
                    "assumptions": ["The source subject may be the requested entity."],
                    "rationale": "The source subject has not been resolved.",
                },
            ],
        }
    ]
    result = project_final_evidence(
        facts=_complete_facts(facts),
        accepted_facts=[],
        packets=[],
        requirement_ledger=ledger,
        candidate_registry=[
            {"candidate_id": "cand-a", "label": "A"},
            {"candidate_id": "cand-s", "label": "S"},
        ],
        base_payload={"original_question": "Which candidate?"},
    )
    active = [
        disposition
        for row in result["requirement_evidence_ledger"]
        for disposition in row["candidate_dispositions"]
    ]
    assert any(
        disposition["candidate_handle"] == "S"
        and disposition["fact_ids"] == []
        for disposition in active
    )
