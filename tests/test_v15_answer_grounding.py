"""Final value evidence is distinct from same-candidate citation validity."""

import pytest

from mast_retrieval.answer_grounding import (
    AnswerGroundingAudit,
    build_audit_context,
    literal_value_witness,
    validate_audit,
    validate_value_proposal,
)


def proposal(value="Northport", **changes):
    return dict(
        answer=value,
        cited_fact_ids=["F1"],
        answer_candidate_handle="person-a",
        basis="direct",
        derivation="",
        assumptions=[],
        **changes,
    )


def view():
    return {
        "original_question": "Where was the artist, who led a band, born?",
        "requested_output": {"output_type": "birthplace"},
        "question_context": {"question_coverage_gaps": [{"text": "led a band"}]},
        "validated_original_facts": [
            {"fact_id": "F1", "exact_quote": "A was born in Northport."},
            {"fact_id": "F2", "exact_quote": "A played guitar in a band."},
        ],
        "accepted_new_fact_details": [],
        "requirement_evidence_ledger": [
            {
                "candidate_dispositions": [
                    {
                        "candidate_handle": "person-a",
                        "disposition": "support",
                        "fact_ids": ["F1"],
                    },
                    {
                        "candidate_handle": "person-a",
                        "disposition": "uncertain",
                        "fact_ids": ["F2"],
                        "assumptions": ["Leading the band remains unverified."],
                    },
                ]
            }
        ],
    }


def test_candidate_methods_do_not_witness_an_invented_title():
    with pytest.raises(ValueError, match="literal"):
        validate_value_proposal(
            proposal("An invented study title"), {"F1": "The study used cell culture."}
        )


def test_translation_and_grounded_inference_are_not_forced_to_be_literal():
    p = proposal()
    p.update(
        answer="Port du Nord",
        basis="translated",
        derivation="Translate the quoted place name.",
    )
    validate_value_proposal(p, {"F1": "A was born in Northport."})
    p.update(
        answer="1910",
        basis="inferred",
        derivation="Born twenty years before the quoted 1930 event.",
    )
    validate_value_proposal(p, {"F1": "A was twenty years old in 1930."})
    assert not literal_value_witness(p, {"F1": "A was twenty years old in 1930."})


def test_identity_audit_sees_non_value_citations_and_uncertainty():
    context = build_audit_context(proposal(), view())
    assert {r["fact_id"] for r in context["source_evidence"]} == {"F1", "F2"}
    assert "Leading the band" in str(context["candidate_assessments"])
    audit = AnswerGroundingAudit(
        "supported",
        "conditional",
        ("F1", "F2"),
        ("Band leadership is unverified.",),
        "Birthplace is explicit; guitar is not leadership.",
    )
    validate_audit(audit, context)


def test_audit_cannot_invent_references_or_hide_conditions():
    context = build_audit_context(proposal(), view())
    with pytest.raises(ValueError):
        validate_audit(
            AnswerGroundingAudit("supported", "supported", ("unknown",), (), "Seen."),
            context,
        )
    with pytest.raises(ValueError):
        validate_audit(
            AnswerGroundingAudit("supported", "conditional", ("F1",), (), "Maybe."),
            context,
        )


def test_grounded_exclusion_is_distinct_from_missing_identity_evidence():
    context = build_audit_context(proposal(), view())
    with pytest.raises(ValueError):
        validate_audit(
            AnswerGroundingAudit(
                "supported", "unsupported", (), (), "A clue is missing."
            ),
            context,
        )
    validate_audit(
        AnswerGroundingAudit(
            "unsupported",
            "conditional",
            (),
            ("Identity unresolved.",),
            "The proposed value is absent from the evidence.",
        ),
        context,
    )


def test_required_context_is_not_silently_truncated():
    v = view()
    v["original_question"] = "x" * 2000
    with pytest.raises(ValueError, match="bound"):
        build_audit_context(proposal(), v, max_bytes=500)


def test_precompacted_and_missing_identity_premises_remain_visible():
    v = view()
    v["validated_original_facts"] = v["validated_original_facts"][:1]
    v["omitted_fact_count"] = 1
    v["requirement_evidence_ledger"][0]["candidate_dispositions"][1][
        "omitted_premise_count"
    ] = 1
    context = build_audit_context(proposal(), v)
    assert context["omitted_evidence_ids"] == ["F2"]
    assert context["upstream_omitted_fact_count"] == 1
    assert context["upstream_omitted_premise_count"] == 1
