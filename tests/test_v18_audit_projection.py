"""Audits keep proof quotes and uncertainty instead of repeated judgment prose."""

import json

import pytest

from mast_retrieval.answer_grounding import build_audit_context
from test_v15_answer_grounding import proposal, view


def test_repeated_judgments_do_not_evict_their_source_quotes():
    source = view()
    rows = source["requirement_evidence_ledger"][0]["candidate_dispositions"]
    rows[1]["rationale"] = "Identity-role uncertainty. " * 30
    source["requirement_evidence_ledger"][0]["candidate_dispositions"] = rows * 100
    context = build_audit_context(proposal(), source, max_bytes=4000)
    assert len(json.dumps(context).encode()) <= 4000
    assert len(context["candidate_assessments"]) == 2
    assert {row["fact_id"] for row in context["source_evidence"]} == {"F1", "F2"}
    assert "Leading the band remains unverified." in str(context)
    assert context["omitted_evidence_ids"] == []


def test_indispensable_inference_quote_is_not_deleted_to_fit_audit():
    source = view()
    source["validated_original_facts"][1]["exact_quote"] = "premise " * 1000
    judgment = source["requirement_evidence_ledger"][0]["candidate_dispositions"][0]
    judgment.update(
        basis="inferred",
        fact_ids=["F1", "F2"],
        rationale="The answer follows only from both premises.",
    )
    with pytest.raises(ValueError, match="bound"):
        build_audit_context(proposal(), source, max_bytes=4000)


def test_unselected_alternative_does_not_make_selected_audit_incomplete():
    source = view()
    source.update(
        projection_schema="mast-final-evidence-v1",
        omitted_fact_count=10,
        candidate_omissions=[
            {"candidate_handle": "unrelated-person", "omitted_fact_count": 10}
        ],
    )
    context = build_audit_context(proposal(), source)
    assert context["upstream_omitted_fact_count"] == 0
    source["candidate_omissions"].append(
        {"candidate_handle": "person-a", "omitted_fact_count": 1}
    )
    assert build_audit_context(proposal(), source)["upstream_omitted_fact_count"] == 1


@pytest.mark.parametrize(
    "omitted_candidate,qualified",
    [
        ("unrelated-person", False),
        ("person-a", True),
    ],
)
def test_rendered_audit_qualification_uses_candidate_scope(
    tmp_path, omitted_candidate, qualified
):
    from mast_retrieval.llm_cache import LLMResponseCache
    from mast_retrieval.rag import CostBudget
    from test_budgeted_subresearcher_trial import RUNNER as r
    from test_budgeted_subresearcher_trial import _MemoryStore
    from test_v15_final_audit_flow import reply

    source = view()
    source["requirement_evidence_ledger"][0]["candidate_dispositions"] = [
        source["requirement_evidence_ledger"][0]["candidate_dispositions"][0]
    ]
    source.update(
        projection_schema="mast-final-evidence-v1",
        omitted_fact_count=20,
        candidate_omissions=[
            {"candidate_handle": omitted_candidate, "omitted_fact_count": 20}
        ],
    )

    def provider(_body):
        return reply(
            dict(
                value_support="supported",
                identity_support="supported",
                premise_fact_ids=["F1"],
                assumptions=[],
                rationale="The value is explicit in the source.",
            )
        )

    source["validated_original_facts"].append(
        {
            "fact_id": "source-uncertainty",
            "candidate_handle": "person-a",
            "exact_quote": "The identification remains conditional.",
            "assumptions": ["Source identity is unresolved."],
        }
    )
    source["requirement_evidence_ledger"][0]["candidate_dispositions"].append(
        {
            "candidate_handle": "related-subject",
            "fact_ids": ["F1"],
            "assumptions": ["Related premise is conditional."],
        }
    )
    result, assumptions = r._audit_final_answer(
        r.CoordinatedAnswerPayload(
            answer="Northport",
            cited_fact_ids=("F1",),
            answer_candidate_handle="person-a",
            candidate_handles=("person-a",),
        ),
        final_view=source,
        cache=LLMResponseCache(_MemoryStore(), namespace="v18-audit"),
        provider_call=provider,
        cost_budget=CostBudget(0.5),
        run_dir=tmp_path,
        total_usage=r._UsageAccumulator(),
    )
    assert result.answer == "Northport"
    assert "Source identity is unresolved." in assumptions
    assert "Related premise is conditional." in assumptions
    assert (
        "Some evidence was omitted from the bounded audit." in assumptions
    ) is qualified


@pytest.mark.parametrize(
    "annotation",
    [
        {"deterministic_rejection": True},
        {"candidate_disposition": "reject"},
        {"candidate_disposition": "uncertain"},
        {"assumptions": ["Identity is unresolved."]},
    ],
)
def test_source_only_uncertainty_cannot_be_removed_for_audit_size(annotation):
    source = view()
    source["validated_original_facts"].append(
        {
            "fact_id": "adverse",
            "candidate_handle": "person-a",
            "exact_quote": "material source observation " * 1000,
            **annotation,
        }
    )
    with pytest.raises(ValueError, match="bound"):
        build_audit_context(proposal(), source, max_bytes=4000)


def test_audit_keeps_transitive_related_revision_premises():
    source = view()
    source["validated_original_facts"].append(
        {
            "fact_id": "F3",
            "candidate_handle": "third-subject",
            "exact_quote": "Final source premise.",
        }
    )
    source["requirement_evidence_ledger"][0]["candidate_dispositions"] = [
        {"candidate_handle": "person-a", "fact_ids": ["F1"]},
        {"candidate_handle": "second-subject", "fact_ids": ["F1", "F2"]},
        {
            "candidate_handle": "third-subject",
            "fact_ids": ["F2", "F3"],
            "assumptions": ["A transitive identity link remains uncertain."],
        },
    ]
    context = build_audit_context(proposal(), source)
    assert {row["fact_id"] for row in context["source_evidence"]} == {"F1", "F2", "F3"}
    assert len(context["related_assessments"]) == 2
    assert "A transitive identity link remains uncertain." in str(context)


def test_capacity_failure_retains_related_assumptions():
    source = view()
    source["validated_original_facts"].append(
        {
            "fact_id": "F3",
            "candidate_handle": "third-subject",
            "exact_quote": "Long related premise " * 2000,
            "assumptions": ["Related identity remains uncertain."],
        }
    )
    source["requirement_evidence_ledger"][0]["candidate_dispositions"].append(
        {
            "candidate_handle": "third-subject",
            "fact_ids": ["F1", "F3"],
            "assumptions": ["Related chronology remains uncertain."],
        }
    )
    with pytest.raises(ValueError, match="bound") as caught:
        build_audit_context(proposal(), source, max_bytes=4000)
    assert "Related identity remains uncertain." in caught.value.assumptions
    assert "Related chronology remains uncertain." in caught.value.assumptions


def test_untagged_sources_do_not_share_an_identity():
    source = view()
    for row in source["validated_original_facts"]:
        row.pop("candidate_handle", None)
    source["validated_original_facts"].append(
        {
            "fact_id": "unrelated",
            "exact_quote": "Other uncertainty " * 2000,
            "assumptions": ["Unrelated uncertainty."],
        }
    )
    context = build_audit_context(proposal(), source, max_bytes=4000)
    assert "unrelated" not in {row["fact_id"] for row in context["source_evidence"]}


def test_related_source_subject_uncertainty_without_premise_ids_survives():
    source = view()
    source["validated_original_facts"][0]["candidate_handle"] = "related-source"
    source["requirement_evidence_ledger"][0]["candidate_dispositions"].append(
        {
            "candidate_handle": "related-source",
            "disposition": "uncertain",
            "fact_ids": [],
            "assumptions": ["Source subject identification is unresolved."],
        }
    )
    context = build_audit_context(proposal(), source)
    assert "Source subject identification is unresolved." in str(
        context["related_assessments"]
    )
