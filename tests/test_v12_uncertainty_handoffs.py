"""Uncertainty survives research boundaries without forbidding grounded inference."""

import json
from dataclasses import replace

import pytest

from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget
from mast_retrieval.subresearch import CandidateDisposition, RequirementEvidence
from test_budgeted_subresearcher_trial import RUNNER as r
from test_budgeted_subresearcher_trial import (
    _MemoryStore,
    _OrderedProvider,
    _runtime_pool,
)


def judgment(
    *, assumptions=("The place reference denotes candidate A.",), revise=False
):
    return r.CandidateDispositionPayload(
        "candidate-a",
        "support",
        ("D0F1",),
        (),
        "inferred" if assumptions else "direct",
        assumptions,
        "The source identifies A; its role in the question needs assessment.",
        revise,
    )


def assessment(d=None, status="supported"):
    return r.RequirementAssessmentPayload(
        "R1",
        "Find the funding award.",
        status,
        ("D0F1",),
        (),
        (d or judgment(),),
    )


def test_alias_and_fallback_preserve_assessment_uncertainty():
    pool = _runtime_pool()
    handles = r._coordinator_fact_handle_map(pool, ())
    plan = r.CoordinatorPlan("finalize", (assessment(),), None, "Retain uncertainty.")
    encoded = r._encode_coordinator_plan(plan, handles)
    assert encoded.requirements[0].candidate_dispositions[0].fact_ids != ("D0F1",)
    decoded = r._decode_coordinator_plan(encoded, handles)
    assert decoded == plan
    ledger = r._assessed_requirement_ledger(
        r._validate_requirement_assessments(
            plan.requirements,
            current_ledger=r._initial_requirement_ledger(pool),
            pool=pool,
        ),
        current_ledger=r._initial_requirement_ledger(pool),
    )
    assert ledger[0].status == "partial"
    fallback = r._fallback_coordinator_plan(
        ledger,
        pool=pool,
        attempted_queries=set(),
        used_assignment_ids=set(),
        researched_requirement_ids=set(),
        can_delegate=False,
    )
    assert (
        fallback.requirements[0].candidate_dispositions[0].assumptions
        == judgment().assumptions
    )


def test_explicit_reassessment_resolves_assumption_and_retains_history():
    pool = _runtime_pool()
    first = r._assessed_requirement_ledger(
        (assessment(status="partial"),),
        current_ledger=r._initial_requirement_ledger(pool),
    )
    revised = assessment(judgment(assumptions=(), revise=True))
    normalized = r._validate_requirement_assessments(
        (revised,), current_ledger=first, pool=pool
    )
    result = r._assessed_requirement_ledger(normalized, current_ledger=first)[0]
    assert result.status == "supported"
    assert not result.candidate_dispositions[0].assumptions
    assert result.assessment_history[0].assumptions
    restored = r._requirements_from_ledger((result,))[0]
    assert restored.assessment_history == result.assessment_history


@pytest.mark.parametrize("conditional", [True, False])
def test_end_to_end_inference_qualifies_only_unresolved_premises(tmp_path, conditional):
    d = judgment(
        assumptions=("The ambiguous reference denotes A.",) if conditional else ()
    )
    # A supported inference need not be a verbatim final answer in one document.
    if not conditional:
        d = r.CandidateDispositionPayload(
            "candidate-a",
            "support",
            ("D0F1",),
            (),
            "inferred",
            (),
            "The supplied observations jointly establish the required relationship.",
        )
    plan = r.CoordinatorPlan(
        "finalize", (assessment(d),), None, "Answer using current premises."
    )
    provider = _OrderedProvider(
        [
            r.msgspec.to_builtins(plan),
            {
                "answer": "Candidate A",
                "cited_fact_ids": ["D0F1"],
                "candidate_handles": ["candidate-a"],
                "answer_candidate_handle": "candidate-a",
                "basis": "inferred",
                "derivation": "The fixture premises jointly identify the candidate.",
            },
            {
                "value_support": "supported",
                "identity_support": "supported",
                "premise_fact_ids": ["D0F1"],
                "assumptions": [],
                "rationale": "Source premises establish the value and candidate.",
            },
        ]
    )
    result = r.run_coordinated_qid(
        _runtime_pool(),
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="v12-test"),
        provider_call=provider,
        cost_budget=CostBudget(r._finalization_reserve() + 0.50),
    )
    assert result.stop_reason is None
    assert result.usage.provider_calls == 3
    assert result.subresearchers == 0
    assert result.answer.cited_fact_ids == ("D0F1",)
    assert result.answer.evidence_status == ("partial" if conditional else "supported")
    assert result.answer.answer.startswith("Tentative answer:") == conditional
    assert (
        any("Unresolved assumption:" in x for x in result.answer.unresolved)
        == conditional
    )


def test_native_ambiguity_and_gaps_reach_worker_and_final_without_becoming_evidence():
    pool = replace(
        _runtime_pool(),
        question_interpretations=(
            {
                "requirement_id": "R1",
                "source_quote": "Alpha",
                "interpretation_status": "ambiguous",
                "alternatives": ["birthplace", "former site"],
            },
        ),
        question_coverage_gaps=(
            {"source_quote": "1901", "reason": "numeric mention needs interpretation"},
        ),
        provisional_reader_leads=(
            {"need_id": "N1", "need": "Maybe A", "status": "unverified"},
        ),
    )
    context = r._question_context(pool)
    assert context["native_readings"][0]["alternatives"] == [
        "birthplace",
        "former site",
    ]
    assert context["coverage_gaps"][0]["source_quote"] == "1901"
    final = json.loads(
        r._coordinated_final_prompt(
            pool=pool,
            packets=(),
            accepted_facts=(),
            requirement_ledger=r._initial_requirement_ledger(pool),
        )
    )
    assert final["question_context"] == context
    assert "provisional_reader_leads" not in final
    assert final["requirement_evidence_ledger"][0]["support_fact_ids"] == []


def test_coalescing_does_not_erase_assumptions_without_revision():
    old = judgment()
    new = judgment(assumptions=())
    merged = r._coalesce_candidate_dispositions((old, new))
    assert merged[0].assumptions == old.assumptions
    revised = r._coalesce_candidate_dispositions(
        (old, judgment(assumptions=(), revise=True))
    )
    assert revised[0].assumptions == ()


def test_unrelated_candidate_assumption_does_not_qualify_selected_answer():
    values = (
        CandidateDisposition(
            "candidate-a",
            "support",
            ("F1",),
            basis="inferred",
            rationale="Grounded join.",
        ),
        CandidateDisposition(
            "candidate-b",
            "uncertain",
            ("F2",),
            basis="inferred",
            assumptions=("Unverified B.",),
            rationale="B is an alternative.",
        ),
    )
    assert (
        r.unresolved_assumptions(values, ("F1",), candidate_handle="candidate-a") == ()
    )


def test_compaction_retains_uncertainty_and_marks_lost_premises(monkeypatch):
    pool = _runtime_pool()
    d = CandidateDisposition(
        "candidate-a",
        "support",
        ("D0F1",),
        basis="inferred",
        assumptions=("Role unverified.",),
        rationale="Only the entity is identified.",
    )
    ledger = (
        RequirementEvidence(
            "R1",
            "Find the funding award.",
            "partial",
            ("D0F1",),
            candidate_dispositions=(d,),
        ),
    )
    # A small budget must omit the complete proof, never retain bare support.
    # If the proof fits, its exact unresolved assumption remains visible.
    baseline = json.loads(
        r._coordinated_final_prompt(
            pool=pool, packets=(), accepted_facts=(), requirement_ledger=ledger
        )
    )
    monkeypatch.setattr(
        r, "MAX_FINAL_PROMPT_BYTES", len(r._canonical_json(baseline)) - 10
    )
    view = json.loads(
        r._coordinated_final_prompt(
            pool=pool, packets=(), accepted_facts=(), requirement_ledger=ledger
        )
    )
    assert baseline["requirement_evidence_ledger"][0]["candidate_dispositions"][0][
        "assumptions"
    ] == ["Role unverified."]
    assert view["capacity_abstention"]["reason"]
    assert not view.get("eligible_answer_candidates")
    assert all(
        not row["support_fact_ids"]
        for row in view.get("requirement_evidence_ledger", ())
    )
    assert ledger[0].candidate_dispositions[0].assumptions == ("Role unverified.",)


def test_interrupted_worker_preserves_extraction_uncertainty(tmp_path):
    from test_worker_interruption_regressions import (
        _extraction_payload,
        _FailAfterProvider,
        _run,
    )

    payload = _extraction_payload()
    payload["facts"][0].update(
        basis="inferred",
        assumptions=["The referent is A."],
        rationale="Source names A, but not its query role.",
    )
    result = _run(tmp_path, _FailAfterProvider([payload], fail_on=2))
    assert result.packet.candidate_dispositions[0].assumptions == (
        "The referent is A.",
    )
    assert result.observations[0]["assumptions"] == ["The referent is A."]
    assert result.packet.status == "partial"


def test_worker_packet_cannot_silently_strip_prior_assumption(tmp_path):
    from mast_retrieval.subresearch import SubresearcherLimits
    from test_budgeted_subresearcher_trial import _progress_payloads

    payloads = _progress_payloads()[:-1]
    payloads[1]["facts"][0].update(
        basis="inferred",
        assumptions=["The referent is A."],
        rationale="Source names A, but not its query role.",
    )
    result = r.run_qid(
        _runtime_pool(),
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="v12-worker-test"),
        provider_call=_OrderedProvider(payloads),
        cost_budget=CostBudget(0.10),
        limits=SubresearcherLimits(3, 1, 3),
        generate_answer=False,
    )
    assert result.stop_reason is None
    assert result.packet.status == "partial"
    assert result.packet.candidate_dispositions[0].assumptions == (
        "The referent is A.",
    )
    assert result.usage.provider_calls == 8


def test_assumption_scope_does_not_spread_to_direct_premise():
    merged = r._coalesce_candidate_dispositions(
        (
            r.CandidateDispositionPayload(
                "A",
                "support",
                ("F1",),
                basis="inferred",
                assumptions=("H",),
                rationale="F1 needs H.",
            ),
            r.CandidateDispositionPayload(
                "A",
                "support",
                ("F2",),
                basis="direct",
                rationale="F2 directly establishes this relation.",
            ),
        )
    )
    values = r._candidate_dispositions(merged, allowed_fact_ids={"F1", "F2"})
    assert r.unresolved_assumptions(values, ("F2",), candidate_handle="A") == ()
    assert r.unresolved_assumptions(values, ("F1",), candidate_handle="A") == ("H",)


def test_authoritative_revision_supersedes_initial_uncertainty_not_source_identity():
    view = {
        "validated_original_facts": [
            {
                "fact_id": "F1",
                "candidate_handle": "A",
                "candidate_disposition": "uncertain",
            }
        ]
    }
    revised = CandidateDisposition(
        "A",
        "support",
        ("F1",),
        basis="inferred",
        rationale="Other premises establish the role.",
        revises_prior=True,
    )
    assert r._fact_candidate_handles_from_final_view(
        view, authoritative_candidate_dispositions=(revised,)
    ) == {"F1": {"A"}}
    wrong = replace(revised, candidate_handle="B")
    assert (
        r._fact_candidate_handles_from_final_view(
            view, authoritative_candidate_dispositions=(wrong,)
        )
        == {}
    )


def test_uncertain_premises_reach_scoped_worker_without_becoming_support():
    d = CandidateDisposition(
        "A",
        "uncertain",
        ("D0F1",),
        basis="inferred",
        assumptions=("Role unknown",),
        rationale="Worth testing.",
    )
    pool = _runtime_pool()
    pool = replace(
        pool,
        original_facts=(replace(pool.original_facts[0], requirement_ids=()),),
        original_requirements=(
            replace(pool.original_requirements[0], candidate_dispositions=(d,)),
        ),
    )
    assignment = r.AssignmentPlan(
        "A1", ("R1",), "Test the proposed role.", "candidate role evidence"
    )
    assert [f.fact_id for f in r._facts_for_assignment(pool, assignment)] == ["D0F1"]
    assert pool.original_requirements[0].support_fact_ids == ()


def test_compacted_revision_does_not_break_finalization(tmp_path, monkeypatch):
    original = r._coordinated_final_prompt

    def compacted(**kwargs):
        view = json.loads(original(**kwargs))
        view["validated_original_facts"] = []
        view["accepted_new_fact_details"] = []
        for row in view["requirement_evidence_ledger"]:
            row["support_fact_ids"] = []
            row["status"] = "missing"
            for d in row["candidate_dispositions"]:
                d["fact_ids"] = []
                d["omitted_premise_count"] = 1
        return json.dumps(view)

    monkeypatch.setattr(r, "_coordinated_final_prompt", compacted)
    provider = _OrderedProvider(
        [
            r.msgspec.to_builtins(
                r.CoordinatorPlan(
                    "finalize",
                    (assessment(judgment(assumptions=(), revise=True)),),
                    None,
                    "New assessment.",
                )
            ),
            {
                "answer": "Insufficient evidence.",
                "cited_fact_ids": [],
                "answer_kind": "insufficient_evidence",
            },
        ]
    )
    result = r.run_coordinated_qid(
        _runtime_pool(),
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="v12-compaction"),
        provider_call=provider,
        cost_budget=CostBudget(r._finalization_reserve() + 0.50),
    )
    assert result.stop_reason is None
    assert result.answer.evidence_status == "best_effort"
    assert result.requirement_ledger[0].candidate_dispositions[0].fact_ids == ("D0F1",)


def test_explicit_revision_cannot_override_host_numeric_rejection():
    d = CandidateDisposition(
        "A",
        "support",
        ("F1",),
        basis="inferred",
        rationale="Reconsider interpretation.",
        revises_prior=True,
    )
    view = {
        "validated_original_facts": [
            {
                "fact_id": "F1",
                "candidate_handle": "A",
                "candidate_disposition": "reject",
                "deterministic_rejection": True,
            }
        ]
    }
    assert (
        r._fact_candidate_handles_from_final_view(
            view, authoritative_candidate_dispositions=(d,)
        )
        == {}
    )
