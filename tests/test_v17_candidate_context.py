from dataclasses import replace

import pytest

from mast_retrieval.candidate_context import CandidateRegistry, eligible_bindings
from test_budgeted_subresearcher_trial import RUNNER as r
from test_budgeted_subresearcher_trial import _runtime_pool


def assessment(target="article", basis="inferred", **changes):
    return {
        "candidate_handle": target,
        "fact_ids": ["F1"],
        "disposition": "support",
        "basis": basis,
        "rationale": "The cited journal information links the article's venue.",
        **changes,
    }


def test_cross_subject_inference_is_not_identity_merge():
    facts = {"F1": {"fact_id": "F1", "candidate_handle": "journal"}}
    assert eligible_bindings(facts, [assessment()]) == {"F1": {"article"}}
    assert eligible_bindings(facts, [assessment(basis="direct")]) == {}
    assert eligible_bindings(facts, [assessment(rationale="")]) == {}
    assert eligible_bindings(facts, [assessment(fact_ids=["invented"])]) == {}


def test_rejection_stays_candidate_scoped_and_deterministic_rejection_absolute():
    facts = {"F1": {"fact_id": "F1", "candidate_handle": "journal"}}
    reject = assessment(disposition="reject")
    assert eligible_bindings(facts, [assessment(), reject]) == {}
    assert eligible_bindings(facts, [assessment("other-article"), reject]) == {
        "F1": {"other-article"}
    }
    facts["F1"]["deterministic_rejection"] = True
    assert eligible_bindings(facts, [assessment(revises_prior=True)]) == {}


def test_labels_do_not_merge_and_unknown_host_ids_fail():
    registry = CandidateRegistry.build(
        "case-a", [assessment("Alex Lee"), assessment("Alex  Lee")]
    )
    assert len(registry.pairs) == 2
    assert registry == CandidateRegistry.build(
        "case-a", [assessment("Alex  Lee"), assessment("Alex Lee")]
    )
    assert registry != CandidateRegistry.build(
        "case-b", [assessment("Alex Lee"), assessment("Alex  Lee")]
    )
    with pytest.raises(ValueError):
        registry.decode("cand_invented", allow_new=True)
    with pytest.raises(ValueError):
        registry.decode("New final candidate")
    assert (
        registry.decode("New research candidate", allow_new=True)
        == "New research candidate"
    )


def test_coordinator_acceptance_and_final_eligibility_agree_on_inference():
    base = _runtime_pool()
    fact = replace(
        base.original_facts[0],
        candidate_handle="journal",
        candidate_disposition="support",
    )
    pool = replace(base, original_facts=(fact,))
    ledger = r._initial_requirement_ledger(pool)
    d = r.CandidateDispositionPayload(
        "article",
        "support",
        (fact.fact_id,),
        (),
        "inferred",
        ("Venue link remains inferred.",),
        "The source links this venue to the article.",
    )
    rows = tuple(
        r.RequirementAssessmentPayload(
            x.requirement_id, x.need, "partial", (fact.fact_id,), (), (d,)
        )
        for x in ledger
    )
    accepted = r._validate_requirement_assessments(
        rows, current_ledger=ledger, pool=pool
    )
    view = {
        "validated_original_facts": r._fact_rows(pool.original_facts),
        "requirement_evidence_ledger": r.msgspec.to_builtins(accepted),
    }
    bindings = r._fact_candidate_handles_from_final_view(view)
    assert bindings[fact.fact_id] == {"article"}
    payload = r.CoordinatedAnswerPayload(
        "Value", (fact.fact_id,), ("different-person",), "different-person"
    )
    with pytest.raises(ValueError, match="does not match"):
        r._validate_coordinated_answer_payload(
            payload,
            allowed_fact_ids={fact.fact_id},
            ledger_support_ids={fact.fact_id},
            citation_required=True,
            fact_candidate_handles=bindings,
        )


def test_final_model_uses_host_id_and_cache_replays_canonical_binding(tmp_path):
    import json

    from test_budgeted_subresearcher_trial import _MemoryStore
    from test_v15_final_audit_flow import Provider, reply, run

    class HostIdProvider(Provider):
        def __call__(self, body):
            if (
                body["response_format"]["json_schema"]["name"]
                == "coordinated_final_answer_v3"
            ):
                self.calls.append("coordinated_final_answer_v3")
                prompt = json.loads(body["messages"][1]["content"])
                choice = next(
                    x for x in prompt["eligible_answer_candidates"] if x["label"] == "A"
                )
                assert choice["fact_ids"] == ["F1"]
                assert choice["candidate_id"].startswith("cand_")
                return reply(
                    dict(
                        answer="Northport",
                        cited_fact_ids=["F1"],
                        candidate_handles=[choice["candidate_id"]],
                        answer_candidate_handle=choice["candidate_id"],
                        basis="direct",
                        derivation="",
                        assumptions=[],
                    )
                )
            return super().__call__(body)

    store = _MemoryStore()
    provider = HostIdProvider()
    first = run(tmp_path / "first", provider, store=store)
    assert first.answer.answer == "Northport"

    def forbidden(body):
        raise AssertionError("cached request attempted provider call")

    second = run(tmp_path / "second", forbidden, store=store)
    assert second.answer.answer == first.answer.answer
    assert second.answer.usage.provider_calls == 0


def test_audit_related_judgments_have_all_premises_or_explicit_omissions():
    from mast_retrieval.answer_grounding import build_audit_context

    proposal = {"answer_candidate_handle": "B", "cited_fact_ids": ["F1"]}
    view = {
        "validated_original_facts": [
            {"fact_id": "F1", "exact_quote": "Value"},
            {"fact_id": "F2", "exact_quote": "Different subject"},
        ],
        "requirement_evidence_ledger": [
            {
                "candidate_dispositions": [
                    {
                        "candidate_handle": "A",
                        "disposition": "reject",
                        "fact_ids": ["F1", "F2", "F3"],
                    },
                ]
            }
        ],
    }
    context = build_audit_context(proposal, view)
    supplied = {row["fact_id"] for row in context["source_evidence"]}
    assert supplied == {"F1", "F2"}
    assert context["omitted_evidence_ids"] == ["F3"]
    for judgment in context["related_assessments"]:
        assert set(judgment["fact_ids"]) <= supplied | set(
            context["omitted_evidence_ids"]
        )


def test_final_prompt_does_not_offer_judgment_outside_ledger_support():
    import json

    from mast_retrieval.subresearch import CandidateDisposition

    pool = _runtime_pool()
    fact = replace(
        pool.original_facts[0], candidate_handle="B", candidate_disposition="support"
    )
    pool = replace(pool, original_facts=(fact,))
    ledger = tuple(
        replace(
            row,
            support_fact_ids=(),
            status="missing",
            candidate_dispositions=(
                CandidateDisposition(
                    candidate_handle="B",
                    disposition="support",
                    fact_ids=(fact.fact_id,),
                ),
            ),
        )
        for row in r._initial_requirement_ledger(pool)
    )
    view = json.loads(
        r._coordinated_final_prompt(
            pool=pool,
            packets=(),
            accepted_facts=(),
            requirement_ledger=ledger,
        )
    )
    assert view["eligible_answer_candidates"] == []
