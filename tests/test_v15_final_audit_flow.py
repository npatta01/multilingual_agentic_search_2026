"""Production proposal/audit boundary, including unavailable audits and replay."""

import json
from dataclasses import replace

import pytest

from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget
from test_budgeted_subresearcher_trial import RUNNER as r
from test_budgeted_subresearcher_trial import _MemoryStore, _runtime_pool


def pool(quote="Person A was born in Northport."):
    return replace(
        _runtime_pool(),
        question="Where was Person A born?",
        question_sha256=r._sha256_text("Where was Person A born?"),
        original_fact_ids=("F1",),
        original_facts=(
            r.OriginalFact("F1", "Model summary is not evidence", quote, "P1", ("R1",)),
        ),
        original_requirements=(r.OriginalRequirement("R1", "Identify birthplace."),),
    )


def reply(payload):
    return {
        "model": r.MODEL_ID,
        "provider": "OpenAI",
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "cost": 0.0001},
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(payload)}}
        ],
    }, 0.001


class Provider:
    def __init__(self, value="Northport", basis="direct", audit="supported"):
        self.value = value
        self.basis = basis
        self.audit = audit
        self.calls = []

    def __call__(self, body):
        stage = body["response_format"]["json_schema"]["name"]
        self.calls.append(stage)
        if stage == "coordinator_plan_v2":
            assert body["reasoning"]["effort"] == "high"
            assert body["max_tokens"] == 16_384
            return reply(
                {
                    "decision": "finalize",
                    "requirements": [
                        {
                            "requirement_id": "R1",
                            "status": "supported",
                            "candidate_dispositions": [
                                {
                                    "candidate_handle": "A",
                                    "disposition": "support",
                                    "fact_ids": ["F1"],
                                    "basis": "direct",
                                }
                            ],
                        }
                    ],
                    "assignment": None,
                    "rationale": "Use the source.",
                }
            )
        if stage == "coordinated_final_answer_v3":
            return reply(
                {
                    "answer": self.value,
                    "cited_fact_ids": ["F1"],
                    "candidate_handles": ["A"],
                    "answer_candidate_handle": "A",
                    "basis": self.basis,
                    "derivation": "Translate the quoted place."
                    if self.basis != "direct"
                    else "",
                }
            )
        assert stage == "answer_grounding_audit_v1"
        context = json.loads(body["messages"][1]["content"])
        assert context["source_evidence"][0]["exact_quote"]
        assert "Model summary is not evidence" not in json.dumps(context)
        if self.audit == "outage":
            raise RuntimeError("synthetic unavailable audit")
        return reply(
            {
                "value_support": "unsupported"
                if self.audit == "unsupported"
                else "supported",
                "identity_support": "conditional"
                if self.audit == "conditional"
                else "supported",
                "premise_fact_ids": ["F1"],
                "assumptions": ["Identity clue remains unverified."]
                if self.audit == "conditional"
                else [],
                "rationale": "Quoted premises checked against the proposed value.",
            }
        )


def run(tmp_path, provider, *, p=None, store=None):
    return r.run_coordinated_qid(
        p or pool(),
        run_dir=tmp_path,
        cache=LLMResponseCache(store or _MemoryStore(), namespace="v15-final-test"),
        provider_call=provider,
        cost_budget=CostBudget(r._finalization_reserve() + 0.5),
    )


def test_supported_candidate_citations_cannot_pass_unsupported_value(tmp_path):
    provider = Provider(
        value="Invented Study Title", basis="inferred", audit="unsupported"
    )
    result = run(tmp_path, provider, p=pool("The study used cell cultures."))
    assert result.answer.answer == "Insufficient evidence."
    assert result.answer.cited_fact_ids == ()
    assert result.answer.evidence_status == "best_effort"
    assert result.stop_reason is None
    assert len(provider.calls) == 3
    assert (
        json.loads((tmp_path / "answer-grounding.json").read_text())["proposal"][
            "answer"
        ]
        == "Invented Study Title"
    )


@pytest.mark.parametrize(
    "basis,value,expected",
    [
        ("direct", "Northport", "Insufficient evidence."),
        ("translated", "Port du Nord", "Insufficient evidence."),
    ],
)
def test_audit_outage_is_not_a_semantic_rejection(tmp_path, basis, value, expected):
    result = run(tmp_path, Provider(value=value, basis=basis, audit="outage"))
    assert expected in result.answer.answer
    assert result.answer.evidence_status != "supported"
    record = json.loads((tmp_path / "answer-grounding.json").read_text())
    assert record["audit_status"] == "unavailable"
    assert "audit" not in record
    assert result.stop_reason is None


def test_material_identity_gap_qualifies_direct_value(tmp_path):
    result = run(tmp_path, Provider(audit="conditional"))
    assert result.answer.answer == "Tentative answer: Northport"
    assert result.answer.cited_fact_ids == ("F1",)
    assert result.answer.evidence_status == "partial"
    assert any("Identity clue" in s for s in result.answer.unresolved)


def test_validated_proposal_and_audit_replay_without_provider_calls(tmp_path):
    store = _MemoryStore()
    provider = Provider()
    first = run(tmp_path / "first", provider, store=store)
    assert first.answer.answer == "Northport"
    assert first.answer.evidence_status == "supported"

    def forbidden(_body):
        raise AssertionError("cache hit must not dispatch")

    second = run(tmp_path / "second", forbidden, store=store)
    assert second.answer == replace(first.answer, usage=second.usage)
    assert second.usage.provider_calls == 0
    assert second.usage.cache_hits == 3


def test_positive_audit_cannot_certify_precompacted_identity(tmp_path):
    from test_v15_answer_grounding import view

    v = view()
    v["validated_original_facts"] = v["validated_original_facts"][:1]
    v["omitted_fact_count"] = 1
    for d in v["requirement_evidence_ledger"][0]["candidate_dispositions"]:
        d["assumptions"] = []
    v["requirement_evidence_ledger"][0]["candidate_dispositions"][1][
        "omitted_premise_count"
    ] = 1

    def provider(body):
        return reply(
            dict(
                value_support="supported",
                identity_support="supported",
                premise_fact_ids=["F1"],
                assumptions=[],
                rationale="Value explicit.",
            )
        )

    payload = r.CoordinatedAnswerPayload(
        answer="Northport",
        cited_fact_ids=("F1",),
        candidate_handles=("person-a",),
        answer_candidate_handle="person-a",
    )
    result, assumptions = r._audit_final_answer(
        payload,
        final_view=v,
        cache=LLMResponseCache(_MemoryStore(), namespace="v15-test"),
        provider_call=provider,
        cost_budget=CostBudget(0.50),
        run_dir=tmp_path,
        total_usage=r._UsageAccumulator(),
    )
    assert result.answer == "Northport"
    assert any("omitted" in x for x in assumptions)
