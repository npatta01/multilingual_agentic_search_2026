from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from mast_retrieval.subresearch import (
    CandidateDisposition,
    EvidencePacket,
    RequirementEvidence,
    ResearchUsage,
)

ROOT = Path(__file__).parents[1]


def _load_script(name: str, relative_path: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


RUNNER = _load_script(
    "v11_observation_support_budgeted",
    "scripts/run_budgeted_subresearcher_trial.py",
)
CANARY = _load_script(
    "v11_observation_support_canary",
    "scripts/run_multilingual_team_canary.py",
)


def _canonical_facts(*fact_ids: str) -> dict[str, dict[str, object]]:
    return {
        fact_id: {
            "fact_id": fact_id,
            "claim": f"Claim {fact_id}",
            "exact_quote": f"Quote {fact_id}",
            "passage_id": f"passage-{fact_id}",
            "requirement_ids": ("reader-need",),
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


def _packet(
    *,
    accepted_fact_ids: tuple[str, ...] = ("observation-a",),
    candidate_dispositions: tuple[CandidateDisposition, ...] = (),
    candidate_fact_ids: tuple[str, ...] = (),
) -> EvidencePacket:
    return EvidencePacket(
        assignment_id="assignment-orchid",
        need="Identify the requested institution.",
        status="partial",
        attempted_queries=(),
        documents=(),
        accepted_fact_ids=accepted_fact_ids,
        candidate_updates=(),
        candidate_rejections=("Candidate Yarrow is rejected by the supplied bound.",),
        contradictions=(),
        remaining_gap="The surviving candidate still needs confirmation.",
        suggested_next_investigation=None,
        suggested_strategy_justified=False,
        usage=ResearchUsage(),
        candidate_dispositions=candidate_dispositions,
        candidate_fact_ids=candidate_fact_ids,
    )


def test_unassessed_packet_does_not_promote_observation() -> None:
    current = RequirementEvidence(
        requirement_id="reader-need",
        need="Identify the requested institution.",
        status="missing",
    )

    updated = RUNNER.merge_requirement_evidence(
        current,
        assignment_id="assignment-orchid",
        packet=_packet(),
        canonical_facts=_canonical_facts("observation-a"),
    )

    assert updated.support_fact_ids == ()
    assert updated.candidate_rejections == (
        "Candidate Yarrow is rejected by the supplied bound.",
    )


def test_final_answer_rejects_citation_with_missing_candidate_binding() -> None:
    payload = RUNNER.CoordinatedAnswerPayload(
        answer="Candidate Amber",
        cited_fact_ids=("observation-a", "observation-b"),
        candidate_handles=("candidate-amber",),
        answer_candidate_handle="candidate-amber",
    )

    with pytest.raises(ValueError, match="candidate"):
        RUNNER._validate_coordinated_answer_payload(
            payload,
            allowed_fact_ids={"observation-a", "observation-b"},
            ledger_support_ids={"observation-a", "observation-b"},
            citation_required=True,
            fact_candidate_handles={"observation-a": {"candidate-amber"}},
        )


def test_candidate_observations_allow_support_and_rejection_to_merge() -> None:
    dispositions = (
        RUNNER.CandidateDispositionPayload(
            "candidate-amber", "support", ("observation-a",), ()
        ),
        RUNNER.CandidateDispositionPayload(
            "candidate-yarrow", "reject", ("observation-b",), ("date-bound",)
        ),
    )
    synthesis = RUNNER.PacketSynthesis(
        status="partial",
        accepted_fact_ids=("observation-a",),
        candidate_updates=("Candidate Amber remains possible.",),
        candidate_rejections=("Candidate Yarrow is rejected by the supplied bound.",),
        contradictions=(),
        remaining_gap="The surviving candidate still needs confirmation.",
        suggested_next_investigation=None,
        candidate_dispositions=dispositions,
        candidate_fact_ids=("observation-a", "observation-b"),
    )

    RUNNER._validate_packet_synthesis(
        synthesis,
        relevant_fact_ids={"observation-a", "observation-b"},
        allowed_relationship_ids={"date-bound"},
    )
    packet = _packet(
        accepted_fact_ids=("observation-a",),
        candidate_dispositions=(
            CandidateDisposition("candidate-amber", "support", ("observation-a",), ()),
            CandidateDisposition(
                "candidate-yarrow",
                "reject",
                ("observation-b",),
                ("date-bound",),
            ),
        ),
        candidate_fact_ids=("observation-a", "observation-b"),
    )
    updated = RUNNER.merge_requirement_evidence(
        RequirementEvidence("reader-need", "Identify the requested institution."),
        assignment_id="assignment-orchid",
        packet=packet,
        canonical_facts=_canonical_facts("observation-a", "observation-b"),
    )

    assert updated.support_fact_ids == ("observation-a",)
    assert updated.candidate_rejections == (
        "Candidate Yarrow is rejected by the supplied bound.",
    )
    assert updated.candidate_dispositions[1].disposition == "reject"


def test_query_only_bootstrap_leaves_candidate_assessment_to_coordinator() -> None:
    payload = CANARY.LeadBootstrapPayload(
        requirements=(
            CANARY.LeadRequirementPayload(
                requirement_id="answer-target",
                need="Identify the requested institution.",
                source_quote="Which institution",
                interpretation_status="clear",
            ),
        ),
        rationale="Interpret the query independently of retrieved candidates.",
        requested_output=CANARY.RequestedOutputPayload(
            "institution", "Which institution"
        ),
    )
    requirements = CANARY._materialize_lead_requirements(payload)
    assert requirements[0].provisional is True
    assert requirements[0].status == "missing"
    assert requirements[0].support_fact_ids == ()
    assert requirements[0].candidate_dispositions == ()


def test_invalid_delegation_fallback_preserves_new_candidate_judgment():
    from test_v11_generic_contracts import _pool

    pool = _pool()
    ledger = (RequirementEvidence("R1", "Identify the award recipient."),)
    plan = RUNNER.CoordinatorPlan(
        "delegate",
        (
            RUNNER.RequirementAssessmentPayload(
                "R1",
                ledger[0].need,
                "partial",
                ("F1",),
                (),
                (
                    RUNNER.CandidateDispositionPayload(
                        "candidate-amber", "support", ("F1",)
                    ),
                ),
            ),
        ),
        None,
        "The observation supports the candidate, but delegation is malformed.",
    )
    kwargs = dict(
        pool=pool,
        attempted_queries=set(),
        used_assignment_ids=set(),
        researched_requirement_ids=set(),
        can_delegate=False,
    )
    repaired = RUNNER._fallback_coordinator_plan_after_invalid(
        plan, current_ledger=ledger, **kwargs
    )
    validated = RUNNER._validate_coordinator_plan(
        repaired, current_ledger=ledger, **kwargs
    )
    assert validated.decision == "finalize"
    assert validated.requirements[0].candidate_dispositions[0].fact_ids == ("F1",)


def test_worker_retains_rejected_observation_without_promoting_it(tmp_path):
    import hashlib

    from mast_retrieval.llm_cache import LLMResponseCache
    from mast_retrieval.rag import CostBudget
    from test_budgeted_subresearcher_trial import _MemoryStore, _OrderedProvider

    question = "Which institute was founded between 1900 and 1920?"
    text = "Orchid was founded in 1770. Amber was founded in 1908."
    passage = RUNNER.Passage(
        "P1",
        "D-new",
        0,
        0,
        len(text),
        text,
        hashlib.sha256(text.encode()).hexdigest(),
    )
    pool = RUNNER.CachedPassagePool(
        "en-regression",
        question,
        hashlib.sha256(question.encode()).hexdigest(),
        True,
        (),
        (),
        (),
        (),
        (RUNNER.OriginalRequirement("R1", "Find the institute."),),
        native_numeric_constraints=(
            RUNNER.NativeNumericConstraint(
                "founding",
                "between 1900 and 1920",
                "institute",
                "founded",
                1900,
                1920,
                "year",
            ),
        ),
    )
    document = RUNNER.CachedDocument("D-new", "D-new", 1.0, "P1", ("P1",), (passage,))
    facts = []
    for local_id, candidate, year in (("F1", "Orchid", 1770), ("F2", "Amber", 1908)):
        facts.append(
            {
                "fact_id": local_id,
                "claim": f"{candidate} was founded in {year}.",
                "exact_quote": f"{candidate} was founded in {year}.",
                "passage_handle": "P1",
                "requirement_ids": ["R1"],
                "candidate_handle": candidate,
                "candidate_disposition": "support",
                "numeric_interval": {
                    "subject": candidate,
                    "predicate": "founded",
                    "lower": year,
                    "upper": year,
                    "unit": "year",
                    "value": year,
                    "source_fact_id": local_id,
                    "constraint_id": "founding",
                },
            }
        )
    ids = ["A1S1D1F1", "A1S1D1F2"]
    judgments = [
        {"candidate_handle": candidate, "disposition": "support", "fact_ids": [fid]}
        for candidate, fid in zip(("Orchid", "Amber"), ids, strict=True)
    ]
    provider = _OrderedProvider(
        [
            {"facts": facts, "requirement_updates": []},
            {
                "status": "supported",
                "relevant_fact_ids": ids,
                "candidate_updates": [],
                "contradictions": [],
                "remaining_gap": "",
                "next_query": None,
                "closing_search_justification": None,
                "candidate_dispositions": judgments,
            },
            {
                "status": "supported",
                "accepted_fact_ids": ids,
                "candidate_updates": [],
                "candidate_rejections": [],
                "contradictions": [],
                "remaining_gap": None,
                "suggested_next_investigation": None,
                "candidate_dispositions": judgments,
            },
        ]
    )
    result = RUNNER.run_qid(
        pool,
        run_dir=tmp_path / "worker",
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
        provider_call=provider,
        cost_budget=CostBudget(0.10),
        limits=RUNNER.SubresearcherLimits(
            max_searches=1, documents_per_search=1, max_documents=1
        ),
        document_search=lambda *args, **kwargs: (document,),
        assignment_override=RUNNER.AssignmentPlan(
            "A1", ("R1",), "Find the institute.", "institute founding records"
        ),
        generate_answer=False,
    )
    assert len(provider.requests) == 3
    assert result.packet.accepted_fact_ids == (ids[1],)
    assert {f["fact_id"] for f in result.observations} == set(ids)
    ledger = RUNNER.merge_requirement_evidence(
        RequirementEvidence("R1", "Find the institute."),
        assignment_id="A1",
        packet=result.packet,
        canonical_facts=_canonical_facts(*ids),
    )
    assert ledger.support_fact_ids == (ids[1],)
    assert ledger.candidate_rejections


def test_initial_reader_only_answer_keeps_explicit_candidate_support(tmp_path):
    import hashlib

    import msgspec

    from mast_retrieval.llm_cache import LLMResponseCache
    from mast_retrieval.rag import CostBudget
    from test_budgeted_subresearcher_trial import _MemoryStore, _OrderedProvider

    question = "Which institute opened in 1908?"
    pool = RUNNER.CachedPassagePool(
        "en-initial",
        question,
        hashlib.sha256(question.encode()).hexdigest(),
        True,
        (),
        ("F1",),
        (),
        (
            RUNNER.OriginalFact(
                "F1",
                "Amber opened in 1908.",
                "Amber opened in 1908.",
                "P1",
                ("answer-target",),
            ),
        ),
        (RUNNER.OriginalRequirement("answer-target", "Identify the institute."),),
        requested_output={
            "output_type": "institution",
            "source_quote": "Which institute",
        },
    )
    plan = RUNNER.CoordinatorPlan(
        "finalize",
        (
            RUNNER.RequirementAssessmentPayload(
                "answer-target",
                "Identify the institute.",
                "supported",
                ("F1",),
                (),
                (RUNNER.CandidateDispositionPayload("Amber", "support", ("F1",)),),
            ),
        ),
        None,
        "The initial observation names the requested institute.",
    )
    encoded = RUNNER._encode_coordinator_plan(
        plan, RUNNER._coordinator_fact_handle_map(pool)
    )
    class ProposalProvider(_OrderedProvider):
        def __call__(self, body):
            name = body["response_format"]["json_schema"]["name"]
            if name == "coordinated_final_answer_v3":
                view = json.loads(body["messages"][1]["content"])
                self.payloads.insert(
                    0,
                    {
                        "answer": "Amber",
                        "cited_fact_ids": [],
                        "proposal_id": view["answer_proposals"][0]["proposal_id"],
                    },
                )
            return super().__call__(body)

    provider = ProposalProvider(
        [
            msgspec.to_builtins(encoded),
            {
                "value_support": "supported",
                "identity_support": "supported",
                "premise_fact_ids": ["F1"],
                "assumptions": [],
                "rationale": "Source premises establish the value and candidate.",
            },
        ]
    )

    def no_search(*args, **kwargs):
        raise AssertionError("A supported initial answer must not retrieve again")

    result = RUNNER.run_coordinated_qid(
        pool,
        run_dir=tmp_path / "initial",
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
        provider_call=provider,
        cost_budget=CostBudget(RUNNER._finalization_reserve() + 0.25),
        document_search=no_search,
    )
    assert len(provider.requests) == 3
    assert result.answer.answer == "Amber"
    assert result.answer.evidence_status == "supported"
    assert result.answer.cited_fact_ids == ("F1",)
    assert result.packets == ()


@pytest.mark.parametrize("disposition", [None, "reject", "other", "uncertain"])
def test_interruption_keeps_unassessed_observations_without_support(
    tmp_path, disposition
):
    from test_worker_interruption_regressions import (
        _extraction_payload,
        _FailAfterProvider,
        _run,
    )

    payload = _extraction_payload()
    fact = payload["facts"][0]
    fact.pop("candidate_handle", None)
    fact.pop("candidate_disposition", None)
    if disposition is not None:
        fact.update(candidate_handle="candidate-a", candidate_disposition=disposition)
    result = _run(tmp_path, _FailAfterProvider([payload], fail_on=2))
    assert result.stop_reason == "ProviderTransportError"
    assert result.packet.accepted_fact_ids == ()
    assert result.accepted_facts == ()
    assert len(result.observations) == 1
    assert result.packet.candidate_fact_ids == ("A1S1D1F1",)
    assert result.packet.status == "missing"


def test_explicit_abstention_allowed_with_incidental_support():
    payload = RUNNER.CoordinatedAnswerPayload(
        answer="Evidence is insufficient.",
        cited_fact_ids=(),
        answer_kind="insufficient_evidence",
    )
    result = RUNNER._validate_coordinated_answer_payload(
        payload,
        allowed_fact_ids={"F1"},
        ledger_support_ids={"F1"},
        citation_required=True,
        fact_candidate_handles={"F1": {"candidate-a"}},
    )
    assert result.answer_kind == "insufficient_evidence"


@pytest.mark.parametrize(
    "changes",
    [
        {"cited_fact_ids": ("F1",)},
        {"candidate_handles": ("candidate-a",)},
        {"answer_candidate_handle": "candidate-a"},
    ],
)
def test_abstention_cannot_smuggle_a_candidate_or_citation(changes):
    values = dict(
        answer="Evidence is insufficient.",
        cited_fact_ids=(),
        answer_kind="insufficient_evidence",
    )
    values.update(changes)
    with pytest.raises(ValueError, match="abstention"):
        RUNNER._validate_coordinated_answer_payload(
            RUNNER.CoordinatedAnswerPayload(**values),
            allowed_fact_ids={"F1"},
            ledger_support_ids={"F1"},
            citation_required=True,
            fact_candidate_handles={"F1": {"candidate-a"}},
        )


def test_abstention_finalizes_as_canonical_best_effort(tmp_path):
    from test_v9_recovery_finalization import (
        _MemoryStore,
        _RecoveryProvider,
        _response,
        _run,
    )

    class AbstainingProvider(_RecoveryProvider):
        def __call__(self, body):
            if (
                body["response_format"]["json_schema"]["name"]
                == "coordinated_final_answer_v3"
            ):
                return _response(
                    {
                        "answer": "An unsupported model-suggested entity.",
                        "cited_fact_ids": [],
                        "candidate_handles": [],
                        "answer_candidate_handle": None,
                        "answer_kind": "insufficient_evidence",
                    }
                ), 0.01
            return super().__call__(body)

    result = _run(
        tmp_path, AbstainingProvider(worker_failure="transport"), _MemoryStore()
    )
    assert result.stop_reason is None
    assert result.answer.evidence_status == "best_effort"
    assert result.answer.cited_fact_ids == ()
    assert result.answer.answer == "Insufficient evidence."
    assert result.requirement_ledger[0].support_fact_ids
