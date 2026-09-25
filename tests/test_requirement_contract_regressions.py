from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import msgspec

from mast_retrieval.subresearch import (
    CandidateDisposition,
    EvidencePacket,
    RequirementEvidence,
    ResearchUsage,
    merge_requirement_evidence,
)
from mast_retrieval.types import Passage


def _load_script(name: str, relative_path: str):
    path = Path(__file__).parents[1] / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


RUNNER = _load_script(
    "requirement_contract_budgeted_runner",
    "scripts/run_budgeted_subresearcher_trial.py",
)
CANARY = _load_script(
    "requirement_contract_multilingual_canary",
    "scripts/run_multilingual_team_canary.py",
)


def _canonical_facts(*fact_ids: str) -> dict[str, dict[str, object]]:
    return {
        fact_id: {
            "fact_id": fact_id,
            "claim": f"Claim {fact_id}",
            "exact_quote": f"Quote {fact_id}",
            "passage_id": f"passage-{fact_id}",
            "requirement_ids": ("R1",),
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


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _packet(*, status: str = "supported") -> EvidencePacket:
    return EvidencePacket(
        assignment_id="A1",
        need="Find the candidate.",
        status=status,
        attempted_queries=(),
        documents=(),
        accepted_fact_ids=("F1",),
        candidate_updates=(),
        candidate_rejections=(),
        contradictions=(),
        remaining_gap=None if status == "supported" else "Still unresolved.",
        suggested_next_investigation=None,
        suggested_strategy_justified=False,
        usage=ResearchUsage(),
        candidate_dispositions=(
            CandidateDisposition("candidate-a", "support", ("F1",), ()),
        )
        if status == "supported"
        else (),
    )


def _pool(*, acceptance_condition: str = "A quote names the candidate."):
    question = "Which person received the award?"
    passage = Passage(
        passage_id="P1",
        docid="D1",
        ordinal=0,
        start_char=0,
        end_char=len("Candidate A"),
        text="Candidate A",
        text_sha256=_sha("Candidate A"),
    )
    requirement = RUNNER.OriginalRequirement(
        requirement_id="R1",
        need="Find the candidate.",
        acceptance_condition=acceptance_condition,
    )
    fact = RUNNER.OriginalFact(
        fact_id="F1",
        claim="Candidate A is named.",
        exact_quote="Candidate A",
        passage_id="P1",
        requirement_ids=("R1",),
    )
    return RUNNER.CachedPassagePool(
        qid="en-1",
        question=question,
        question_sha256=_sha(question),
        original_query_verified=True,
        passages=(passage,),
        original_fact_ids=("F1",),
        original_documents=("D1",),
        original_facts=(fact,),
        original_requirements=(requirement,),
    )


def test_worker_packet_does_not_promote_focused_parent_to_supported() -> None:
    current = RequirementEvidence(
        requirement_id="R1",
        need="Find the candidate.",
        acceptance_condition="A quote names the candidate.",
        status="partial",
        support_fact_ids=("F0",),
        candidate_dispositions=(
            CandidateDisposition("candidate-a", "support", ("F0",), ()),
        ),
    )

    updated = merge_requirement_evidence(
        current,
        assignment_id="A1",
        packet=_packet(),
        canonical_facts=_canonical_facts("F0", "F1"),
    )

    assert updated.need == current.need
    assert updated.acceptance_condition == current.acceptance_condition
    assert updated.status == "partial"
    assert updated.support_fact_ids == ("F0", "F1")


def test_coordinator_assessment_normalizes_need_by_id_and_preserves_acceptance(
) -> None:
    pool = _pool()
    ledger = RUNNER._initial_requirement_ledger(pool)
    rewritten = RUNNER.RequirementAssessmentPayload(
        requirement_id="R1",
        need="A rewritten obligation.",
        status="partial",
        support_fact_ids=("F1",),
        contradictions=(),
        candidate_dispositions=(
            RUNNER.CandidateDispositionPayload("candidate-a", "support", ("F1",), ()),
        ),
    )
    normalized = RUNNER._validate_requirement_assessments(
        (rewritten,), current_ledger=ledger, pool=pool
    )
    assert normalized[0].need == "Find the candidate."
    assert normalized[0].support_fact_ids == ("F1",)
    updated = RUNNER._assessed_requirement_ledger(
        normalized, current_ledger=ledger
    )
    assert updated[0].need == "Find the candidate."
    assert updated[0].acceptance_condition == "A quote names the candidate."
    round_tripped = RUNNER._requirements_from_ledger(updated)
    assert round_tripped[0].need == "Find the candidate."
    assert (
        round_tripped[0].acceptance_condition
        == "A quote names the candidate."
    )


def test_assignment_can_focus_wording_but_must_carry_parent_acceptance() -> None:
    pool = _pool()
    focused = RUNNER.AssignmentPlan(
        assignment_id="A1",
        parent_need_ids=("R1",),
        need="Locate a primary source naming the person.",
        initial_query="primary source award recipient",
    )
    assert RUNNER._validate_assignment(focused, pool) == focused


def test_lead_materialization_keeps_need_and_acceptance_separate() -> None:
    payload = CANARY.LeadBootstrapPayload(
        requirements=(
            CANARY.LeadRequirementPayload(
                "R1",
                "Find the candidate.",
                "candidate",
                "clear",
            ),
        ),
        rationale="The need is atomic.",
        requested_output=CANARY.RequestedOutputPayload("person", "candidate"),
    )

    materialized = CANARY._materialize_lead_requirements(payload)

    clue = next(row for row in materialized if row.requirement_id == "R1")
    assert clue.need == "Find the candidate."
    assert "native interpretation" in clue.acceptance_condition
    assert "candidate" in clue.acceptance_condition


def test_worker_boundary_allows_question_in_assignment_id_and_preserves_contract(
) -> None:
    pool = _pool()
    assignment = RUNNER.AssignmentPlan(
        assignment_id="A1",
        parent_need_ids=("R1",),
        need="Find the candidate.",
        initial_query="primary source award recipient",
    )
    observed: list[object] = []

    def original(scoped: object, **_kwargs: object) -> str:
        observed.append(scoped)
        return "ok"

    wrapped = CANARY._scoped_run_qid(original)
    assert wrapped(pool, assignment_override=assignment) == "ok"
    scoped = observed[0]
    assert scoped.original_requirements[0].need == "Find the candidate."
    assert (
        scoped.original_requirements[0].acceptance_condition
        == "A quote names the candidate."
    )

    leaked = msgspec.structs.replace(assignment, assignment_id=f"A1:{pool.question}")
    assert wrapped(pool, assignment_override=leaked) == "ok"


def test_all_worker_prompts_include_the_immutable_parent_contract() -> None:
    pool = _pool()
    assignment = RUNNER.AssignmentPlan(
        assignment_id="A1",
        parent_need_ids=("R1",),
        need="Locate a primary source naming the person.",
        initial_query="primary source award recipient",
    )
    document = RUNNER.CachedDocument(
        docid="D1",
        source_locator="D1",
        score=1.0,
        best_passage_id="P1",
        passage_ids=("P1",),
        passages=pool.passages,
    )
    packet = _packet(status="missing")

    prompts = (
        RUNNER._document_prompt(
            pool=pool,
            assignment=assignment,
            query=assignment.initial_query,
            document=document,
        )[0],
        RUNNER._reflection_prompt(
            pool=pool,
            assignment=assignment,
            query=assignment.initial_query,
            attempted_queries=(assignment.initial_query,),
            selected_documents=(document,),
            prior_facts=(),
            new_facts=(),
            remaining_searches=2,
            remaining_documents=14,
        ),
        RUNNER._packet_prompt(
            pool=pool,
            assignment=assignment,
            queries=(assignment.initial_query,),
            documents=(document,),
            facts=(),
            reflections=(),
        ),
        RUNNER._final_prompt(
            pool=pool,
            assignment=assignment,
            packet=packet,
            accepted_facts=(),
        ),
    )

    for prompt in prompts:
        parent = json.loads(prompt)["parent_requirement"]
        assert parent["requirement_id"] == "R1"
        assert parent["need"] == "Find the candidate."
        assert parent["acceptance_condition"] == "A quote names the candidate."
        assert parent["need"] != assignment.need


def test_coordinator_instructions_restore_canonical_requirements_by_id() -> None:
    assert "You may clarify a requirement" not in RUNNER._COORDINATOR_SYSTEM
    assert "wire does not emit" in RUNNER._COORDINATOR_SYSTEM
    assert "host restores the" in RUNNER._COORDINATOR_SYSTEM
    assert "canonical need by requirement ID" in RUNNER._COORDINATOR_SYSTEM
    assert "audited correction operation" in RUNNER._COORDINATOR_SYSTEM
    assert "revisable interpretation" in RUNNER._COORDINATOR_SYSTEM
    assert "acceptance condition is immutable" not in RUNNER._COORDINATOR_SYSTEM
