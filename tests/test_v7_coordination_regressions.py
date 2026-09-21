from dataclasses import replace

import pytest

from test_requirement_contract_regressions import RUNNER, _pool


def test_exhausted_fallback_does_not_invent_another_query():
    pool = _pool()
    ledger = RUNNER._initial_requirement_ledger(pool)
    plan = RUNNER._fallback_coordinator_plan(
        ledger,
        pool=pool,
        attempted_queries={"Find the candidate. evidence"},
        used_assignment_ids={"fallback-R1"},
        researched_requirement_ids={"R1"},
        can_delegate=True,
    )
    assert plan.decision == "finalize"


def test_lead_can_relink_a_validated_fact_without_changing_source():
    pool = _pool()
    pool = replace(
        pool,
        original_requirements=(
            *pool.original_requirements,
            RUNNER.OriginalRequirement("R2", "Identify the recipient."),
        ),
    )
    ledger = RUNNER._initial_requirement_ledger(pool)
    rows = (
        RUNNER.RequirementAssessmentPayload(
            "R1",
            "Find the candidate.",
            "partial",
            ("F1",),
            (),
            (
                RUNNER.CandidateDispositionPayload(
                    "candidate-a", "support", ("F1",), ()
                ),
            ),
        ),
        RUNNER.RequirementAssessmentPayload(
            "R2",
            "Identify the recipient.",
            "supported",
            ("F1",),
            (),
            (
                RUNNER.CandidateDispositionPayload(
                    "candidate-a", "support", ("F1",), ()
                ),
            ),
        ),
    )
    result = RUNNER._validate_requirement_assessments(
        rows, current_ledger=ledger, pool=pool
    )
    assert result[1].support_fact_ids == ("F1",)
    assert pool.original_facts[0].requirement_ids == ("R1",)


def test_oversized_focused_query_is_rejected():
    with pytest.raises(ValueError, match="24"):
        RUNNER._validate_focused_query(
            " ".join(["anchor"] * 25), original_question="Which recipient?"
        )


def test_invalid_assignment_does_not_discard_valid_finalize_assessment():
    pool = _pool()
    ledger = RUNNER._initial_requirement_ledger(pool)
    rows = (
        RUNNER.RequirementAssessmentPayload(
            "R1",
            "Find the candidate.",
            "supported",
            ("F1",),
            (),
            (
                RUNNER.CandidateDispositionPayload(
                    "candidate-a", "support", ("F1",), ()
                ),
            ),
        ),
    )
    malformed = RUNNER.CoordinatorPlan(
        "finalize",
        rows,
        RUNNER.AssignmentPlan("A1", ("R1",), "Find recipient", "some query words"),
        "Enough evidence.",
    )
    result = RUNNER._fallback_coordinator_plan_after_invalid(
        malformed,
        current_ledger=ledger,
        pool=pool,
        attempted_queries=set(),
        used_assignment_ids=set(),
        researched_requirement_ids=set(),
        can_delegate=True,
    )
    assert result.decision == "finalize"
    assert result.requirements[0].status == "supported"


@pytest.mark.parametrize(
    "relationship_ids, preserves",
    [(('same-person',), True), (('unknown-relationship',), False)],
)
def test_invalid_assignment_preserves_only_canonical_relationship_assessment(
    relationship_ids, preserves
):
    pool = replace(
        _pool(),
        original_facts=(
            replace(_pool().original_facts[0], relationship_ids=("same-person",)),
        ),
    )
    ledger = RUNNER._initial_requirement_ledger(pool)
    rows = (
        RUNNER.RequirementAssessmentPayload(
            "R1",
            "Find the candidate.",
            "partial",
            ("F1",),
            (),
            (
                RUNNER.CandidateDispositionPayload(
                    "candidate-a", "support", ("F1",), relationship_ids
                ),
            ),
        ),
    )
    malformed = RUNNER.CoordinatorPlan(
        "finalize",
        rows,
        RUNNER.AssignmentPlan("A1", ("unknown-parent",), "Invalid", "bad query"),
        "Preserve the valid assessment despite the invalid assignment.",
    )
    result = RUNNER._fallback_coordinator_plan_after_invalid(
        malformed,
        current_ledger=ledger,
        pool=pool,
        attempted_queries=set(),
        used_assignment_ids=set(),
        researched_requirement_ids=set(),
        can_delegate=True,
    )
    if preserves:
        assert result.decision == "finalize"
        assert result.requirements[0].candidate_dispositions[0].relationship_ids == (
            "same-person",
        )
    else:
        assert result.requirements[0].candidate_dispositions == ()


def test_plateau_preserves_untried_need_but_blocks_repeated_need():
    pool = _pool()
    ledger = (
        *RUNNER._initial_requirement_ledger(pool),
        RUNNER.RequirementEvidence("R2", "Find another clue.", "missing"),
    )
    assert RUNNER._eligible_requirements(ledger, {"R1"}, zero_yield_stop=True) == {"R2"}
    assert (
        RUNNER._eligible_requirements(ledger, {"R1", "R2"}, zero_yield_stop=True)
        == set()
    )
    assert RUNNER._eligible_requirements(
        ledger, {"R1", "R2"}, zero_yield_stop=False
    ) == {"R1", "R2"}


def test_partial_document_view_can_supply_unseen_passage(monkeypatch):
    pool = _pool()
    p1 = replace(pool.passages[0], text="First evidence", passage_id="P1")
    p2 = replace(p1, text="Second evidence", passage_id="P2")
    document = RUNNER.CachedDocument("D1", "D1", 1.0, "P1", ("P1", "P2"), (p1, p2))
    assignment = RUNNER.AssignmentPlan(
        "A1", ("R1",), "Find the candidate.", "candidate source evidence"
    )
    monkeypatch.setattr(RUNNER, "MAX_DOCUMENT_CHARACTERS", 16)
    _, first = RUNNER._document_prompt(
        pool=pool,
        assignment=assignment,
        query=assignment.initial_query,
        document=document,
    )
    _, second = RUNNER._document_prompt(
        pool=pool,
        assignment=assignment,
        query=assignment.initial_query,
        document=document,
        supplied_passage_ids={p.passage_id for p in first.values()},
    )
    assert {p.passage_id for p in first.values()} == {"P1"}
    assert {p.passage_id for p in second.values()} == {"P2"}


def test_repeated_fact_ids_do_not_manufacture_source_novelty():
    pool = _pool()
    first = {
        "fact_id": "worker1:F1",
        "source_locator": "D1",
        "exact_quote": "Same source quote",
    }
    repeated = {**first, "fact_id": "worker2:F9", "exact_quote": "Same  source quote"}
    assert RUNNER._evidence_identity(first, pool) == RUNNER._evidence_identity(
        repeated, pool
    )


def test_research_budget_cannot_spend_final_reserve():
    reserve = RUNNER._finalization_reserve()
    budget = RUNNER.CostBudget(reserve + 0.2)
    research = RUNNER._ResearchBudget(budget, reserve)
    with pytest.raises(RUNNER.ResearchBudgetExhausted):
        research.ensure_call_allowed(0.2 + reserve / 2)
    budget.ensure_call_allowed(reserve)
    assert budget.spent_usd == 0


def test_final_prompt_bound_and_reserve_cover_escaped_input(monkeypatch):
    import json

    monkeypatch.setattr(RUNNER, "MAX_FINAL_PROMPT_BYTES", 64_000)
    pool = _pool()
    facts = [
        {
            "fact_id": f"stress-F{i}",
            "claim": 'long\\quoted"claim' * 400,
            "exact_quote": 'long\\quoted"source' * 400,
            "source_locator": "D1",
        }
        for i in range(50)
    ]
    prompt = RUNNER._coordinated_final_prompt(
        pool=pool,
        packets=(),
        accepted_facts=facts,
        requirement_ledger=RUNNER._initial_requirement_ledger(pool),
    )
    assert len(prompt.encode()) <= RUNNER.MAX_FINAL_PROMPT_BYTES
    assert json.loads(prompt)["omitted_fact_count"] > 0
    body = RUNNER._build_structured_request(
        response_name="coordinated_final_answer_v3",
        response_type=RUNNER.CoordinatedAnswerPayload,
        system_prompt=RUNNER._COORDINATED_FINAL_SYSTEM,
        user_prompt=prompt,
        max_tokens=4000,
        reasoning_effort="medium",
    )
    assert RUNNER._maximum_request_cost_usd(body) < RUNNER._finalization_reserve()


def test_research_exhaustion_still_runs_reserved_final_synthesis(tmp_path):
    from mast_retrieval.llm_cache import LLMResponseCache
    from test_budgeted_subresearcher_trial import _MemoryStore, _OrderedProvider

    pool = _pool()
    pool = replace(
        pool,
        original_facts=(
            replace(
                pool.original_facts[0],
                candidate_handle="candidate-a",
                candidate_disposition="support",
            ),
        ),
        original_requirements=(
            replace(
                pool.original_requirements[0],
                status="partial",
                support_fact_ids=("F1",),
                candidate_dispositions=(
                    RUNNER.CandidateDisposition("candidate-a", "support", ("F1",), ()),
                ),
            ),
        ),
    )
    provider = _OrderedProvider(
        [
            {
                "answer": "Candidate A.",
                "cited_fact_ids": ["F1"],
                "candidate_handles": ["candidate-a"],
                "answer_candidate_handle": "candidate-a",
                "basis": "inferred",
                "derivation": "The fixture premises jointly identify the candidate.",
            },
            {
                "value_support": "supported",
                "identity_support": "supported",
                "premise_fact_ids": ["F1"],
                "assumptions": [],
                "rationale": "Source premises establish the value and candidate.",
            },
        ]
    )
    budget = RUNNER.CostBudget(RUNNER._finalization_reserve() + 0.000001)
    progress = {}
    result = RUNNER.run_coordinated_qid(
        pool,
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
        provider_call=provider,
        cost_budget=budget,
        progress=progress,
    )
    assert result.stop_reason is None
    assert result.answer.answer == "Candidate A."
    assert progress["research_stop_reason"] == "ResearchBudgetExhausted"
    assert len(provider.requests) == 2
    assert (
        provider.requests[0]["response_format"]["json_schema"]["name"]
        == "coordinated_final_answer_v3"
    )
    assert budget.spent_usd < budget.cap_usd


def test_rejected_extraction_requests_repair_and_retains_valid_facts():
    good = RUNNER.FactPayload("F1", "Candidate is named.", "Candidate A", "P1", ("R1",))
    bad = RUNNER.FactPayload("F2", "Invented.", "Not in source", "P1", ("R1",))
    payload = RUNNER.ExtractionPayload((good, bad), ())
    kwargs = {"requirement_ids": {"R1"}, "passages": {"P1": "Candidate A"}}
    with pytest.raises(ValueError, match="unsupported quote"):
        RUNNER._validate_extraction_payload(payload, **kwargs)
    repaired = RUNNER._repair_extraction_payload(payload, **kwargs)
    assert repaired.facts == (good,)
    RUNNER._validate_extraction_payload(repaired, **kwargs)


def test_whitespace_matched_quote_is_materialized_from_source_span():
    pool = _pool()
    passage = replace(pool.passages[0], text="Candidate\n\tA was named.")
    document = RUNNER.CachedDocument("D1", "D1", 1.0, "P1", ("P1",), (passage,))
    assignment = RUNNER.AssignmentPlan(
        "A1", ("R1",), "Find candidate.", "candidate source evidence"
    )
    facts = RUNNER._namespace_extracted_facts(
        assignment=assignment,
        search_number=1,
        document_number=1,
        document=document,
        handles={"P1": passage},
        validated={
            "facts": [
                {
                    "fact_id": "F1",
                    "claim": "Candidate named.",
                    "exact_quote": "Candidate A",
                    "passage_handle": "P1",
                    "requirement_ids": ["R1"],
                }
            ]
        },
    )
    fact = facts[0]
    assert fact["exact_quote"] == "Candidate\n\tA"
    assert (
        passage.text[fact["quote_start_char"] : fact["quote_end_char"]]
        == fact["exact_quote"]
    )


def test_fallback_query_collision_does_not_skip_later_untried_need():
    pool = _pool()
    pool = replace(
        pool,
        original_requirements=(
            *pool.original_requirements,
            RUNNER.OriginalRequirement("R2", "Find another candidate."),
        ),
    )
    ledger = RUNNER._initial_requirement_ledger(pool)
    attempted = {RUNNER._fallback_query(ledger[0].need, pool.question)}
    plan = RUNNER._fallback_coordinator_plan(
        ledger,
        pool=pool,
        attempted_queries=attempted,
        used_assignment_ids=set(),
        researched_requirement_ids=set(),
        can_delegate=True,
    )
    assert plan.assignment.parent_need_ids == ("R2",)


def test_next_worker_reads_unseen_portion_of_same_document(tmp_path, monkeypatch):
    from mast_retrieval.llm_cache import LLMResponseCache
    from test_budgeted_subresearcher_trial import _MemoryStore, _OrderedProvider

    pool = replace(_pool(), original_documents=())
    p1 = replace(pool.passages[0], passage_id="P1", text="First")
    p2 = replace(p1, passage_id="P2", text="Second")
    document = RUNNER.CachedDocument("D1", "D1", 1.0, "P1", ("P1", "P2"), (p1, p2))
    monkeypatch.setattr(RUNNER, "MAX_DOCUMENT_CHARACTERS", 6)
    coverage, exhausted = {}, set()
    empty = {"facts": [], "requirement_updates": []}
    reflection = {
        "status": "missing",
        "relevant_fact_ids": [],
        "candidate_updates": [],
        "contradictions": [],
        "remaining_gap": "Still missing.",
        "next_query": None,
        "closing_search_justification": None,
    }
    requests = []
    for index in (1, 2):
        provider = _OrderedProvider([empty, reflection])
        assignment = RUNNER.AssignmentPlan(
            f"A{index}", ("R1",), "Find candidate.", f"candidate source {index}"
        )

        def search(_pool, _query, *, seen_docids, limit):
            assert "D1" not in seen_docids
            return (document,)

        RUNNER.run_qid(
            pool,
            run_dir=tmp_path / f"worker{index}",
            cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
            provider_call=provider,
            cost_budget=RUNNER.CostBudget(0.1),
            assignment_override=assignment,
            document_search=search,
            generate_answer=False,
            passage_coverage=coverage,
            exhausted_docids=exhausted,
        )
        requests.append(provider.requests[0]["messages"][-1]["content"])
        if index == 1:
            assert exhausted == set()
    assert coverage == {"D1": {"P1", "P2"}}
    assert exhausted == {"D1"}
    assert "First" in requests[0] and "Second" not in requests[0]
    assert "Second" in requests[1] and "First" not in requests[1]


def test_unscoped_worker_packet_hash_matches_returned_packet():
    from test_requirement_contract_regressions import CANARY, _packet

    pool = _pool()
    assignment = CANARY.budgeted.AssignmentPlan(
        "A1", ("R1",), "Find candidate.", "candidate source evidence"
    )

    def worker(scoped_pool, **kwargs):
        scoped_assignment = kwargs["assignment_override"]
        packet = replace(_packet(), assignment_id=scoped_assignment.assignment_id)
        return CANARY.budgeted.TrialResult(
            scoped_pool.qid,
            scoped_assignment,
            packet,
            None,
            RUNNER.ResearchUsage(),
            None,
            CANARY.budgeted._packet_evidence_hash(packet),
        )

    result = CANARY._scoped_run_qid(worker)(pool, assignment_override=assignment)
    assert result.packet.assignment_id == "A1"
    assert result.packet_evidence_sha256 == CANARY.budgeted._packet_evidence_hash(
        result.packet
    )
