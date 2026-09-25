import json
from dataclasses import replace

import pytest

from test_requirement_contract_regressions import RUNNER, _pool


def test_worker_read_and_reflection_keep_native_question_separate_from_evidence():
    pool = _pool()
    assignment = RUNNER.AssignmentPlan(
        "A1", ("R1",), "Find candidate identity", "candidate identity evidence"
    )
    p = pool.passages[0]
    doc = RUNNER.CachedDocument(
        p.docid, p.docid, 1.0, p.passage_id, (p.passage_id,), (p,)
    )
    read, _ = RUNNER._document_prompt(
        pool=pool, assignment=assignment, query=assignment.initial_query, document=doc
    )
    reflection = RUNNER._reflection_prompt(
        pool=pool,
        assignment=assignment,
        query=assignment.initial_query,
        attempted_queries=[assignment.initial_query],
        selected_documents=[doc],
        prior_facts=[],
        new_facts=[],
        remaining_searches=2,
        remaining_documents=10,
    )
    packet = RUNNER._packet_prompt(
        pool=pool,
        assignment=assignment,
        queries=[],
        documents=[],
        facts=[],
        reflections=[],
    )
    for prompt in (read, reflection, packet):
        context = json.loads(prompt)["question_context"]
        assert context["original_question"] == pool.question
        assert context["question_sha256"] == pool.question_sha256
        assert (
            context["role"]
            == "native_text_is_authoritative_readings_are_revisable_not_evidence"
        )


def test_missing_evidence_is_not_a_supported_source_conflict():
    reflection = RUNNER.WorkerReflection(
        "partial",
        ("F1",),
        (),
        ("No single candidate is established.",),
        "Need identity evidence.",
        None,
        None,
    )
    with pytest.raises(ValueError, match="source conflict|fact citations"):
        RUNNER._validate_reflection_payload(
            reflection,
            allowed_fact_ids={"F1"},
            attempted_queries=[],
            original_question="Who?",
        )
    repaired = RUNNER._repair_worker_reflection(reflection, allowed_fact_ids={"F1"})
    assert repaired.contradictions == ()
    assert repaired.status == "partial"
    assert repaired.remaining_gap


def test_two_known_facts_can_preserve_a_real_source_conflict():
    conflict = RUNNER.SourceConflict(
        "F1", "F2", "Two sources give incompatible dates for the same event."
    )
    reflection = RUNNER.WorkerReflection(
        "partial",
        ("F1", "F2"),
        (),
        (conflict.description,),
        "Resolve the dates.",
        None,
        None,
        (conflict,),
    )
    assert (
        RUNNER._validate_reflection_payload(
            reflection,
            allowed_fact_ids={"F1", "F2"},
            attempted_queries=[],
            original_question="When?",
        )
        == reflection
    )
    assert RUNNER._repair_worker_reflection(
        reflection, allowed_fact_ids={"F1", "F2"}
    ).source_conflicts == (conflict,)
    with pytest.raises(ValueError, match="source conflict|fact citations"):
        RUNNER._validate_reflection_payload(
            reflection,
            allowed_fact_ids={"F1"},
            attempted_queries=[],
            original_question="When?",
        )


def test_packet_cannot_invent_a_sticky_contradiction_from_a_gap():
    packet = RUNNER.PacketSynthesis(
        "partial", ("F1",), (), (), ("Need more facts.",), "Need identity.", None
    )
    with pytest.raises(ValueError, match="source conflict"):
        RUNNER._validate_packet_synthesis(
            packet, relevant_fact_ids={"F1"}, allowed_contradictions=set()
        )
    repaired = RUNNER._repair_packet_synthesis(
        packet, relevant_fact_ids={"F1"}, allowed_contradictions=set()
    )
    assert repaired.contradictions == ()
    assert repaired.remaining_gap


def test_native_fallback_uses_question_anchor_not_generic_task_label():
    pool = _pool()
    question = "इस व्यक्ति का जन्म 1951 से पहले हुआ था। व्यक्ति का नाम बताइए।"
    pool = replace(
        pool,
        question=question,
        question_sha256=RUNNER._sha256_text(question),
        requested_output={
            "output_type": "person_name",
            "source_quote": "व्यक्ति का नाम बताइए",
        },
    )
    row = RUNNER.RequirementEvidence(
        "answer-target", "वर्णित व्यक्ति का नाम बताइए", "missing"
    )
    queries = RUNNER._anchored_fallback_queries(row, pool)
    assert queries and "1951" in queries[0]
    assert "source evidence" not in queries[0]
    assert queries[0] in question


def test_generic_question_without_concrete_anchor_is_not_blindly_dispatched():
    pool = _pool()
    pool = replace(
        pool,
        question="Who is described here?",
        requested_output={"output_type": "person_name", "source_quote": "Who"},
    )
    row = RUNNER.RequirementEvidence(
        "answer-target", "Name the described person", "missing"
    )
    plan = RUNNER._fallback_coordinator_plan(
        (row,),
        pool=pool,
        attempted_queries=set(),
        used_assignment_ids=set(),
        researched_requirement_ids=set(),
        can_delegate=True,
    )
    assert plan.decision == "finalize"
