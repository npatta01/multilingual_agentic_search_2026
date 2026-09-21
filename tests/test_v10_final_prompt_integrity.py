"""Bounded final prompts must retain a self-consistent evidence view."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from mast_retrieval.subresearch import CandidateDisposition, RequirementEvidence
from test_budgeted_subresearcher_trial import RUNNER as COORDINATED_RUNNER
from test_requirement_contract_regressions import RUNNER, _pool
from test_v9_recovery_finalization import (
    _MemoryStore,
    _RecoveryProvider,
    _response,
    _run,
)


def _target_pool(facts):
    return replace(
        _pool(),
        original_fact_ids=tuple(fact.fact_id for fact in facts),
        original_facts=tuple(facts),
        original_requirements=(
            RUNNER.OriginalRequirement(
                requirement_id="answer-target",
                need="Identify the requested target.",
                status="supported",
                support_fact_ids=tuple(fact.fact_id for fact in facts),
                acceptance_condition="A source names the requested target.",
            ),
        ),
    )


def _fact(fact_id: str, claim_size: int):
    return RUNNER.OriginalFact(
        fact_id=fact_id,
        claim="Short model claim",
        exact_quote="source quote " + ("x" * claim_size),
        passage_id="P1",
        requirement_ids=("answer-target",),
    )


def _assert_visible_support_is_closed(view: dict[str, object]) -> None:
    visible = {
        row["fact_id"]
        for key in ("validated_original_facts", "accepted_new_fact_details")
        for row in view[key]
    }
    for row in view["requirement_evidence_ledger"]:
        assert set(row["support_fact_ids"]) <= visible


def test_overflow_drops_target_fact_and_downgrades_prompt_ledger_atomically(
    monkeypatch,
):
    monkeypatch.setattr(RUNNER, "MAX_FINAL_PROMPT_BYTES", 64_000)
    facts = (_fact("T1", 70_000),)
    pool = _target_pool(facts)
    ledger = (
        RequirementEvidence(
            requirement_id="answer-target",
            need="Identify the requested target.",
            status="supported",
            support_fact_ids=("T1",),
            acceptance_condition="A source names the requested target.",
        ),
    )

    prompt = RUNNER._coordinated_final_prompt(
        pool=pool, packets=(), accepted_facts=(), requirement_ledger=ledger
    )
    view = json.loads(prompt)
    row = view["requirement_evidence_ledger"][0]

    assert len(prompt.encode()) <= RUNNER.MAX_FINAL_PROMPT_BYTES
    assert view["omitted_fact_count"] == 1
    assert view["validated_original_facts"] == []
    assert row["support_fact_ids"] == []
    assert row["omitted_support_fact_count"] == 1
    assert row["status"] == "missing"
    assert ledger[0].support_fact_ids == ("T1",)
    _assert_visible_support_is_closed(view)


def test_prompt_ledger_preserves_conflicts_when_one_support_fact_is_omitted(
    monkeypatch,
):
    monkeypatch.setattr(RUNNER, "MAX_FINAL_PROMPT_BYTES", 64_000)
    facts = (_fact("T1", 38_000), _fact("T2", 38_000))
    pool = _target_pool(facts)
    ledger = (
        RequirementEvidence(
            requirement_id="answer-target",
            need="Identify the requested target.",
            status="supported",
            support_fact_ids=("T1", "T2"),
            contradictions=("Sources disagree about the target.",),
            candidate_dispositions=(
                CandidateDisposition("candidate-a", "support", ("T1",), ()),
                CandidateDisposition("candidate-b", "support", ("T2",), ()),
            ),
            acceptance_condition="A source names the requested target.",
        ),
    )

    prompt = RUNNER._coordinated_final_prompt(
        pool=pool, packets=(), accepted_facts=(), requirement_ledger=ledger
    )
    view = json.loads(prompt)
    row = view["requirement_evidence_ledger"][0]

    assert len(prompt.encode()) <= RUNNER.MAX_FINAL_PROMPT_BYTES
    assert view["omitted_fact_count"] == 2
    assert row["status"] == "contradicted"
    assert row["support_fact_ids"] == []
    assert row["omitted_support_fact_count"] == 2
    assert row["contradictions"] == ["Sources disagree about the target."]
    assert ledger[0].status == "supported"
    assert ledger[0].support_fact_ids == ("T1", "T2")
    _assert_visible_support_is_closed(view)


def test_coordinated_result_reports_prompt_ledger_downgrade(
    monkeypatch, tmp_path: Path
):
    original_prompt = COORDINATED_RUNNER._coordinated_final_prompt

    def compacted_prompt(**kwargs):
        view = json.loads(original_prompt(**kwargs))
        for row in view["requirement_evidence_ledger"]:
            row["status"] = "missing"
            row["support_fact_ids"] = []
            row["omitted_support_fact_count"] = 1
        return json.dumps(view)

    class NoCitationProvider(_RecoveryProvider):
        def __call__(self, body):
            if (
                body["response_format"]["json_schema"]["name"]
                == "coordinated_final_answer_v3"
            ):
                return _response(
                    {
                        "answer": "The available evidence is insufficient.",
                        "cited_fact_ids": [],
                        "answer_kind": "insufficient_evidence",
                    }
                ), 0.01
            return super().__call__(body)

    monkeypatch.setattr(
        COORDINATED_RUNNER, "_coordinated_final_prompt", compacted_prompt
    )
    progress: dict[str, object] = {}
    result = _run(
        tmp_path,
        NoCitationProvider(worker_failure="transport"),
        _MemoryStore(),
        progress=progress,
    )

    assert result.stop_reason is None
    assert result.answer.evidence_status == "best_effort"
    assert result.answer.cited_fact_ids == ()
    assert result.requirement_ledger[0].support_fact_ids
