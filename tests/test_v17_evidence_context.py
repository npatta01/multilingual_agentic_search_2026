"""Worker evidence scopes keep inherited premises separate from new observations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import msgspec
import pytest

from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget
from mast_retrieval.subresearch import (
    CandidateDisposition,
    EvidencePacket,
    RequirementEvidence,
    ResearchUsage,
    SubresearcherLimits,
    validate_evidence_packet,
)
from test_budgeted_subresearcher_trial import RUNNER, _MemoryStore, _runtime_pool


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


def _usage() -> dict[str, object]:
    return {
        "searches": 0,
        "documents": 0,
        "provider_calls": 0,
        "cache_hits": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_ms": 0,
        "cost_usd": 0.0,
    }


def _packet_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "assignment_id": "A1",
        "need": "Identify the requested candidate.",
        "status": "missing",
        "attempted_queries": [],
        "documents": [],
        "accepted_fact_ids": [],
        "candidate_fact_ids": [],
        "candidate_updates": [],
        "candidate_rejections": [],
        "contradictions": [],
        "remaining_gap": "No new observation supports this assignment.",
        "suggested_next_investigation": None,
        "suggested_strategy_justified": False,
        "candidate_dispositions": [],
        "usage": _usage(),
    }
    payload.update(overrides)
    return payload


def _inherited_disposition(
    *, fact_id: str = "OLD1"
) -> RUNNER.CandidateDispositionPayload:
    return RUNNER.CandidateDispositionPayload(
        candidate_handle="candidate-a",
        disposition="support",
        fact_ids=(fact_id,),
        relationship_ids=(),
        basis="inferred",
        assumptions=("The inherited record is the requested candidate.",),
        rationale="The inherited evidence identifies the candidate conditionally.",
    )


def test_packet_validator_allows_known_premises_but_accepts_only_new_facts() -> None:
    payload = _packet_payload(
        candidate_dispositions=[msgspec.to_builtins(_inherited_disposition())],
        accepted_fact_ids=[],
    )

    packet = validate_evidence_packet(
        payload,
        allowed_fact_ids={"OLD1", "NEW1"},
        known_fact_ids={"OLD1", "NEW1"},
        new_fact_ids={"NEW1"},
        limits=SubresearcherLimits(),
    )

    assert packet.candidate_dispositions[0].fact_ids == ("OLD1",)
    assert packet.accepted_fact_ids == ()


def test_packet_validator_rejects_inherited_fact_as_new_candidate() -> None:
    with pytest.raises(ValueError, match="unknown fact ID|known observations"):
        validate_evidence_packet(
            _packet_payload(
                accepted_fact_ids=["OLD1"],
                candidate_fact_ids=["OLD1"],
                candidate_dispositions=[msgspec.to_builtins(_inherited_disposition())],
                status="partial",
                remaining_gap="The new assignment has no new observation.",
            ),
            allowed_fact_ids={"OLD1", "NEW1"},
            known_fact_ids={"OLD1", "NEW1"},
            new_fact_ids={"NEW1"},
            limits=SubresearcherLimits(),
        )


def test_packet_validator_rejects_unknown_disposition_fact_even_with_scope() -> None:
    with pytest.raises(ValueError, match="candidate disposition cites"):
        validate_evidence_packet(
            _packet_payload(
                candidate_dispositions=[
                    msgspec.to_builtins(_inherited_disposition(fact_id="NOPE"))
                ]
            ),
            allowed_fact_ids={"OLD1", "NEW1"},
            known_fact_ids={"OLD1", "NEW1"},
            new_fact_ids={"NEW1"},
            limits=SubresearcherLimits(),
        )


def test_new_acceptance_may_use_inherited_premise_without_promoting_it() -> None:
    disposition = RUNNER.CandidateDispositionPayload(
        candidate_handle="candidate-a",
        disposition="support",
        fact_ids=("OLD1", "NEW1"),
        relationship_ids=(),
        basis="inferred",
        assumptions=("The inherited identity premise still holds.",),
        rationale="The new observation supplies the assigned award detail.",
    )
    payload = _packet_payload(
        status="partial",
        accepted_fact_ids=["NEW1"],
        candidate_fact_ids=["NEW1"],
        candidate_dispositions=[msgspec.to_builtins(disposition)],
        remaining_gap="The inherited identity premise remains conditional.",
    )

    packet = validate_evidence_packet(
        payload,
        allowed_fact_ids={"OLD1", "NEW1"},
        known_fact_ids={"OLD1", "NEW1"},
        new_fact_ids={"NEW1"},
        limits=SubresearcherLimits(),
    )

    assert packet.accepted_fact_ids == ("NEW1",)
    assert packet.candidate_fact_ids == ("NEW1",)
    assert packet.candidate_dispositions[0].fact_ids == ("OLD1", "NEW1")


def test_rejection_for_one_candidate_does_not_block_other_candidate_support() -> None:
    packet = EvidencePacket(
        assignment_id="A1",
        need="Identify the requested candidate.",
        status="partial",
        attempted_queries=(),
        documents=(),
        accepted_fact_ids=("NEW1",),
        candidate_updates=(),
        candidate_rejections=(),
        contradictions=(),
        remaining_gap="Candidate identity remains under review.",
        suggested_next_investigation=None,
        suggested_strategy_justified=False,
        usage=ResearchUsage(),
        candidate_dispositions=(
            CandidateDisposition("candidate-a", "reject", ("NEW1",)),
            CandidateDisposition("candidate-b", "support", ("NEW1",)),
        ),
        candidate_fact_ids=("NEW1",),
    )

    merged = RUNNER.merge_requirement_evidence(
        RequirementEvidence("R1", "Identify the requested candidate."),
        assignment_id="A1",
        packet=packet,
        canonical_facts=_canonical_facts("NEW1"),
    )

    assert merged.support_fact_ids == ("NEW1",)


def test_runner_packet_repair_preserves_inherited_disposition_with_zero_new_facts() -> (
    None
):
    synthesis = RUNNER.PacketSynthesis(
        status="missing",
        accepted_fact_ids=(),
        candidate_updates=(),
        candidate_rejections=(),
        contradictions=(),
        remaining_gap="No new observation supports this assignment.",
        suggested_next_investigation=None,
        candidate_dispositions=(_inherited_disposition(),),
        candidate_fact_ids=(),
    )

    repaired = RUNNER._repair_packet_synthesis(
        synthesis,
        relevant_fact_ids=set(),
        known_fact_ids={"OLD1"},
        new_fact_ids=set(),
    )

    assert repaired.accepted_fact_ids == ()
    assert repaired.candidate_fact_ids == ()
    assert repaired.candidate_dispositions == synthesis.candidate_dispositions
    RUNNER._validate_packet_synthesis(
        repaired,
        relevant_fact_ids=set(),
        known_fact_ids={"OLD1"},
        new_fact_ids=set(),
    )


class _Provider:
    def __init__(self, payloads: list[dict[str, object]]) -> None:
        self.payloads = list(payloads)
        self.calls = 0

    def __call__(self, body: object) -> tuple[dict[str, object], float]:
        del body
        self.calls += 1
        payload = self.payloads.pop(0)
        return (
            {
                "model": RUNNER.MODEL_ID,
                "provider": "OpenAI",
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "cost": 0.001,
                },
                "choices": [{"message": {"content": json.dumps(payload)}}],
            },
            0.001,
        )


def test_zero_new_worker_round_trips_inherited_reflection_without_packet_call(
    tmp_path: Path,
) -> None:
    pool = _runtime_pool()
    provider = _Provider(
        [
            {
                "facts": [],
                "requirement_updates": [],
            },
            {
                "status": "missing",
                "relevant_fact_ids": ["D0F1"],
                "candidate_updates": [],
                "contradictions": [],
                "remaining_gap": "No new award evidence was found.",
                "next_query": None,
                "closing_search_justification": None,
                "candidate_dispositions": [
                    msgspec.to_builtins(_inherited_disposition(fact_id="D0F1")),
                ],
            },
        ]
    )

    def search(
        _pool: object,
        _query: str,
        *,
        seen_docids: set[str],
        limit: int,
    ) -> tuple[object, ...]:
        assert limit == 1
        if "D1" in seen_docids:
            return ()
        text = "Alpha proof supports candidate A."
        passage = RUNNER.Passage(
            passage_id="P1",
            docid="D1",
            ordinal=0,
            start_char=0,
            end_char=len(text),
            text=text,
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
        return (RUNNER.CachedDocument("D1", "D1", 1.0, "P1", ("P1",), (passage,)),)

    result = RUNNER.run_qid(
        pool,
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="v17-zero-new"),
        provider_call=provider,
        cost_budget=CostBudget(0.05),
        limits=SubresearcherLimits(1, 1, 1),
        document_search=search,
        assignment_override=RUNNER.AssignmentPlan(
            "A1", ("R1",), "Find the funding award.", "alpha award evidence"
        ),
        generate_answer=False,
    )

    assert result.stop_reason is None
    assert provider.calls == 2
    assert result.packet.accepted_fact_ids == ()
    assert result.packet.candidate_fact_ids == ()
    assert result.packet.candidate_dispositions[0].fact_ids == ("D0F1",)
    assert result.packet.status == "missing"


@pytest.mark.parametrize("inject_failure", [False, True])
def test_coordinator_finalizes_after_zero_new_worker_with_inherited_premise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inject_failure: bool
) -> None:
    pool = _runtime_pool()
    provider = _Provider(
        [
            {
                "decision": "delegate",
                "requirements": [
                    {
                        "requirement_id": "R1",
                        "status": "missing",
                        "candidate_dispositions": [],
                    }
                ],
                "assignment": {
                    "assignment_id": "A1",
                    "parent_need_ids": ["R1"],
                    "need": "Find the funding award.",
                    "initial_query": "alpha award evidence",
                },
                "rationale": "Search the unresolved requirement.",
                "corrections": [],
            },
            {"facts": [], "requirement_updates": []},
            {
                "status": "missing",
                "relevant_fact_ids": ["D0F1"],
                "candidate_updates": [],
                "contradictions": [],
                "remaining_gap": "No new award evidence was found.",
                "next_query": None,
                "closing_search_justification": None,
                "candidate_dispositions": [
                    msgspec.to_builtins(_inherited_disposition(fact_id="D0F1")),
                ],
            },
            {
                "decision": "finalize",
                "requirements": [
                    {
                        "requirement_id": "R1",
                        "status": "missing",
                        "candidate_dispositions": [],
                    }
                ],
                "assignment": None,
                "rationale": "No new worker evidence was recovered.",
                "corrections": [],
            },
            {
                "answer": "Evidence is insufficient.",
                "cited_fact_ids": [],
                "candidate_handles": [],
                "answer_candidate_handle": None,
                "answer_kind": "insufficient_evidence",
            },
        ]
    )

    def search(
        _pool: object,
        _query: str,
        *,
        seen_docids: set[str],
        limit: int,
    ) -> tuple[object, ...]:
        assert limit == 1
        if "D1" in seen_docids:
            return ()
        text = "Alpha proof supports candidate A."
        passage = RUNNER.Passage(
            passage_id="P1",
            docid="D1",
            ordinal=0,
            start_char=0,
            end_char=len(text),
            text=text,
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
        return (RUNNER.CachedDocument("D1", "D1", 1.0, "P1", ("P1",), (passage,)),)

    def fail_only_worker_handoff(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise ValueError("synthetic coordinator worker handoff defect")

    if inject_failure:
        monkeypatch.setattr(
            RUNNER, "_validate_packet_synthesis", fail_only_worker_handoff
        )

    result = RUNNER.run_coordinated_qid(
        pool,
        run_dir=tmp_path / "coordinated-run",
        cache=LLMResponseCache(_MemoryStore(), namespace="v17-coordinated"),
        provider_call=provider,
        cost_budget=CostBudget(RUNNER._finalization_reserve() + 1.0),
        document_search=search,
        local_limits=SubresearcherLimits(1, 1, 1),
        global_limits=RUNNER.GlobalResearchLimits(2, 2, 1, 1),
    )

    assert result.stop_reason is None
    assert result.answer.evidence_status == "best_effort"
    assert result.answer.cited_fact_ids == ()
    assert len(result.packets) == 1
    assert result.packets[0].candidate_dispositions[0].fact_ids == ("D0F1",)
    assert provider.calls == 5
    if not inject_failure:
        return
    interruption = json.loads(
        (
            tmp_path
            / "coordinated-run"
            / "step-01"
            / "worker"
            / "research-interruption.json"
        ).read_text()
    )
    assert interruption["error_type"] == "WorkerEvidenceHandoffError"


def test_typed_packet_handoff_failure_retains_valid_new_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = _runtime_pool()
    provider = _Provider(
        [
            {
                "facts": [
                    {
                        "fact_id": "F1",
                        "claim": "Alpha proof supports candidate A.",
                        "exact_quote": "Alpha proof",
                        "passage_handle": "P1",
                        "requirement_ids": ["R1"],
                        "candidate_handle": "candidate-a",
                        "candidate_disposition": "support",
                    }
                ],
                "requirement_updates": [],
            },
            {
                "status": "partial",
                "relevant_fact_ids": ["A1S1D1F1"],
                "candidate_updates": [],
                "contradictions": [],
                "remaining_gap": "The award detail remains incomplete.",
                "next_query": None,
                "closing_search_justification": None,
                "candidate_dispositions": [
                    {
                        "candidate_handle": "candidate-a",
                        "disposition": "support",
                        "fact_ids": ["A1S1D1F1"],
                        "relationship_ids": [],
                    }
                ],
            },
            {
                "status": "partial",
                "accepted_fact_ids": ["A1S1D1F1"],
                "candidate_fact_ids": ["A1S1D1F1"],
                "candidate_dispositions": [
                    {
                        "candidate_handle": "candidate-a",
                        "disposition": "support",
                        "fact_ids": ["A1S1D1F1"],
                        "relationship_ids": [],
                    }
                ],
                "candidate_updates": [],
                "candidate_rejections": [],
                "contradictions": [],
                "remaining_gap": "The award detail remains incomplete.",
                "suggested_next_investigation": None,
            },
            {
                "status": "partial",
                "accepted_fact_ids": ["A1S1D1F1"],
                "candidate_fact_ids": ["A1S1D1F1"],
                "candidate_dispositions": [
                    {
                        "candidate_handle": "candidate-a",
                        "disposition": "support",
                        "fact_ids": ["A1S1D1F1"],
                        "relationship_ids": [],
                    }
                ],
                "candidate_updates": [],
                "candidate_rejections": [],
                "contradictions": [],
                "remaining_gap": "The award detail remains incomplete.",
                "suggested_next_investigation": None,
            },
        ]
    )

    def search(
        _pool: object,
        _query: str,
        *,
        seen_docids: set[str],
        limit: int,
    ) -> tuple[object, ...]:
        assert limit == 1
        if "D1" in seen_docids:
            return ()
        text = "Alpha proof supports candidate A."
        passage = RUNNER.Passage(
            passage_id="P1",
            docid="D1",
            ordinal=0,
            start_char=0,
            end_char=len(text),
            text=text,
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
        return (RUNNER.CachedDocument("D1", "D1", 1.0, "P1", ("P1",), (passage,)),)

    original_packet_validator = RUNNER._validate_packet_synthesis
    packet_validation_calls = 0

    def fail_packet_validation(*args: object, **kwargs: object) -> None:
        nonlocal packet_validation_calls
        packet_validation_calls += 1
        if packet_validation_calls == 1:
            original_packet_validator(*args, **kwargs)
            return
        raise ValueError("synthetic internal packet handoff defect")

    monkeypatch.setattr(RUNNER, "_validate_packet_synthesis", fail_packet_validation)
    result = RUNNER.run_qid(
        pool,
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="v17-handoff"),
        provider_call=provider,
        cost_budget=CostBudget(1.0),
        limits=SubresearcherLimits(1, 1, 1),
        document_search=search,
        assignment_override=RUNNER.AssignmentPlan(
            "A1", ("R1",), "Find the funding award.", "alpha award evidence"
        ),
        generate_answer=False,
    )

    assert result.stop_reason == "LocalProtocolFailure"
    assert result.packet.accepted_fact_ids == ("A1S1D1F1",)
    assert result.accepted_facts[0]["fact_id"] == "A1S1D1F1"
    interruption = json.loads(
        (tmp_path / "run" / "research-interruption.json").read_text()
    )
    assert interruption["error_type"] == "WorkerEvidenceHandoffError"
