"""V21 host-owned answer proposals and total finalization regressions."""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from mast_retrieval.final_evidence import project_final_evidence
from mast_retrieval.subresearch import (
    ResearchAnswer,
    ResearchUsage,
    validate_research_answer,
)


def _complete_fact(row: dict[str, object]) -> dict[str, object]:
    """Add the canonical Task 1 metadata required by final eligibility."""
    return {
        "claim": row.get("claim", "A canonical source claim."),
        "requirement_ids": row.get("requirement_ids", ["answer-target"]),
        "relationship_ids": row.get("relationship_ids", []),
        "deterministic_rejection": row.get("deterministic_rejection", False),
        "assumptions": row.get("assumptions", []),
        "rationale": row.get("rationale", "The source supports this fact."),
        **row,
    }


def _facts() -> list[dict[str, object]]:
    return [
        {
            "fact_id": "F_TARGET",
            "claim": "The institution was founded in 1887.",
            "exact_quote": "The institution was founded in 1887.",
            "passage_id": "doc-institution:1",
            "source_docid": "doc-institution",
            "requirement_ids": ["answer-target"],
            "candidate_handle": "institution",
            "candidate_disposition": "support",
            "basis": "direct",
        },
        {
            "fact_id": "F_CITY",
            "claim": "Colorado Springs is in Colorado.",
            "exact_quote": "Colorado Springs is in Colorado.",
            "passage_id": "doc-city:1",
            "source_docid": "doc-city",
            "requirement_ids": ["city-context"],
            "candidate_handle": "Colorado Springs",
            "candidate_disposition": "support",
            "basis": "direct",
        },
        {
            "fact_id": "F_UNRELATED",
            "claim": "An unrelated source fact.",
            "exact_quote": "An unrelated source fact.",
            "passage_id": "doc-other:1",
            "source_docid": "doc-other",
            "requirement_ids": ["other-context"],
            "candidate_handle": "other",
            "candidate_disposition": "support",
            "basis": "direct",
        },
    ]


def _support(candidate: str, fact_id: str) -> dict[str, object]:
    return {
        "candidate_handle": candidate,
        "disposition": "support",
        "fact_ids": [fact_id],
        "relationship_ids": [],
        "basis": "direct",
        "assumptions": [],
        "rationale": f"The source explicitly supports {candidate}.",
        "revises_prior": False,
    }


def _ledger() -> list[dict[str, object]]:
    return [
        {
            "requirement_id": "answer-target",
            "need": "Identify the institution requested by the question.",
            "status": "supported",
            "support_fact_ids": ["F_TARGET"],
            "contradictions": [],
            "acceptance_condition": "The institution and requested value are explicit.",
            "candidate_rejections": [],
            "candidate_dispositions": [_support("institution", "F_TARGET")],
        },
        {
            "requirement_id": "city-context",
            "need": "Record the city mentioned by the source.",
            "status": "supported",
            "support_fact_ids": ["F_CITY"],
            "contradictions": [],
            "acceptance_condition": "The city is explicit.",
            "candidate_rejections": [],
            "candidate_dispositions": [_support("Colorado Springs", "F_CITY")],
        },
        {
            "requirement_id": "other-context",
            "need": "Retain contextual source observations.",
            "status": "supported",
            "support_fact_ids": ["F_UNRELATED"],
            "contradictions": [],
            "acceptance_condition": "The observation is source grounded.",
            "candidate_rejections": [],
            "candidate_dispositions": [_support("other", "F_UNRELATED")],
        },
    ]


def _view() -> dict[str, object]:
    return project_final_evidence(
        facts=[_complete_fact(row) for row in _facts()],
        accepted_facts=[],
        packets=[],
        requirement_ledger=_ledger(),
        candidate_registry=[
            {"candidate_id": "cand-institution", "label": "institution"},
            {"candidate_id": "cand-city", "label": "Colorado Springs"},
            {"candidate_id": "cand-other", "label": "other"},
        ],
        base_payload={"original_question": "Which institution was founded in 1887?"},
    )


def test_projection_advertises_only_answer_target_proposals() -> None:
    view = _view()

    assert [row["label"] for row in view["eligible_answer_candidates"]] == [
        "institution"
    ]
    proposals = view["answer_proposals"]
    assert len(proposals) == 1
    proposal = proposals[0]
    assert proposal["candidate_handle"] == "institution"
    assert proposal["value_witness_fact_ids"] == ["F_TARGET"]
    assert proposal["identity_premise_fact_ids"] == ["F_TARGET"]
    assert proposal["admissible_fact_ids"] == ["F_TARGET"]
    assert proposal["assumptions"] == []
    assert proposal["evidence_status"] == "supported"
    assert proposal["proposal_id"].startswith("proposal_")
    assert view["answer_proposal_ids"] == [proposal["proposal_id"]]


def test_contextual_facts_are_visible_but_explicitly_not_citable() -> None:
    view = _view()

    rows = {row["fact_id"]: row for row in view["contextual_facts"]}
    assert rows["F_CITY"]["citable"] is False
    assert "answer-target" in rows["F_CITY"]["exclusion_reason"]
    assert rows["F_UNRELATED"]["citable"] is False
    assert rows["F_UNRELATED"]["exclusion_reason"]


def test_research_answer_requires_typed_answer_kind() -> None:
    answer = validate_research_answer(
        {
            "answer": "1887",
            "answer_kind": "answer",
            "evidence_status": "supported",
            "cited_fact_ids": ["F_TARGET"],
            "unresolved": [],
            "usage": asdict(ResearchUsage()),
        },
        allowed_fact_ids={"F_TARGET"},
    )

    assert isinstance(answer, ResearchAnswer)
    assert answer.answer_kind == "answer"


@pytest.mark.parametrize(
    "kind", ["answer", "tentative_answer", "insufficient_evidence"]
)
def test_answer_kind_is_a_closed_contract(kind: str) -> None:
    payload = {
        "answer": "1887" if kind != "insufficient_evidence" else "",
        "answer_kind": kind,
        "evidence_status": (
            "supported"
            if kind == "answer"
            else "partial"
            if kind == "tentative_answer"
            else "best_effort"
        ),
        "cited_fact_ids": ["F_TARGET"] if kind != "insufficient_evidence" else [],
        "unresolved": [] if kind == "answer" else ["Identity remains conditional."],
        "usage": asdict(ResearchUsage()),
    }
    answer = validate_research_answer(payload, allowed_fact_ids={"F_TARGET"})
    assert answer.answer_kind == kind
    if kind == "insufficient_evidence":
        assert answer.cited_fact_ids == ()


def test_final_selection_uses_proposal_citations_on_host() -> None:
    from scripts import run_budgeted_subresearcher_trial as runner

    view = _view()
    proposal = view["answer_proposals"][0]
    selected = runner.resolve_answer_proposal(
        proposal_id=proposal["proposal_id"],
        answer="1887",
        final_view=view,
        copied_fact_ids=("F_CITY",),
    )

    assert selected.answer == "1887"
    assert selected.cited_fact_ids == ("F_TARGET",)
    assert selected.answer_candidate_handle == "institution"


def test_final_model_cannot_abstain_or_copy_ids_when_a_proposal_exists() -> None:
    from scripts import run_budgeted_subresearcher_trial as runner

    view = _view()
    payload = runner.CoordinatedAnswerPayload(
        answer="Insufficient evidence.",
        cited_fact_ids=("F_CITY",),
        answer_kind="insufficient_evidence",
    )
    with pytest.raises(ValueError, match="must select a proposal"):
        runner._validate_coordinated_answer_payload(
            payload,
            allowed_fact_ids={"F_TARGET", "F_CITY"},
            ledger_support_ids={"F_TARGET"},
            citation_required=True,
            answer_proposals=view["answer_proposals"],
        )


def test_failure_recovery_returns_insufficient_evidence_without_terminal_text() -> None:
    from scripts import run_budgeted_subresearcher_trial as runner

    result = runner.total_finalize_from_checkpoint(
        selected_proposal=None,
        final_view=_view(),
        answer_wording=None,
        research_stop_reason="ProviderTransportError",
        finalization_status="failed",
        audit_status="unavailable",
    )

    assert result.answer_kind == "insufficient_evidence"
    assert result.cited_fact_ids == ()
    assert result.answer_candidate_handle is None
    assert "_terminal_text" not in result.answer
    assert "no final answer was generated" not in result.answer.lower()


def test_rejected_target_disposition_is_context_only() -> None:
    facts = [_complete_fact(row) for row in _facts()]
    facts.append(
        _complete_fact(
            {
                "fact_id": "F_REJECT",
                "claim": "The institution was not founded in 1887.",
                "exact_quote": "It was not founded in 1887.",
                "passage_id": "doc-reject:1",
                "source_docid": "doc-reject",
                "requirement_ids": ["answer-target"],
                "candidate_handle": "institution",
                "candidate_disposition": "reject",
                "deterministic_rejection": True,
                "basis": "direct",
            }
        )
    )
    ledger = _ledger()
    ledger[0]["candidate_dispositions"] = [
        _support("institution", "F_TARGET"),
        {
            "candidate_handle": "institution",
            "disposition": "reject",
            "fact_ids": ["F_REJECT"],
            "relationship_ids": [],
            "basis": "direct",
            "assumptions": [],
            "rationale": "The source rejects the candidate.",
            "revises_prior": False,
        },
    ]
    view = project_final_evidence(
        facts=facts,
        accepted_facts=[],
        packets=[],
        requirement_ledger=ledger,
        base_payload={"original_question": "Which institution was founded in 1887?"},
    )

    proposal = view["answer_proposals"][0]
    rejected = {row["fact_id"]: row for row in view["contextual_facts"]}["F_REJECT"]
    assert proposal["admissible_fact_ids"] == ["F_TARGET"]
    assert proposal["identity_premise_fact_ids"] == ["F_TARGET"]
    assert rejected["citable"] is False
    assert "eligible" in rejected["exclusion_reason"]


def test_final_view_retains_substantive_revision_history() -> None:
    ledger = _ledger()
    ledger[0]["assessment_history"] = [
        {
            **_support("institution", "F_TARGET"),
            "rationale": (
                "An earlier source assessment linked the institution conditionally."
            ),
            "revises_prior": True,
        }
    ]
    ledger[0]["interpretation_history"] = [
        {
            "revision_id": "interpretation-2",
            "interpretation": "The native wording asks for the founding year.",
            "rationale": "The question names one institution and one date.",
            "assumptions": ["The institution reference is stable."],
        }
    ]
    view = project_final_evidence(
        facts=[_complete_fact(row) for row in _facts()],
        accepted_facts=[],
        packets=[],
        requirement_ledger=ledger,
        base_payload={"original_question": "Which institution was founded in 1887?"},
    )
    target = next(
        row for row in view["requirement_evidence_ledger"]
        if row["requirement_id"] == "answer-target"
    )
    assert target["assessment_history"][0]["rationale"].startswith("An earlier")
    assert target["assessment_history"][0]["revises_prior"] is True
    assert target["interpretation_history"][0]["interpretation"].endswith("year.")


def test_incomplete_canonical_fact_cannot_be_proposal_or_citation() -> None:
    facts = _facts()
    view = project_final_evidence(
        facts=facts,
        accepted_facts=[],
        packets=[],
        requirement_ledger=_ledger(),
        base_payload={"original_question": "Which institution was founded in 1887?"},
    )

    assert view["answer_proposals"] == []
    rows = {row["fact_id"]: row for row in view["contextual_facts"]}
    assert rows["F_TARGET"]["citable"] is False


def test_checkpoint_requires_selected_wording_and_same_evidence_digest() -> None:
    from scripts import run_budgeted_subresearcher_trial as runner

    view = _view()
    proposal = view["answer_proposals"][0]
    checkpoint = runner.ProposalCheckpoint(
        proposal_id=proposal["proposal_id"],
        answer_wording="1887",
        evidence_state_sha256=runner.evidence_state_digest(view),
    )
    recovered = runner.total_finalize_from_checkpoint(
        selected_proposal=checkpoint,
        final_view=view,
        answer_wording=None,
        research_stop_reason="ProviderTransportError",
        finalization_status="failed",
        audit_status="unavailable",
    )
    assert recovered.answer == "1887"
    assert recovered.answer_kind == "tentative_answer"
    assert recovered.cited_fact_ids == ("F_TARGET",)

    changed = dict(view)
    changed["answer_proposals"] = [dict(proposal, assumptions=["changed"])]
    mismatched = runner.total_finalize_from_checkpoint(
        selected_proposal=checkpoint,
        final_view=changed,
        answer_wording=None,
        research_stop_reason="ProviderTransportError",
        finalization_status="failed",
        audit_status="unavailable",
    )
    assert mismatched.answer_kind == "insufficient_evidence"
    assert mismatched.cited_fact_ids == ()
    assert mismatched.answer_candidate_handle is None


def test_checkpoint_without_usable_wording_abstains() -> None:
    from scripts import run_budgeted_subresearcher_trial as runner

    view = _view()
    proposal = view["answer_proposals"][0]
    checkpoint = runner.ProposalCheckpoint(
        proposal_id=proposal["proposal_id"],
        answer_wording="",
        evidence_state_sha256=runner.evidence_state_digest(view),
    )
    result = runner.total_finalize_from_checkpoint(
        selected_proposal=checkpoint,
        final_view=view,
        answer_wording=None,
        research_stop_reason="ResearchBudgetExhausted",
        finalization_status="failed",
        audit_status="unavailable",
    )
    assert result.answer_kind == "insufficient_evidence"
    assert result.cited_fact_ids == ()
    assert result.answer_candidate_handle is None


def test_checkpoint_with_unwitnessed_wording_abstains() -> None:
    from scripts import run_budgeted_subresearcher_trial as runner

    view = _view()
    proposal = view["answer_proposals"][0]
    checkpoint = runner.ProposalCheckpoint(
        proposal_id=proposal["proposal_id"],
        answer_wording="Invented Study Title",
        evidence_state_sha256=runner.evidence_state_digest(view),
    )
    result = runner.total_finalize_from_checkpoint(
        selected_proposal=checkpoint,
        final_view=view,
        answer_wording=None,
        research_stop_reason="ProviderTransportError",
        finalization_status="failed",
        audit_status="unavailable",
    )
    assert result.answer_kind == "insufficient_evidence"
    assert result.cited_fact_ids == ()
    assert result.answer_candidate_handle is None


def test_checkpoint_does_not_treat_identity_premise_as_value_witness() -> None:
    from scripts import run_budgeted_subresearcher_trial as runner

    view = _view()
    proposal = dict(view["answer_proposals"][0])
    proposal.update(
        {
            "admissible_fact_ids": ["F_TARGET", "F_CITY"],
            "value_witness_fact_ids": ["F_TARGET"],
            "identity_premise_fact_ids": ["F_CITY"],
        }
    )
    view["answer_proposals"] = [proposal]
    checkpoint = runner.ProposalCheckpoint(
        proposal_id=proposal["proposal_id"],
        answer_wording="Colorado Springs",
        evidence_state_sha256=runner.evidence_state_digest(view),
    )
    result = runner.total_finalize_from_checkpoint(
        selected_proposal=checkpoint,
        final_view=view,
        answer_wording=None,
        research_stop_reason="ProviderTransportError",
        finalization_status="failed",
        audit_status="unavailable",
    )
    assert result.answer_kind == "insufficient_evidence"
    assert result.cited_fact_ids == ()


def test_legacy_checkpoint_without_grounding_marker_fails_closed() -> None:
    from scripts import run_budgeted_subresearcher_trial as runner

    view = _view()
    proposal = view["answer_proposals"][0]
    result = runner.total_finalize_from_checkpoint(
        selected_proposal={
            "proposal_id": proposal["proposal_id"],
            "answer_wording": "Invented Study Title",
            "evidence_state_sha256": runner.evidence_state_digest(view),
        },
        final_view=view,
        answer_wording=None,
        research_stop_reason="ProviderTransportError",
        finalization_status="failed",
        audit_status="completed",
    )
    assert result.answer_kind == "insufficient_evidence"
    assert result.cited_fact_ids == ()


def test_russian_conditional_identity_remains_tentative() -> None:
    from scripts import run_budgeted_subresearcher_trial as runner

    ledger = _ledger()
    ledger[0]["candidate_dispositions"] = [
        {
            **_support("institution", "F_TARGET"),
            "assumptions": ["Идентичность учреждения остается условной."],
        }
    ]
    view = project_final_evidence(
        facts=[_complete_fact(row) for row in _facts()],
        accepted_facts=[],
        packets=[],
        requirement_ledger=ledger,
        base_payload={
            "original_question": "Какое учреждение было основано в 1887 году?"
        },
    )
    proposal = view["answer_proposals"][0]
    checkpoint = runner.ProposalCheckpoint(
        proposal_id=proposal["proposal_id"],
        answer_wording="Учреждение было основано в 1887 году.",
        evidence_state_sha256=runner.evidence_state_digest(view),
        grounding_verified=True,
    )
    result = runner.total_finalize_from_checkpoint(
        selected_proposal=checkpoint,
        final_view=view,
        answer_wording=None,
        research_stop_reason=None,
        finalization_status="completed",
        audit_status="completed",
    )
    assert result.answer_kind == "tentative_answer"
    assert result.cited_fact_ids == ("F_TARGET",)


@pytest.mark.parametrize(
    "answer_kind,evidence_status,cited,unresolved",
    [
        ("answer", "best_effort", [], ["identity is unresolved"]),
        ("tentative_answer", "best_effort", ["F_TARGET"], ["identity is conditional"]),
        ("tentative_answer", "partial", [], ["identity is conditional"]),
    ],
)
def test_answer_kind_requires_matching_evidence_contract(
    answer_kind: str,
    evidence_status: str,
    cited: list[str],
    unresolved: list[str],
) -> None:
    with pytest.raises(ValueError):
        validate_research_answer(
            {
                "answer": "1887",
                "answer_kind": answer_kind,
                "evidence_status": evidence_status,
                "cited_fact_ids": cited,
                "unresolved": unresolved,
                "usage": asdict(ResearchUsage()),
            },
            allowed_fact_ids={"F_TARGET"},
        )


def _production_pool(runner):
    from dataclasses import replace

    from test_budgeted_subresearcher_trial import _runtime_pool

    question = "Which institution was founded in 1887?"
    return replace(
        _runtime_pool(),
        qid="v21-production",
        question=question,
        question_sha256=runner._sha256_text(question),
        original_fact_ids=("F_TARGET",),
        original_facts=(
            runner.OriginalFact(
                fact_id="F_TARGET",
                claim="The institution was founded in 1887.",
                exact_quote="The institution was founded in 1887.",
                passage_id="P1",
                requirement_ids=("answer-target",),
                candidate_handle="institution",
                candidate_disposition="support",
                basis="direct",
            ),
        ),
        original_requirements=(
            runner.OriginalRequirement(
                "answer-target",
                "Identify the institution and requested founding year.",
                status="supported",
                support_fact_ids=("F_TARGET",),
                acceptance_condition="The source identifies the institution and year.",
                provisional=False,
                candidate_dispositions=(
                    runner.CandidateDisposition(
                        candidate_handle="institution",
                        disposition="support",
                        fact_ids=("F_TARGET",),
                        basis="direct",
                    ),
                ),
            ),
        ),
    )


def _provider_reply(runner, payload):
    return (
        {
            "model": runner.MODEL_ID,
            "provider": "OpenAI",
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "cost": 0.0001},
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(payload)},
                }
            ],
        },
        0.001,
    )


class _ProductionProvider:
    def __init__(self, runner, *, mode: str = "success") -> None:
        self.runner = runner
        self.mode = mode
        self.calls: list[str] = []

    def __call__(self, body):
        import json

        stage = body["response_format"]["json_schema"]["name"]
        self.calls.append(stage)
        if stage == "coordinator_plan_v2":
            if self.mode == "research_exhausted":
                raise self.runner.ResearchBudgetExhausted(
                    "synthetic research exhaustion",
                    spent_usd=0.0,
                    reserved_cost_usd=0.0,
                )
            return _provider_reply(
                self.runner,
                {
                    "decision": "finalize",
                    "requirements": [
                        {
                            "requirement_id": "answer-target",
                            "status": "supported",
                            "support_fact_ids": ["F_TARGET"],
                            "candidate_dispositions": [
                                {
                                    "candidate_handle": "institution",
                                    "disposition": "support",
                                    "fact_ids": ["F_TARGET"],
                                    "basis": "direct",
                                }
                            ],
                        }
                    ],
                    "assignment": None,
                    "rationale": "The canonical source directly identifies the target.",
                },
            )
        if stage == "coordinated_final_answer_v3":
            if self.mode in {"provider_failure", "research_exhausted"}:
                raise self.runner.ProviderTransportError("synthetic final failure")
            if self.mode == "malformed_final":
                return _provider_reply(
                    self.runner,
                    {
                        "answer": "1887",
                        "answer_kind": "answer",
                        "proposal_id": "proposal_unknown",
                    },
                )
            prompt = json.loads(body["messages"][1]["content"])
            proposal_id = prompt["answer_proposals"][0]["proposal_id"]
            wording = (
                "Invented Study Title"
                if self.mode == "invented_audit_failure"
                else "1887"
            )
            return _provider_reply(
                self.runner,
                {
                    "answer": wording,
                    "answer_kind": "answer",
                    "proposal_id": proposal_id,
                    "cited_fact_ids": ["F_TARGET"],
                    "candidate_handles": ["institution"],
                    "answer_candidate_handle": "institution",
                },
            )
        if stage == "answer_grounding_audit_v1":
            if self.mode in {"audit_failure", "invented_audit_failure"}:
                raise self.runner.ProviderTransportError("synthetic audit failure")
            return _provider_reply(
                self.runner,
                {
                    "value_support": (
                        "unsupported"
                        if self.mode == "audit_reject"
                        else "supported"
                    ),
                    "identity_support": "supported",
                    "premise_fact_ids": ["F_TARGET"],
                    "assumptions": [],
                    "rationale": "The direct quote supports the value and identity.",
                },
            )
        raise AssertionError(stage)


def _run_production(tmp_path, mode="success", monkeypatch=None):
    from scripts import run_budgeted_subresearcher_trial as runner

    from mast_retrieval.llm_cache import LLMResponseCache
    from mast_retrieval.rag import CostBudget
    from test_budgeted_subresearcher_trial import _MemoryStore

    provider = _ProductionProvider(runner, mode=mode)
    if monkeypatch is not None and mode in {"digest_mismatch", "same_digest_recovery"}:

        def recover_or_mutate(proposal, **kwargs):
            if mode == "digest_mismatch":
                kwargs["final_view"]["answer_proposals"][0]["assumptions"] = [
                    "tampered"
                ]
            raise runner.ProviderTransportError("synthetic audit failure")

        monkeypatch.setattr(runner, "_audit_final_answer", recover_or_mutate)
    return runner.run_coordinated_qid(
        _production_pool(runner),
        run_dir=tmp_path,
        cache=LLMResponseCache(_MemoryStore(), namespace="v21-production"),
        provider_call=provider,
        cost_budget=CostBudget(runner._finalization_reserve() + 0.5),
    )


def test_production_same_digest_audit_recovery_keeps_selected_wording(
    tmp_path, monkeypatch
):
    result = _run_production(tmp_path, "same_digest_recovery", monkeypatch)
    assert result.answer.answer == "Tentative answer: 1887"
    assert result.answer.answer_kind == "tentative_answer"
    assert result.answer.cited_fact_ids == ("F_TARGET",)
    assert result.audit_status == "unavailable"
    assert result.grounding_status == "tentative"


def test_production_witnessed_wording_audit_outage_recovers(tmp_path):
    result = _run_production(tmp_path, "audit_failure")
    assert result.answer.answer == "Tentative answer: 1887"
    assert result.answer.answer_kind == "tentative_answer"
    assert result.answer.cited_fact_ids == ("F_TARGET",)
    assert result.audit_status == "unavailable"
    assert result.grounding_status == "tentative"


def test_production_invented_wording_audit_outage_abstains(tmp_path):
    result = _run_production(tmp_path, "invented_audit_failure")
    assert result.answer.answer_kind == "insufficient_evidence"
    assert result.answer.cited_fact_ids == ()
    assert result.audit_status == "unavailable"
    assert result.grounding_status == "rejected"


def test_production_digest_mismatch_abstains(tmp_path, monkeypatch):
    result = _run_production(tmp_path, "digest_mismatch", monkeypatch)
    assert result.answer.answer_kind == "insufficient_evidence"
    assert result.answer.cited_fact_ids == ()
    assert result.grounding_status == "insufficient"


@pytest.mark.parametrize(
    "mode", ["provider_failure", "malformed_final", "research_exhausted"]
)
def test_production_finalization_failures_abstain_without_checkpoint(tmp_path, mode):
    result = _run_production(tmp_path, mode)
    assert result.answer.answer_kind == "insufficient_evidence"
    assert result.answer.cited_fact_ids == ()
    assert result.answer.answer == "Insufficient evidence."
    assert result.grounding_status == "insufficient"


def test_production_audit_rejection_sets_operational_status(tmp_path):
    result = _run_production(tmp_path, "audit_reject")
    assert result.answer.answer_kind == "insufficient_evidence"
    assert result.answer.cited_fact_ids == ()
    assert result.audit_status == "completed"
    assert result.grounding_status == "rejected"
