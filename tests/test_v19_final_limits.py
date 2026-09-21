"""Live finalization uses provider capacity; byte bounds remain opt-in."""

from __future__ import annotations

import json

from mast_retrieval.answer_grounding import (
    AUDIT_MAX_TOKENS,
    build_audit_context,
)
from mast_retrieval.final_evidence import project_final_evidence
from test_budgeted_subresearcher_trial import RUNNER
from test_v15_answer_grounding import proposal, view
from test_v18_final_evidence import _facts, _ledger, _packets, _registry


def test_uncapped_projection_keeps_large_evidence_and_judgments() -> None:
    facts = _facts()
    facts[0]["exact_quote"] += " x" * 40_000
    result = project_final_evidence(
        facts=facts,
        accepted_facts=[],
        packets=_packets(),
        requirement_ledger=_ledger(),
        candidate_registry=_registry(),
        base_payload={"original_question": "Who was born in Northport?"},
    )

    visible = {
        row["fact_id"]
        for key in ("validated_original_facts", "accepted_new_fact_details")
        for row in result[key]
    }
    assert visible == {row["fact_id"] for row in facts}
    assert result["omitted_fact_count"] == 0
    assert result["capacity_abstention"] is None
    assert len(json.dumps(result, ensure_ascii=False).encode()) > 64_000


def test_uncapped_audit_keeps_large_candidate_evidence() -> None:
    source = view()
    source["validated_original_facts"].append(
        {
            "fact_id": "F3",
            "candidate_handle": "person-a",
            "exact_quote": "Large source observation " + "x" * 40_000,
            "assumptions": ["The source subject remains unresolved."],
        }
    )

    context = build_audit_context(proposal(), source)

    assert {row["fact_id"] for row in context["source_evidence"]} == {
        "F1",
        "F2",
        "F3",
    }
    assert context["omitted_evidence_ids"] == []
    assert len(json.dumps(context, ensure_ascii=False).encode()) > 32_000


def test_structured_retry_never_exceeds_model_completion_ceiling() -> None:
    body = RUNNER._build_structured_request(
        response_name="coordinated_final_answer_v3",
        response_type=RUNNER.CoordinatedAnswerPayload,
        system_prompt=RUNNER._COORDINATED_FINAL_SYSTEM,
        user_prompt="question",
        max_tokens=RUNNER.FINAL_MAX_TOKENS,
    )
    assert RUNNER._retry_body(body)["max_tokens"] == 128_000
    assert AUDIT_MAX_TOKENS == 128_000


def test_finalization_reserve_uses_four_long_context_attempts() -> None:
    per_attempt = (
        RUNNER.MODEL_CONTEXT_WINDOW_TOKENS
        * RUNNER.LONG_CONTEXT_INPUT_PRICE_USD_PER_MILLION
        + RUNNER.MODEL_MAX_COMPLETION_TOKENS
        * RUNNER.LONG_CONTEXT_OUTPUT_PRICE_USD_PER_MILLION
    ) / 1_000_000
    assert RUNNER._finalization_reserve() == 4 * per_attempt

    body = RUNNER._build_structured_request(
        response_name="coordinated_final_answer_v3",
        response_type=RUNNER.CoordinatedAnswerPayload,
        system_prompt=RUNNER._COORDINATED_FINAL_SYSTEM,
        user_prompt="x" * (RUNNER.LONG_CONTEXT_INPUT_TOKEN_THRESHOLD + 1),
        max_tokens=RUNNER.FINAL_MAX_TOKENS,
    )
    assert RUNNER._maximum_request_cost_usd(body) < RUNNER._finalization_reserve()
