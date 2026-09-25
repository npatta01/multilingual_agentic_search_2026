from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).parents[1] / "scripts/smoke_subresearcher_architecture.py"
SPEC = importlib.util.spec_from_file_location(
    "subresearcher_architecture_smoke", SCRIPT_PATH
)
assert SPEC is not None and SPEC.loader is not None
SMOKE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SMOKE
SPEC.loader.exec_module(SMOKE)


def test_synthetic_smoke_reports_supported_partial_and_best_effort_states() -> None:
    summary = SMOKE.run_scenarios()

    assert summary["status"] == "passed"
    assert summary["provider_calls"] == 0
    assert summary["gpu_calls"] == 0
    assert summary["scenarios"]["supported"]["evidence_status"] == "supported"
    assert summary["scenarios"]["partial"]["evidence_status"] == "partial"
    assert summary["scenarios"]["best_effort"]["evidence_status"] == "best_effort"
    assert summary["scenarios"]["budget_denied"]["stop_reason"] == (
        "budget_admission_denied"
    )
    assert all(result["status"] == "passed" for result in summary["scenarios"].values())


def test_native_query_and_lead_boundary_preserve_identity_and_hide_raw_text() -> None:
    result = SMOKE.run_scenario("supported")

    assert result["first_query_untouched"] is True
    assert result["source_language_preserved"] is True
    assert result["lead_saw_raw_sentinel"] is False
    assert result["lead_saw_worker_trace"] is False
    assert result["worker_requests_contain_complete_question"] is False
    assert result["worker_request_need_sets"] == {
        "worker-a": ["need-a"],
        "worker-b": ["need-b"],
    }
    assert result["worker_request_prior_fact_ids"] == {
        "worker-a": ["initial-context"],
        "worker-b": [],
    }


def test_independent_no_yield_worker_does_not_starve_other_need() -> None:
    result = SMOKE.run_scenario("no_yield_independent")

    assert result["status"] == "passed"
    assert result["fast_worker_finished_before_slow_worker"] is True
    assert result["dispatched_worker_ids"] == ["worker-a", "worker-b"]
    assert result["evidence_status"] == "partial"
    assert result["unresolved_needs"] == ["need-a"]


def test_worker_packets_merge_in_assignment_order_after_concurrent_completion() -> None:
    result = SMOKE.run_scenario("supported")

    assert result["workers_completed_in"] == ["worker-b", "worker-a"]
    assert result["merged_assignment_order"] == ["worker-a", "worker-b"]
    assert result["deterministic_merge"] is True
    assert result["global_searches_used"] == 3
    assert result["global_searches_used"] <= result["global_search_ceiling"]


def test_cross_case_identity_and_invented_quotes_are_rejected_before_merge() -> None:
    harness = SMOKE.make_harness("supported")
    harness.run()
    packet = harness.packets["worker-a"]

    with pytest.raises(ValueError, match="case identity"):
        harness.lead.merge_packet(replace(packet, qid="other-case"))

    forged_evidence = replace(
        packet.evidence[0],
        evidence_id="forged-evidence",
        quote="invented text that is absent from the source window",
    )
    forged_packet = replace(
        packet,
        assignment_id="forged-worker",
        evidence=(forged_evidence,),
        quote_sha256=(
            (
                "forged-evidence",
                SMOKE._sha256(forged_evidence.quote),
            ),
        ),
    )
    with pytest.raises(ValueError, match="exact source quote"):
        harness.validator.validate_packet(forged_packet)


def test_duplicate_evidence_is_rejected_before_it_can_change_the_ledger() -> None:
    harness = SMOKE.make_harness("supported")
    harness.run()
    packet = harness.packets["worker-a"]

    with pytest.raises(ValueError, match="duplicate evidence"):
        harness.lead.merge_packet(packet)


def test_packet_cannot_silently_change_its_parent_need() -> None:
    harness = SMOKE.make_harness("supported")
    harness.run()
    packet = harness.packets["worker-a"]

    with pytest.raises(ValueError, match="parent need"):
        harness.validator.validate_packet(replace(packet, need_id="need-b"))


def test_source_boundary_rejects_a_fact_relabelled_to_another_need() -> None:
    harness = SMOKE.make_harness("supported")
    harness.run()
    packet = harness.packets["worker-b"]
    forged = replace(
        packet,
        need_id="need-a",
        need=harness.envelope.need("need-a").need,
        evidence=(replace(packet.evidence[0], obligation_ids=("need-a",)),),
    )

    with pytest.raises(ValueError, match="fact/need binding"):
        harness.validator.validate_packet(forged)


def test_supported_packet_cannot_close_a_need_without_validated_evidence() -> None:
    harness = SMOKE.make_harness("supported")
    harness.run()
    packet = harness.packets["worker-a"]
    forged = replace(packet, status="supported", evidence=(), quote_sha256=())

    with pytest.raises(ValueError, match="requires validated evidence"):
        harness.validator.validate_packet(forged)


def test_question_boundary_check_recurses_through_structured_worker_payload() -> None:
    harness = SMOKE.make_harness("supported")
    assert "worker-a" not in harness.requests
    harness.run()
    worker_payload = harness.requests["worker-a"].as_dict()
    worker_payload["injected"] = {"full_question": harness.envelope.case.question}

    assert SMOKE._contains_text(worker_payload, harness.envelope.case.question)


def test_budget_admission_is_reserved_before_dispatch_and_refunds_unused_capacity() -> (
    None
):
    ledger = SMOKE.BudgetLedger(
        max_searches=5,
        max_tokens=200,
        max_cost_usd=0.20,
    )
    reservation = ledger.reserve(
        "worker-a",
        searches=3,
        tokens=100,
        cost_usd=0.10,
    )

    with pytest.raises(SMOKE.BudgetAdmissionError, match="1 through 3"):
        ledger.reserve("too-large", searches=4, tokens=50, cost_usd=0.01)

    with pytest.raises(SMOKE.BudgetAdmissionError, match="search budget"):
        ledger.reserve("worker-b", searches=3, tokens=50, cost_usd=0.05)

    reservation.consume(searches=1, tokens=25, cost_usd=0.02)
    reservation.refund_unused()
    second = ledger.reserve(
        "worker-b",
        searches=2,
        tokens=75,
        cost_usd=0.08,
    )
    second.consume(searches=1, tokens=20, cost_usd=0.01)
    second.refund_unused()

    totals = ledger.snapshot()
    assert totals["reserved_searches"] == 5
    assert totals["used_searches"] == 2
    assert totals["refunded_searches"] == 3
    assert totals["active_reserved_searches"] == 0
    assert totals["peak_reserved_searches"] == 3
    assert totals["max_searches"] == 5


def test_budget_cannot_bypass_lifetime_search_cap_after_a_refund() -> None:
    ledger = SMOKE.BudgetLedger(max_searches=3, max_tokens=100, max_cost_usd=0.10)
    reservation = ledger.reserve("worker-a", searches=3, tokens=50, cost_usd=0.05)
    reservation.consume(searches=1, tokens=10)

    with pytest.raises(SMOKE.BudgetAdmissionError, match="search budget"):
        ledger.reserve("worker-b", searches=1, tokens=10, cost_usd=0.01)

    reservation.refund_unused()
    with pytest.raises(ValueError, match="budget ceilings"):
        SMOKE.BudgetLedger(max_searches=41)
    with pytest.raises(ValueError, match="budget ceilings"):
        SMOKE.BudgetLedger(max_cost_usd=float("nan"))
