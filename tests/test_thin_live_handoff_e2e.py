"""Zero-network check of the runnable research-to-lead evidence boundary."""

from __future__ import annotations

import json

from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget
from mast_retrieval.thin_controller import (
    CaseIdentity,
    ControllerLimits,
    InitialReport,
    QuoteRecord,
    SearchResult,
    SourcePassage,
)
from mast_retrieval.thin_live import build_live_controller


class _NoCacheStore:
    namespace = "handoff-test"

    def read_validated(self, *_args: object) -> None:
        return None

    def write(self, *_args: object) -> bool:
        return False

    def evict_local(self, *_args: object) -> None:
        return None


def test_serverless_controller_lets_lead_inspect_withheld_quotes() -> None:
    case = CaseIdentity.from_text(
        qid="de-handoff", language="de", question="Wo wurde die Person geboren?"
    )
    calls: list[dict[str, object]] = []

    class Search:
        def search(self, _case: CaseIdentity, event: object) -> SearchResult:
            return SearchResult(event, (SourcePassage("d1", "p1", "Answer: Mbem."),))

    class Reader:
        def read_initial(
            self, _case: CaseIdentity, _result: SearchResult
        ) -> InitialReport:
            return InitialReport(case.qid, case.question_sha256, (), "Answer unknown.")

        def read_document(
            self, _identity: tuple[str, str], _result: SearchResult, _focus: str
        ) -> tuple[QuoteRecord, ...]:
            return (
                QuoteRecord("q1", "d1", "p1", "Answer", "context"),
                QuoteRecord("q2", "d1", "p1", "Mbem", "birthplace"),
            )

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        operation = body["response_format"]["json_schema"]["name"]
        if operation == "mast_thin_lead_decision":
            user = json.loads(body["messages"][1]["content"])
            if not user["reports"]:
                payload = {
                    "action": "research",
                    "assignments": [
                        {"assignment_id": "a", "objective": "Find birthplace"}
                    ],
                    "unresolved_gaps": ["Birthplace missing"],
                }
            elif user["reports"][0]["unseen_quote_count"]:
                payload = {
                    "action": "inspect_report",
                    "inspect_assignment_id": "a-w1-1",
                }
            else:
                payload = {
                    "action": "finalize",
                    "assignments": [],
                    "unresolved_gaps": [],
                    "stop_basis": "supported",
                    "selected_candidate": "Mbem",
                    "support_quote_ids": ["q2"],
                    "conflict_quote_ids": [],
                    "comparison_rationale": "The selected quote answers the question.",
                }
        elif operation == "mast_thin_research_next_action":
            payload = {"queries": ["focused query"], "focused_question": "Birthplace"}
        elif operation == "mast_thin_read_selection":
            payload = {"document_ids": ["d1"], "focused_question": "Birthplace"}
        elif operation == "mast_thin_research_synthesis":
            payload = {
                "candidates": ["Mbem"],
                "candidate_assessments": [
                    {
                        "candidate": "Mbem",
                        "support_quote_ids": ["q2"],
                        "rationale": "The quote names the birthplace.",
                    }
                ],
                "lead_quote_ids": ["q1"],
            }
        elif operation == "mast_thin_final_answer":
            payload = {
                "answer": "Mbem",
                "citation_ids": ["q2"],
                "uncertainty": "",
                "language": "en",
            }
        else:
            raise AssertionError(f"unexpected model operation: {operation}")
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": json.dumps(payload)}}],
        }, 0.001

    bundle = build_live_controller(
        case=case,
        cache=LLMResponseCache(_NoCacheStore(), namespace="handoff-test"),
        budget=CostBudget(1.0),
        search_backend=Search(),
        reader_wrapper=lambda _delegate: Reader(),
        limits=ControllerLimits(max_searches_per_assignment=1),
        provider_call=provider,
    )

    run = bundle.controller.run(case)

    assert run.answer.answer == "Mbem"
    assert run.answer.citation_ids == ("q2",)
    assert run.stop_reason == "lead_finalized"
    assert run.reports[0].lead_quote_ids == ("q1",)
    assert run.searches == 2
    assert bundle.metrics(CostBudget(1.0))["lead_evidence_inspections"] == 1
    lead_calls = [
        call
        for call in calls
        if call["response_format"]["json_schema"]["name"] == "mast_thin_lead_decision"
    ]
    second_lead_input = json.loads(lead_calls[1]["messages"][1]["content"])
    assert [item["quote_id"] for item in second_lead_input["reports"][0]["quotes"]] == [
        "q1"
    ]
    third_lead_input = json.loads(lead_calls[2]["messages"][1]["content"])
    assert [item["quote_id"] for item in third_lead_input["reports"][0]["quotes"]] == [
        "q1",
        "q2",
    ]
