from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mast_retrieval.openrouter import OpenRouterCallFailure
from mast_retrieval.question_aware_reader import ReaderFact, ReaderSpan
from mast_retrieval.rag import CostBudget
from mast_retrieval.thin_controller import (
    CandidateAssessment,
    CaseIdentity,
    ControllerLimits,
    ExpectedResearchInterruption,
    InitialReport,
    LeadDecision,
    QuoteRecord,
    ResearchAssignment,
    ResearchReport,
    SearchEvent,
    SearchResult,
    SourcePassage,
    WorkerTools,
)
from mast_retrieval.thin_live import (
    CANARY_QIDS,
    CANARY_RUN_ID,
    CONTROLLER_LIMITS,
    MAX_COST_USD,
    STRUCTURED_PROVIDER_OPTIONS,
    CachedLunaReaderBackend,
    HybridSearchBackend,
    LunaFinalizerBackend,
    LunaLeadBackend,
    LunaResearcherBackend,
    StructuredCallFailure,
    _expand_fact_quote_ids,
    _FinalPayload,
    _LeadPayload,
    _quote_payload,
    _quote_records,
    _ReadSelectionPayload,
    _response_content,
    _schema,
    _structured_call,
    _StructuredCacheRecord,
    build_live_controller,
    build_reader_bundle,
    compact_prompt_context,
)
from mast_retrieval.types import Passage, ScoredPassage


class _SearchCapacityTools:
    searches_remaining = 3


def _lead_empty_cache() -> object:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    return LLMResponseCache(EmptyStore(), namespace="test")


def _lead_provider(
    payloads: list[object],
) -> tuple[object, list[dict[str, object]]]:
    calls: list[dict[str, object]] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        payload = payloads[min(len(calls) - 1, len(payloads) - 1)]
        content = payload if isinstance(payload, str) else json.dumps(payload)
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": content}}],
        }, 0.01

    return provider, calls


def test_lead_receives_researcher_selected_evidence_while_finalizer_keeps_all() -> None:
    case = CaseIdentity.from_text(qid="de-brief", language="de", question="Frage")
    initial = InitialReport(case.qid, case.question_sha256, (), "No initial fact.")
    quotes = tuple(
        QuoteRecord(f"q-{index}", f"d-{index}", "p-1", f"fact {index}", "fact")
        for index in range(20)
    )
    report = ResearchReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        assignment_id="a",
        wave_index=1,
        quotes=quotes,
        candidates=("candidate",),
        contradictions=(),
        assumptions=(),
        uncertainty=(),
        queries_tried=(),
        document_ids=(),
        remaining_gap="",
        searches_used=1,
        lead_quote_ids=("q-19", "q-3"),
        candidate_assessments=(
            CandidateAssessment(
                "candidate",
                support_quote_ids=("q-19", "q-8"),
                rationale="Only q-19 is selected for lead review.",
            ),
        ),
    )
    provider, calls = _lead_provider(
        [
            {
                "action": "finalize",
                "assignments": [],
                "unresolved_gaps": [],
                "stop_basis": "supported",
                "selected_candidate": "candidate",
                "support_quote_ids": ["q-19"],
                "conflict_quote_ids": [],
                "comparison_rationale": "The selected quote supports it.",
            }
        ]
    )
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    decision = lead.decide(case, initial, (report,), 10)

    assert decision.support_quote_ids == ("q-19",)
    lead_input = json.loads(calls[0]["messages"][1]["content"])
    assert [item["quote_id"] for item in lead_input["reports"][0]["quotes"]] == [
        "q-19",
        "q-3",
    ]
    assert lead_input["reports"][0]["retained_quote_count"] == 20
    assessment = lead_input["reports"][0]["candidate_assessments"][0]
    assert assessment["support_quote_ids"] == ["q-19"]

    final_provider, final_calls = _lead_provider(
        [
            {
                "answer": "candidate",
                "citation_ids": ["q-19"],
                "uncertainty": "",
                "language": "en",
            }
        ]
    )
    finalizer = LunaFinalizerBackend(
        cache=_lead_empty_cache(),
        budget=CostBudget(1.0),
        provider_call=final_provider,
    )
    finalizer.finalize(case, initial, (report,), "lead_finalized", decision)
    final_input = json.loads(final_calls[0]["messages"][1]["content"])
    assert len(final_input["reports"][0]["quotes"]) == 20


def test_lead_can_inspect_more_validated_quotes_without_new_research() -> None:
    case = CaseIdentity.from_text(qid="de-expand", language="de", question="Frage")
    initial = InitialReport(case.qid, case.question_sha256, (), "No initial fact.")
    report = ResearchReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        assignment_id="a",
        wave_index=1,
        quotes=tuple(
            QuoteRecord(f"q-{index}", f"d-{index}", "p-1", f"fact {index}", "fact")
            for index in range(12)
        ),
        candidates=(),
        contradictions=(),
        assumptions=(),
        uncertainty=(),
        queries_tried=(),
        document_ids=(),
        remaining_gap="Find the decisive fact.",
        searches_used=1,
        lead_quote_ids=("q-0",),
    )
    final = {
        "action": "finalize",
        "stop_basis": "supported",
        "support_quote_ids": ["q-11"],
    }
    provider, calls = _lead_provider(
        [
            {"action": "inspect_report", "inspect_assignment_id": "a"},
            final,
            final,
        ]
    )
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    first_decision = lead.decide(case, initial, (report,), 10)
    next_decision = lead.decide(case, initial, (report,), 10)

    assert first_decision.action == "finalize"
    assert first_decision.support_quote_ids == ("q-11",)
    assert next_decision.support_quote_ids == ("q-11",)
    assert lead.evidence_inspections == 1
    first_input = json.loads(calls[0]["messages"][1]["content"])
    expanded_input = json.loads(calls[1]["messages"][1]["content"])
    next_input = json.loads(calls[2]["messages"][1]["content"])
    assert [item["quote_id"] for item in first_input["reports"][0]["quotes"]] == ["q-0"]
    assert len(expanded_input["reports"][0]["quotes"]) == 12
    assert len(next_input["reports"][0]["quotes"]) == 12


def test_lead_next_wave_uses_current_note_and_uncovered_reports() -> None:
    case = CaseIdentity.from_text(
        qid="de-current", language="de", question="Who founded the journal?"
    )
    initial = InitialReport(
        case.qid, case.question_sha256, (), "Initial discovery", ("What is the date?",)
    )
    first = ResearchReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        assignment_id="first-w1-1",
        wave_index=1,
        quotes=(
            QuoteRecord("q-date", "d-1", "p-1", "Founded in 1920", "date"),
            QuoteRecord("q-archive", "d-1", "p-2", "Archive detail", "detail"),
        ),
        candidates=(),
        contradictions=(),
        assumptions=(),
        uncertainty=(),
        queries_tried=(),
        document_ids=(),
        remaining_gap="Find founder",
        searches_used=1,
    )
    second = ResearchReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        assignment_id="second-w2-1",
        wave_index=2,
        quotes=(QuoteRecord("q-founder", "d-2", "p-1", "Founded by Ada", "founder"),),
        candidates=(),
        contradictions=(),
        assumptions=(),
        uncertainty=(),
        queries_tried=(),
        document_ids=(),
        remaining_gap="",
        searches_used=1,
    )
    provider, calls = _lead_provider(
        [
            {
                "action": "research",
                "assignments": [
                    {
                        "assignment_id": "second",
                        "objective": "Find a source naming the journal founder",
                    }
                ],
                "unresolved_gaps": ["Founder remains unknown"],
                "research_note": {
                    "findings": [
                        {"statement": "The date is 1920", "quote_ids": ["q-date"]}
                    ],
                    "open_questions": ["Who founded the journal?"],
                    "uncertainties": [],
                    "covered_assignment_ids": ["first-w1-1"],
                    "initial_brief_reviewed": True,
                },
            },
            {"action": "inspect_report", "inspect_assignment_id": "first-w1-1"},
            {
                "action": "finalize",
                "stop_basis": "supported",
                "support_quote_ids": ["q-founder"],
                "research_note": {
                    "findings": [
                        {"statement": "Ada founded it", "quote_ids": ["q-founder"]}
                    ],
                },
            },
        ]
    )
    diagnostics: list[tuple[str, dict[str, object]]] = []
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(),
        budget=CostBudget(1.0),
        provider_call=provider,
        diagnostic_sink=lambda outcome, fields: diagnostics.append((outcome, fields)),
    )

    assert lead.decide(case, initial, (first, second), 10).action == "research"
    assert lead.decide(case, initial, (first, second), 9).action == "finalize"

    next_input = json.loads(calls[1]["messages"][1]["content"])
    assert next_input["initial_unresolved_needs"] == []
    assert next_input["initial_summary"] == ""
    assert [report["assignment_id"] for report in next_input["reports"]] == [
        "second-w2-1"
    ]
    assert next_input["report_catalog"][0]["assignment_id"] == "first-w1-1"
    assert next_input["current_research_note"]["findings"][0]["quote_ids"] == ["q-date"]
    assert next_input["note_evidence_quotes"][0]["exact_quote"] == "Founded in 1920"
    inspected_input = json.loads(calls[2]["messages"][1]["content"])
    assert {report["assignment_id"] for report in inspected_input["reports"]} == {
        "first-w1-1",
        "second-w2-1",
    }
    assert "q-archive" in {
        quote["quote_id"]
        for report in inspected_input["reports"]
        for quote in report["quotes"]
    }
    assert any(outcome == "note_accepted" for outcome, _fields in diagnostics)
    assert any(outcome == "inspection_revealed" for outcome, _fields in diagnostics)


@pytest.mark.parametrize(
    "note",
    [
        {"findings": [], "open_questions": []},
        {
            "open_questions": ["   "],
            "uncertainties": ["\t"],
            "initial_brief_reviewed": True,
        },
        {"open_questions": ["x" * 17000], "initial_brief_reviewed": True},
    ],
)
def test_empty_research_note_does_not_hide_prior_evidence(
    note: dict[str, object],
) -> None:
    case = CaseIdentity.from_text(qid="de-empty-note", language="de", question="Who?")
    initial = InitialReport(
        case.qid, case.question_sha256, (), "Initial doubt", ("Who?",)
    )
    report = ResearchReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        assignment_id="a-w1-1",
        wave_index=1,
        quotes=(QuoteRecord("q-1", "d-1", "p-1", "A source fact", "fact"),),
        candidates=("A",),
        contradictions=(),
        assumptions=(),
        uncertainty=(),
        queries_tried=(),
        document_ids=(),
        remaining_gap="Find the identity",
        searches_used=1,
    )
    provider, calls = _lead_provider(
        [
            {
                "action": "research",
                "assignments": [
                    {"assignment_id": "b", "objective": "Verify candidate identity"}
                ],
                "unresolved_gaps": ["Identity unresolved"],
                "research_note": note,
            },
            {"action": "finalize", "stop_basis": "best_effort_no_promising_search"},
        ]
    )
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    assert lead.decide(case, initial, (report,), 10).action == "research"
    lead.decide(case, initial, (report,), 9)

    next_input = json.loads(calls[1]["messages"][1]["content"])
    assert next_input["initial_unresolved_needs"] == ["Who?"]
    assert [item["assignment_id"] for item in next_input["reports"]] == ["a-w1-1"]


def test_lead_keeps_valid_note_findings_when_one_quote_id_is_mistyped() -> None:
    case = CaseIdentity.from_text(qid="de-note-typo", language="de", question="Who?")
    initial = InitialReport(
        case.qid, case.question_sha256, (), "Initial doubt", ("Who?",)
    )
    reports = tuple(
        ResearchReport(
            qid=case.qid,
            case_question_sha256=case.question_sha256,
            assignment_id=f"report-{index}",
            wave_index=1,
            quotes=(QuoteRecord(f"q-{index}", f"d-{index}", "p-1", "Fact", "fact"),),
            candidates=(),
            contradictions=(),
            assumptions=(),
            uncertainty=(),
            queries_tried=(),
            document_ids=(),
            remaining_gap="Find answer",
            searches_used=1,
        )
        for index in (1, 2)
    )
    provider, calls = _lead_provider(
        [
            {
                "action": "research",
                "assignments": [
                    {"assignment_id": "next", "objective": "Check the remaining clue"}
                ],
                "unresolved_gaps": ["One clue remains"],
                "research_note": {
                    "findings": [
                        {"statement": "First fact", "quote_ids": ["q-1"]},
                        {"statement": "Second fact", "quote_ids": ["q-2-typo"]},
                    ],
                    "open_questions": ["Who?"],
                    "covered_assignment_ids": ["report-1", "report-2"],
                    "initial_brief_reviewed": True,
                },
            },
            {"action": "finalize", "stop_basis": "best_effort_no_promising_search"},
        ]
    )
    diagnostics: list[tuple[str, dict[str, object]]] = []
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(),
        budget=CostBudget(1.0),
        provider_call=provider,
        diagnostic_sink=lambda outcome, fields: diagnostics.append((outcome, fields)),
    )

    assert lead.decide(case, initial, reports, 10).action == "research"
    lead.decide(case, initial, reports, 9)

    next_input = json.loads(calls[1]["messages"][1]["content"])
    assert next_input["current_research_note"]["findings"] == [
        {"statement": "First fact", "quote_ids": ["q-1"]}
    ]
    assert next_input["current_research_note"]["covered_assignment_ids"] == ["report-1"]
    assert next_input["initial_unresolved_needs"] == ["Who?"]
    assert [item["assignment_id"] for item in next_input["reports"]] == ["report-2"]
    assert any(outcome == "note_sanitized" for outcome, _fields in diagnostics)
    assert any(outcome == "note_accepted" for outcome, _fields in diagnostics)


def test_dropped_note_coverage_keeps_initial_brief_visible() -> None:
    case = CaseIdentity.from_text(qid="de-coverage", language="de", question="Who?")
    initial = InitialReport(case.qid, case.question_sha256, (), "Initial", ("Who?",))
    report = ResearchReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        assignment_id="report-1",
        wave_index=1,
        quotes=(QuoteRecord("q-1", "d-1", "p-1", "Fact", "fact"),),
        candidates=(),
        contradictions=(),
        assumptions=(),
        uncertainty=(),
        queries_tried=(),
        document_ids=(),
        remaining_gap="Find answer",
        searches_used=1,
    )
    provider, calls = _lead_provider(
        [
            {
                "action": "research",
                "assignments": [
                    {"assignment_id": "next", "objective": "Check the remaining clue"}
                ],
                "unresolved_gaps": ["One clue remains"],
                "research_note": {
                    "findings": [{"statement": "Fact", "quote_ids": ["q-1"]}],
                    "open_questions": ["Who?"],
                    "covered_assignment_ids": ["unknown-report"],
                    "initial_brief_reviewed": True,
                },
            },
            {"action": "finalize", "stop_basis": "best_effort_no_promising_search"},
        ]
    )
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    assert lead.decide(case, initial, (report,), 10).action == "research"
    lead.decide(case, initial, (report,), 9)
    next_input = json.loads(calls[1]["messages"][1]["content"])
    assert next_input["initial_unresolved_needs"] == ["Who?"]
    assert next_input["current_research_note"]["initial_brief_reviewed"] is False
    assert [item["assignment_id"] for item in next_input["reports"]] == ["report-1"]


def test_lead_can_reopen_archived_analysis_when_all_quotes_are_in_note() -> None:
    case = CaseIdentity.from_text(qid="de-archive", language="de", question="Who?")
    initial = InitialReport(case.qid, case.question_sha256, (), "")
    report = ResearchReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        assignment_id="a-w1-1",
        wave_index=1,
        quotes=(QuoteRecord("q-1", "d-1", "p-1", "A source fact", "fact"),),
        candidates=("Candidate A",),
        contradictions=("A different source conflicts",),
        assumptions=(),
        uncertainty=(),
        queries_tried=(),
        document_ids=(),
        remaining_gap="Check the conflict",
        searches_used=1,
    )
    provider, calls = _lead_provider(
        [
            {
                "action": "research",
                "assignments": [
                    {"assignment_id": "b", "objective": "Verify the conflicting source"}
                ],
                "unresolved_gaps": ["Check conflict"],
                "research_note": {
                    "findings": [{"statement": "A source fact", "quote_ids": ["q-1"]}],
                    "open_questions": ["Check conflict"],
                    "covered_assignment_ids": ["a-w1-1"],
                },
            },
            {"action": "inspect_report", "inspect_assignment_id": "a-w1-1"},
            {"action": "finalize", "stop_basis": "best_effort_no_promising_search"},
        ]
    )
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    lead.decide(case, initial, (report,), 10)
    lead.decide(case, initial, (report,), 9)

    archived = json.loads(calls[1]["messages"][1]["content"])
    assert archived["report_catalog"][0]["unseen_quote_count"] == 0
    inspected = json.loads(calls[2]["messages"][1]["content"])
    assert inspected["reports"][0]["candidates"] == ["Candidate A"]
    assert inspected["reports"][0]["contradictions"] == [
        "A different source conflicts"
    ]


def test_supported_finalization_at_search_limit_keeps_supported_basis() -> None:
    case = CaseIdentity.from_text(qid="de-last", language="de", question="Who?")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (QuoteRecord("q-1", "d-1", "p-1", "Ada founded it", "founder"),),
        "Founder located",
    )
    provider, _calls = _lead_provider(
        [
            {
                "action": "finalize",
                "stop_basis": "supported",
                "selected_candidate": "Ada",
                "support_quote_ids": ["q-1"],
            }
        ]
    )
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    decision = lead.decide(case, initial, (), 0)

    assert decision.stop_basis == "supported"
    assert decision.support_quote_ids == ("q-1",)


def test_lead_rejects_inspection_of_unknown_report() -> None:
    case = CaseIdentity.from_text(qid="de-invalid", language="de", question="Frage")
    initial = InitialReport(case.qid, case.question_sha256, (), "No initial fact.")
    provider, calls = _lead_provider(
        [
            {"action": "inspect_report", "inspect_assignment_id": "unknown"},
            {"action": "finalize", "stop_basis": "best_effort_no_promising_search"},
        ]
    )
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    decision = lead.decide(case, initial, (), 10)

    assert decision.action == "finalize"
    assert len(calls) == 2
    assert "inspect_report_has_no_unseen_quotes" in lead.decision_rejection_reasons


def test_researcher_selects_decisive_quote_ids_for_lead() -> None:
    case = CaseIdentity.from_text(qid="de-brief", language="de", question="Frage")
    quotes = (
        QuoteRecord("q-1", "d-1", "p-1", "background", "background"),
        QuoteRecord("q-2", "d-2", "p-1", "answer", "direct answer"),
    )

    class Tools:
        searches_remaining = 0
        queries_tried: tuple[str, ...] = ()

        def __init__(self, available_quotes: tuple[QuoteRecord, ...]) -> None:
            self.quotes = available_quotes

    provider, calls = _lead_provider(
        [
            {
                "candidates": ["candidate"],
                "contradictions": [],
                "assumptions": [],
                "uncertainty": [],
                "remaining_gap": "",
                "candidate_assessments": [],
                "lead_quote_ids": ["q-2"],
            }
        ]
    )
    researcher = LunaResearcherBackend(
        case=case,
        cache=_lead_empty_cache(),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    report = researcher.research(
        (case.qid, case.question_sha256),
        ResearchAssignment("a", 1, "Find answer", ()),
        Tools(quotes),  # type: ignore[arg-type]
    )

    assert report.lead_quote_ids == ("q-2",)
    assert len(calls) == 1


def test_lead_respects_researcher_decision_that_no_quote_is_relevant() -> None:
    case = CaseIdentity.from_text(qid="de-empty", language="de", question="Frage")
    initial = InitialReport(case.qid, case.question_sha256, (), "No initial fact.")
    report = ResearchReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        assignment_id="a",
        wave_index=1,
        quotes=(QuoteRecord("q-1", "d-1", "p-1", "background", "background"),),
        candidates=(),
        contradictions=(),
        assumptions=(),
        uncertainty=("No relevant answer evidence.",),
        queries_tried=(),
        document_ids=(),
        remaining_gap="Answer evidence missing.",
        searches_used=1,
        lead_quote_ids=(),
    )
    provider, calls = _lead_provider(
        [
            {
                "action": "finalize",
                "assignments": [],
                "unresolved_gaps": ["Answer evidence missing."],
                "stop_basis": "best_effort_no_promising_search",
                "selected_candidate": "",
                "support_quote_ids": [],
                "conflict_quote_ids": [],
                "comparison_rationale": "",
            }
        ]
    )
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    lead.decide(case, initial, (report,), 10)

    lead_input = json.loads(calls[0]["messages"][1]["content"])
    assert lead_input["reports"][0]["quotes"] == []


def test_researcher_respects_a_clipped_host_search_allowance() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    class Tools(_SearchCapacityTools):
        searches_remaining = 1
        quotes: tuple[QuoteRecord, ...] = ()
        queries_tried: tuple[str, ...] = ()

        def __init__(self) -> None:
            self.searches = 0

        def search(self, _query: str, _purpose: str) -> SearchResult:
            self.searches += 1
            assert self.searches == 1
            return SearchResult(
                SearchEvent("de-1", "a" * 64, "b" * 64, "focused", "a", 1, False),
                (),
            )

    calls = 0

    def provider(_body: object) -> tuple[dict[str, object], float]:
        nonlocal calls
        calls += 1
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [
                {"message": {"content": '{"queries":["focused"]}'}}
            ],
        }, 0.01

    case = CaseIdentity.from_text(qid="de-1", language="de", question="Frage")
    researcher = LunaResearcherBackend(
        case=case,
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )
    tools = Tools()

    researcher.research(
        (case.qid, case.question_sha256),
        ResearchAssignment("a", 1, "Find target", ()),
        tools,  # type: ignore[arg-type]
    )

    assert calls == 1
    assert tools.searches == 1


def test_structured_response_accepts_openrouter_native_completed() -> None:
    raw = {
        "choices": [
            {
                "finish_reason": "stop",
                "native_finish_reason": "completed",
                "message": {"content": '{"ok":true}'},
            }
        ]
    }

    assert json.loads(_response_content(raw)) == {"ok": True}


def test_structured_response_rejects_native_truncation() -> None:
    raw = {
        "choices": [
            {
                "finish_reason": "stop",
                "native_finish_reason": "length",
                "message": {"content": '{"ok":true}'},
            }
        ]
    }

    with pytest.raises(ValueError, match="did not finish cleanly"):
        _response_content(raw)


def _passage(pid: str, text: str, docid: str = "doc-1") -> Passage:
    return Passage(
        passage_id=pid,
        docid=docid,
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=__import__("hashlib").sha256(text.encode()).hexdigest(),
    )


def test_hybrid_search_runs_dense_and_bm25_for_round_zero_and_focus() -> None:
    dense_calls: list[str] = []
    passages = (
        _passage("p-1", "native evidence alpha", "doc-1"),
        _passage("p-2", "focused evidence beta", "doc-2"),
    )

    def dense(query: str) -> tuple[ScoredPassage, ...]:
        dense_calls.append(query)
        return tuple(
            ScoredPassage(item, 1.0 - index * 0.1)
            for index, item in enumerate(passages)
        )

    backend = HybridSearchBackend(dense_source=dense, passages=passages, top_k=2)
    case = CaseIdentity.from_text(qid="ar-684", language="ar", question="سؤال أصلي")
    original = SearchEvent(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        search_query_sha256=__import__("hashlib")
        .sha256(case.question.encode())
        .hexdigest(),
        query=case.question,
        worker_id="round-zero",
        wave_index=0,
        original_query=True,
        purpose="round-zero-native-query",
    )
    focused = SearchEvent(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        search_query_sha256=__import__("hashlib")
        .sha256(b"focused evidence")
        .hexdigest(),
        query="focused evidence",
        worker_id="assignment-1",
        wave_index=1,
        original_query=False,
        purpose="resolve a bounded evidence gap",
    )

    first = backend.search(case, original)
    second = backend.search(case, focused)

    assert dense_calls == [case.question, "focused evidence"]
    assert backend.bm25_calls == 2
    assert first.event.query == case.question
    assert first.event.original_query is True
    assert second.event.original_query is False
    assert {row.passage_id for row in first.passages} == {"p-1", "p-2"}


def test_structured_call_decodes_and_falls_back_without_leaking_source_text() -> None:
    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    body = {"messages": [{"role": "user", "content": "compact objective"}]}
    budget = CostBudget(1.0)

    result = _structured_call(
        body,
        cache=__import__(
            "mast_retrieval.llm_cache", fromlist=["LLMResponseCache"]
        ).LLMResponseCache(EmptyStore(), namespace="test"),
        budget=budget,
        response_type=dict[str, object],
        fallback={"action": "finalize"},
        provider_call=lambda _body: (
            {
                "model": "openai/gpt-5.6-luna-20260709",
                "provider": "OpenAI",
                "usage": {"cost": 0.0001},
                "choices": [{"message": {"content": "not-json"}}],
            },
            0.01,
        ),
    )

    assert result.payload == {"action": "finalize"}
    assert result.validation_failed is True
    assert budget.provider_calls == 1
    assert budget.spent_usd == pytest.approx(0.0001)
    assert "full private source" not in json.dumps(result.request)


def test_reader_bundle_exposes_source_bytes_only_at_reader_boundary() -> None:
    case = CaseIdentity.from_text(qid="ml-798", language="ml", question="native")
    result = type(
        "R",
        (),
        {"passages": (SourcePassage("doc-1", "p-1", "private source text"),)},
    )()
    bundle = build_reader_bundle(case, result)
    assert bundle.question == "native"
    assert bundle.passages[0].text == "private source text"
    compact = compact_prompt_context(
        ["doc-1", "p-1", "private source text"], max_chars=40
    )
    assert "private source text" not in compact


def test_reader_sends_complete_large_document_to_provider() -> None:
    case = CaseIdentity.from_text(qid="de-large", language="de", question="Frage")
    event = SearchEvent(
        case.qid, case.question_sha256, case.question_sha256,
        case.question, "round-zero", 0, True,
    )
    result = SearchResult(
        event, (SourcePassage("doc-1", "p-1", "x" * 800001),)
    )
    diagnostics: list[dict[str, object]] = []

    provider_calls = 0

    def provider(body: object) -> tuple[dict[str, object], float]:
        nonlocal provider_calls
        provider_calls += 1
        assert isinstance(body, dict)
        request = json.loads(body["messages"][1]["content"])
        assert request["sources"][0]["text"].count("x") == 800001
        assert body["max_tokens"] == 65536
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.001, "prompt_tokens": 100, "completion_tokens": 20},
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": json.dumps({"groups": []})},
            }],
        }, 0.01

    reader = CachedLunaReaderBackend(
        cache=_lead_empty_cache(),  # type: ignore[arg-type]
        budget=CostBudget(1.0),
        provider_call=provider,
        diagnostic_sink=diagnostics.append,
    )
    reader.read_initial(case, result)
    assert provider_calls == 1
    assert diagnostics[0]["outcome"] == "completed"
    assert diagnostics[0]["source_bytes"] == 800001
    assert diagnostics[0]["provider_calls"] == 1
    assert diagnostics[0]["reported_cost_usd"] == pytest.approx(0.001)
    assert diagnostics[0]["latency_seconds"] == pytest.approx(0.01)


def test_invalid_reader_emits_safe_attempt_diagnostics_without_source_text() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    case = CaseIdentity.from_text(qid="de-1", language="de", question="Frage")
    event = SearchEvent(
        case.qid,
        case.question_sha256,
        case.question_sha256,
        case.question,
        "round-zero",
        0,
        True,
    )
    result = SearchResult(
        event, (SourcePassage("doc-1", "p-1", "private source words"),)
    )
    observations: list[dict[str, object]] = []

    def invalid_response(_body: object) -> tuple[dict[str, object], float]:
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.001, "prompt_tokens": 20, "completion_tokens": 3},
            "choices": [{"message": {"content": "not-json"}}],
        }, 0.01

    reader = CachedLunaReaderBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=invalid_response,
        diagnostic_sink=observations.append,
    )

    with pytest.raises(ExpectedResearchInterruption) as interrupted:
        reader.read_initial(case, result)

    assert interrupted.value.reason_code == "reader_output_invalid"
    assert len(observations) == 1
    assert observations[0]["outcome"] == "invalid_output"
    assert observations[0]["document_ids"] == ["doc-1"]
    assert observations[0]["provider_calls"] == 1
    assert observations[0]["validation_categories"] == ["schema_validation_failed"]
    assert "private source words" not in json.dumps(observations)


def test_reader_diagnostics_distinguish_repair_from_cache_replay() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class MemoryStore:
        namespace = "test"

        def __init__(self) -> None:
            self.objects: dict[str, bytes] = {}

        def read_validated(self, key: str, decoder: object) -> object | None:
            payload = self.objects.get(key)
            return decoder(payload) if payload is not None else None  # type: ignore[operator]

        def write(self, key: str, payload: bytes) -> bool:
            self.objects[key] = payload
            return True

        def evict_local(self, key: str) -> None:
            self.objects.pop(key, None)

    case = CaseIdentity.from_text(qid="de-1", language="de", question="Frage")
    event = SearchEvent(
        case.qid,
        case.question_sha256,
        case.question_sha256,
        case.question,
        "round-zero",
        0,
        True,
    )
    result = SearchResult(event, (SourcePassage("doc-1", "p-1", "no relevant fact"),))
    observations: list[dict[str, object]] = []
    calls = 0

    def provider(_body: object) -> tuple[dict[str, object], float]:
        nonlocal calls
        calls += 1
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.001, "prompt_tokens": 20, "completion_tokens": 3},
            "choices": [{"message": {"content": json.dumps({"groups": []})}}],
        }, 0.01

    reader = CachedLunaReaderBackend(
        cache=LLMResponseCache(MemoryStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
        diagnostic_sink=observations.append,
    )

    reader.read_initial(case, result)
    reader.read_initial(case, result)

    assert calls == 1
    assert reader.provider_calls == 1
    assert reader.cache_hits == 1
    assert reader.cost_usd == pytest.approx(0.001)
    assert [
        (
            row["provider_calls"],
            row["cache_hit"],
            row["cache_hits"],
            row["repair_used"],
            row["reported_cost_usd"],
        )
        for row in observations
    ] == [(1, False, 0, False, 0.001), (0, True, 1, False, 0.0)]


@pytest.mark.parametrize("question", ["Frage", "Candidate Alpha was founded in 1949."])
def test_reader_fact_spans_remain_grouped_with_full_provenance(question: str) -> None:
    # A genuine source match must survive even when the query repeats source text.
    case = CaseIdentity.from_text(qid="de-1", language="de", question=question)
    passage = _passage(
        "p-1",
        "Section A. Candidate Alpha was founded in 1949. Its headquarters moved later.",
        "doc-1",
    )
    bundle = build_reader_bundle(
        case,
        SearchResult(
            SearchEvent(
                case.qid,
                case.question_sha256,
                __import__("hashlib").sha256(case.question.encode()).hexdigest(),
                case.question,
                "round-zero",
                0,
                True,
                "round-zero-native-query",
            ),
            (SourcePassage("doc-1", "p-1", passage.text),),
        ),
    )
    span_type = type("Span", (), {})
    first_span = span_type()
    first_span.source_passage_id = "p-1"
    first_span.exact_quote = "Candidate Alpha was founded in 1949."
    first_span.start_char = passage.text.index(first_span.exact_quote)
    first_span.end_char = first_span.start_char + len(first_span.exact_quote)
    second_span = span_type()
    second_span.source_passage_id = "p-1"
    second_span.exact_quote = "Its headquarters moved later."
    second_span.start_char = passage.text.index(second_span.exact_quote)
    second_span.end_char = second_span.start_char + len(second_span.exact_quote)
    fact = type(
        "Fact",
        (),
        {
            "evidence_id": "fact-1",
            "text": (
                "Candidate Alpha was the first company founded in 1949 "
                "before its headquarters moved."
            ),
            "spans": (first_span, second_span),
        },
    )()

    quotes = _quote_records(case, bundle, (fact,))
    payload = _quote_payload(quotes)

    assert len(quotes) == 2
    assert len({quote.fact_id for quote in quotes}) == 1
    assert quotes[0].fact_id.startswith("fact-1:")
    assert all(quote.section_context == "" for quote in quotes)
    assert payload[0]["document_id"] == "doc-1"
    assert payload[0]["passage_id"] == "p-1"
    assert payload[0]["fact_id"] == quotes[0].fact_id
    assert payload[0]["exact_quote"] == "Candidate Alpha was founded in 1949."
    assert payload[0]["observation"] == fact.text
    assert "first" in payload[0]["observation"]
    assert _expand_fact_quote_ids((quotes[0].quote_id,), quotes) == (
        quotes[0].quote_id,
        quotes[1].quote_id,
    )

    other_read = _quote_records(
        case,
        bundle,
        (
            type(
                "Fact",
                (),
                {
                    "evidence_id": "fact-1",
                    "text": "A different finding about the move.",
                    "uncertainty": "A separate focused read.",
                    "spans": (second_span,),
                },
            )(),
        ),
        focused_question="What changed later?",
    )
    assert other_read[0].fact_id != quotes[0].fact_id
    assert other_read[0].quote_id != quotes[1].quote_id
    assert _expand_fact_quote_ids(
        (quotes[0].quote_id,), (*quotes, *other_read)
    ) == (quotes[0].quote_id, quotes[1].quote_id)


def test_lead_selection_keeps_all_sources_for_one_finding() -> None:
    first = QuoteRecord(
        "q1", "doc", "p1", "first sentence", "one finding", fact_id="f1"
    )
    second = QuoteRecord(
        "q2", "doc", "p1", "later sentence", "one finding", fact_id="f1"
    )
    unrelated = QuoteRecord("q3", "doc", "p1", "other", "other finding", fact_id="f2")

    assert _expand_fact_quote_ids(("q1",), (first, second, unrelated)) == (
        "q1", "q2"
    )


def test_repeated_quote_keeps_exact_occurrence_spans_and_finding_text() -> None:
    case = CaseIdentity.from_text(qid="de-1", language="de", question="Frage")
    source = (
        "Subject A. The title is Atlas. "
        + "unrelated text " * 40
        + "Subject B. The title is Atlas. B is the intended subject."
    )
    bundle = build_reader_bundle(
        case,
        SearchResult(
            SearchEvent(
                case.qid, case.question_sha256, "a" * 64,
                case.question, "initial", 0, True,
            ),
            (SourcePassage("doc-1", "p-1", source),),
        ),
    )
    exact = "The title is Atlas."
    first = source.index(exact)
    second = source.index(exact, first + 1)
    facts = tuple(
        ReaderFact(
            f"fact-{index}",
            "The title identifies the subject.",
            (
                ReaderSpan(
                    "doc-1", "p-1",
                    __import__("hashlib").sha256(source.encode()).hexdigest(),
                    start, start + len(exact), exact,
                ),
            ),
        )
        for index, start in enumerate((first, second), 1)
    )

    same_span_new_fact = ReaderFact(
        "fact-3", "A second interpretation of the first occurrence.", facts[0].spans
    )
    quotes = _quote_records(case, bundle, (*facts, same_span_new_fact))

    assert len(quotes) == 3
    assert quotes[0].quote_id != quotes[1].quote_id
    assert quotes[0].quote_id != quotes[2].quote_id
    assert all(quote.exact_quote == exact for quote in quotes)
    assert quotes[0].observation == quotes[1].observation == (
        "The title identifies the subject."
    )
    assert quotes[2].observation == (
        "A second interpretation of the first occurrence."
    )
    assert quotes[0].start_char == first
    assert quotes[1].start_char == second
    assert quotes[2].start_char == first
    assert all(quote.section_context == "" for quote in quotes)


def test_research_report_candidate_assessment_references_known_evidence() -> None:
    assessment = CandidateAssessment(
        candidate="Candidate Alpha",
        support_quote_ids=("q-1",),
        conflict_quote_ids=("q-2",),
        missing_links=("The source-to-target relationship remains unresolved.",),
        rationale="Alpha is plausible but still conflicted.",
    )

    assert assessment.candidate == "Candidate Alpha"
    assert assessment.support_quote_ids == ("q-1",)
    assert assessment.conflict_quote_ids == ("q-2",)


def test_canary_constants_pin_requested_scope_and_limits() -> None:
    assert CANARY_QIDS == ("ar-684", "ml-798", "ru-10")
    assert CANARY_RUN_ID == "mast-thin-controller-canary-v8"
    assert MAX_COST_USD == 6.0
    assert CONTROLLER_LIMITS.max_total_searches == 100
    assert CONTROLLER_LIMITS.max_research_waves == 10
    assert CONTROLLER_LIMITS.max_total_reads == 160
    assert CONTROLLER_LIMITS.max_workers_per_wave == 3
    assert CONTROLLER_LIMITS.max_searches_per_assignment == 3
    assert CONTROLLER_LIMITS.max_reads_per_assignment == 5


def test_live_controller_accepts_serverless_search_and_reader_wrapper() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    class Search:
        def search(self, case: object, event: object) -> SearchResult:
            raise AssertionError("construction must not search")

    class ReaderWrapper:
        def __init__(self, delegate: object) -> None:
            self.delegate = delegate

        def read_initial(self, case: object, result: object) -> InitialReport:
            raise AssertionError("construction must not read")

        def read_document(
            self, case_identity: object, result: object, focused_question: str
        ) -> tuple[QuoteRecord, ...]:
            raise AssertionError("construction must not read")

    search = Search()
    wrappers: list[ReaderWrapper] = []

    def wrap(delegate: object) -> ReaderWrapper:
        wrapper = ReaderWrapper(delegate)
        wrappers.append(wrapper)
        return wrapper

    bundle = build_live_controller(
        case=CaseIdentity.from_text(qid="ar-684", language="ar", question="سؤال"),
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        search_backend=search,
        reader_wrapper=wrap,
        limits=ControllerLimits(max_searches_per_assignment=1),
    )

    assert bundle.controller.search is search
    assert bundle.controller.reader is wrappers[0]
    assert wrappers[0].delegate is bundle.reader
    assert bundle.controller.limits.max_searches_per_assignment == 1
    assert bundle.controller.researcher.max_searches_per_assignment == 1


def test_finalizer_repairs_one_schema_invalid_response() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    calls: list[dict[str, object]] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        content = "not-json"
        if len(calls) == 2:
            content = json.dumps(
                {
                    "answer": "Mbem, Cameroon",
                    "citation_ids": ["q-1"],
                    "uncertainty": "Identity remains conditional.",
                }
            )
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": content}}],
        }, 0.01

    case = CaseIdentity.from_text(qid="ru-10", language="ru", question="native")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (QuoteRecord("q-1", "d-1", "p-1", "Mbem", "Birthplace is Mbem"),),
        "Birthplace is Mbem",
    )
    finalizer = LunaFinalizerBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    answer = finalizer.finalize(case, initial, (), "lead_finalized")

    assert len(calls) == 2
    assert answer.answer == "Mbem, Cameroon"
    assert answer.citation_ids == ("q-1",)
    assert finalizer.validation_failures == 1


def test_finalizer_requests_answer_value_without_explanation() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    calls: list[dict[str, object]] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "answer": "Mbem, Cameroon",
                                "citation_ids": ["q-1"],
                                "uncertainty": "",
                                "language": "en",
                            }
                        )
                    }
                }
            ],
        }, 0.01

    case = CaseIdentity.from_text(qid="ru-10", language="ru", question="native")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (QuoteRecord("q-1", "d-1", "p-1", "Mbem", "Birthplace is Mbem"),),
        "Birthplace is Mbem",
    )
    finalizer = LunaFinalizerBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    answer = finalizer.finalize(case, initial, (), "lead_finalized")

    system_prompt = calls[0]["messages"][0]["content"]  # type: ignore[index]
    assert "only the value or values requested" in system_prompt
    assert "qualification or evidence gap only in uncertainty" in system_prompt
    assert answer.answer == "Mbem, Cameroon"


def test_structured_call_surfaces_budget_exhaustion_before_transport() -> None:
    called = False

    def provider(_body: object) -> tuple[dict[str, object], float]:
        nonlocal called
        called = True
        return {}, 0.0

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    from mast_retrieval.llm_cache import LLMResponseCache

    with pytest.raises(StructuredCallFailure):
        _structured_call(
            {
                "model": "openai/gpt-5.6-luna-20260709",
                "messages": [{"role": "user", "content": "x"}],
                "max_tokens": 100_000,
            },
            cache=LLMResponseCache(EmptyStore(), namespace="test"),
            budget=CostBudget(0.000001),
            response_type=dict[str, object],
            fallback={},
            provider_call=provider,
        )
    assert called is False


def test_finalizer_transport_failure_is_not_counted_as_schema_failure() -> None:
    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    calls = 0

    def provider(_body: object) -> tuple[dict[str, object], float]:
        nonlocal calls
        calls += 1
        raise OpenRouterCallFailure(
            reason_code="timeout",
            http_status=None,
            elapsed_ms=1,
            dispatched=True,
            retryable=True,
        )

    from mast_retrieval.llm_cache import LLMResponseCache

    case = CaseIdentity.from_text(qid="ru-10", language="ru", question="native")
    finalizer = LunaFinalizerBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    answer = finalizer.finalize(
        case,
        InitialReport(case.qid, case.question_sha256, (), ""),
        (),
        "lead_finalized",
    )

    assert calls == 1
    assert finalizer.validation_failures == 0
    assert finalizer.interruption_codes == ["provider_timeout"]
    assert answer.answer.startswith("Best-effort answer unavailable")


def test_finalizer_repair_transport_failure_preserves_first_call_and_reason() -> None:
    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    calls = 0

    def provider(_body: object) -> tuple[dict[str, object], float]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "model": "openai/gpt-5.6-luna-20260709",
                "provider": "OpenAI",
                "usage": {"cost": 0.0001},
                "choices": [{"message": {"content": "not-json"}}],
            }, 0.01
        raise OpenRouterCallFailure(
            reason_code="timeout",
            http_status=None,
            elapsed_ms=1,
            dispatched=True,
            retryable=True,
        )

    from mast_retrieval.llm_cache import LLMResponseCache

    case = CaseIdentity.from_text(qid="ru-10", language="ru", question="native")
    finalizer = LunaFinalizerBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    answer = finalizer.finalize(
        case,
        InitialReport(case.qid, case.question_sha256, (), ""),
        (),
        "lead_finalized",
    )

    assert calls == 2
    assert finalizer.provider_calls == 2
    assert finalizer.validation_failures == 1
    assert finalizer.interruption_codes == ["provider_timeout"]
    assert answer.answer.startswith("Best-effort answer unavailable")


def test_public_transport_imports_without_rag_provider_failure() -> None:
    """The RAG module must not be a transport import seam."""

    repository = Path(__file__).resolve().parents[1]
    rag_source = (repository / "src/mast_retrieval/rag.py").read_text()
    assert "ProviderCallFailure" not in rag_source
    code = (
        "import sys, types; "
        "sys.modules['mast_retrieval.rag'] = types.ModuleType('mast_retrieval.rag'); "
        "from mast_retrieval.openrouter import OpenRouterCallFailure, OPENROUTER_URL; "
        "assert OpenRouterCallFailure and OPENROUTER_URL.startswith('https://')"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(repository / "src")
    imported = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repository,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert imported.returncode == 0, imported.stderr


def test_structured_calls_pin_provider_and_reject_unpinned_provenance() -> None:
    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    from mast_retrieval.llm_cache import LLMResponseCache

    requests: list[dict[str, object]] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        requests.append(body)
        return {
            "model": "unapproved/model",
            "provider": "Fallback",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": '{"ok": true}'}}],
        }, 0.01

    result = _structured_call(
        {"messages": [{"role": "user", "content": "compact objective"}]},
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        response_type=dict[str, object],
        fallback={"ok": False},
        provider_call=provider,
    )

    assert requests[0]["provider"] == STRUCTURED_PROVIDER_OPTIONS
    assert result.payload == {"ok": False}
    assert result.validation_failed is True


def test_malformed_cached_structured_payload_is_evicted_and_recomputed() -> None:
    class Store:
        namespace = "test"

        def __init__(self) -> None:
            self.evicted: list[str] = []

        def evict_local(self, key: str) -> None:
            self.evicted.append(key)

    class Cache:
        namespace = "test"

        def __init__(self) -> None:
            self.store = Store()

        def read(self, _identity: object, _type: object) -> _StructuredCacheRecord:
            return _StructuredCacheRecord(
                schema="mast-thin-controller-structured-v1",
                request_sha256="a" * 64,
                model_requested="openai/gpt-5.6-luna-20260709",
                model_returned="openai/gpt-5.6-luna-20260709",
                provider="OpenAI",
                usage={"cost": 0.0},
                latency_seconds=0.0,
                content="not JSON",
            )

        def write_deferred(self, *_args: object) -> None:
            pass

    calls = 0

    def provider(_body: object) -> tuple[dict[str, object], float]:
        nonlocal calls
        calls += 1
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.000001},
            "choices": [{"message": {"content": '{"ok": true}'}}],
        }, 0.01

    cache = Cache()
    result = _structured_call(
        {"messages": [{"role": "user", "content": "test"}], "max_tokens": 10},
        cache=cache,  # type: ignore[arg-type]
        budget=CostBudget(1.0),
        response_type=dict[str, object],
        fallback={},
        provider_call=provider,
    )

    assert result.payload == {"ok": True}
    assert result.cache_hit is False
    assert calls == 1
    assert len(cache.store.evicted) == 1


@pytest.mark.parametrize("payload_type", (_LeadPayload, _FinalPayload))
def test_strict_provider_schema_inlines_root_and_requires_every_field(
    payload_type: type[object],
) -> None:
    schema = _schema(payload_type, "test_schema")["json_schema"]["schema"]

    assert "$ref" not in schema
    assert set(schema["required"]) == set(schema["properties"])


@pytest.mark.parametrize(
    ("elapsed_ms", "expected_latency"), [(1, 0.001), (None, 0.0)]
)
def test_dispatched_structured_and_reader_failures_charge_reservations(
    elapsed_ms: int | None, expected_latency: float
) -> None:
    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    def provider(_body: object) -> tuple[dict[str, object], float]:
        failure = OpenRouterCallFailure(
            reason_code="timeout",
            http_status=None,
            elapsed_ms=1,
            dispatched=True,
            retryable=True,
        )
        failure.elapsed_ms = elapsed_ms
        raise failure

    from mast_retrieval.llm_cache import LLMResponseCache

    structured_budget = CostBudget(1.0)
    with pytest.raises(StructuredCallFailure):
        _structured_call(
            {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1},
            cache=LLMResponseCache(EmptyStore(), namespace="test"),
            budget=structured_budget,
            response_type=dict[str, object],
            fallback={},
            provider_call=provider,
        )
    assert structured_budget.provider_calls == 1
    assert structured_budget.spent_usd > 0

    case = CaseIdentity.from_text(qid="ru-10", language="ru", question="native")
    event = SearchEvent(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        search_query_sha256=__import__("hashlib")
        .sha256(case.question.encode())
        .hexdigest(),
        query=case.question,
        worker_id="round-zero",
        wave_index=0,
        original_query=True,
        purpose="round-zero-native-query",
    )
    result = SearchResult(event, (SourcePassage("doc-1", "p-1", "fact"),))
    reader_budget = CostBudget(1.0)
    diagnostics: list[dict[str, object]] = []
    reader = CachedLunaReaderBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=reader_budget,
        provider_call=provider,
        diagnostic_sink=diagnostics.append,
    )
    with pytest.raises(ExpectedResearchInterruption) as interrupted:
        reader.read_initial(case, result)
    assert interrupted.value.reason_code == "reader_provider_timeout"
    assert reader_budget.provider_calls == 1
    assert reader_budget.spent_usd > 0
    assert diagnostics[0]["outcome"] == "transport_failure"
    assert diagnostics[0]["budget_charge_usd"] == pytest.approx(reader_budget.spent_usd)
    assert diagnostics[0]["unknown_reserve_usd"] == pytest.approx(
        reader_budget.spent_usd
    )
    assert diagnostics[0]["latency_seconds"] == pytest.approx(expected_latency)


def test_researcher_synthesizes_only_after_host_recorded_quotes() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    quote = QuoteRecord("q-1", "doc-1", "p-1", "source fact", "observed fact")
    source = SourcePassage("doc-1", "p-1", "source fact")
    event = SearchEvent(
        "ar-684",
        "a" * 64,
        __import__("hashlib").sha256(b"focused").hexdigest(),
        "focused",
        "a-1",
        1,
        False,
        "resolve gap",
    )
    result = SearchResult(event, (source,))

    class Tools(_SearchCapacityTools):
        quotes = (quote,)

        def search(self, _query: str, _purpose: str) -> SearchResult:
            return result

        def read(
            self,
            _result: SearchResult,
            _focused: str,
            *,
            document_ids: tuple[str, ...],
        ) -> tuple[QuoteRecord, ...]:
            assert document_ids == ("doc-1",)
            return (quote,)

    calls: list[dict[str, object]] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        if len(calls) == 1:
            content = json.dumps(
                {
                    "queries": ["focused"],
                    "focused_question": "verify the gap",
                    "candidates": ["invented planning candidate"],
                }
            )
        elif len(calls) == 2:
            content = json.dumps(
                {"document_ids": ["doc-1"], "search_observation": "doc-1 may help"}
            )
        elif len(calls) == 3:
            content = json.dumps({"queries": [], "focused_question": ""})
        else:
            content = json.dumps(
                {
                    "candidates": ["validated candidate"],
                    "uncertainty": [],
                    "remaining_gap": "",
                }
            )
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": content}}],
        }, 0.01

    case = CaseIdentity.from_text(
        qid="ar-684",
        language="ar",
        question="السؤال الأصلي الكامل",
    )
    researcher = LunaResearcherBackend(
        case=case,
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )
    report = researcher.research(
        (case.qid, case.question_sha256),
        ResearchAssignment("assignment", 1, "Find the fact", ()),
        Tools(),
    )

    assert report.candidates == ("validated candidate",)
    assert "invented planning candidate" not in report.candidates
    assert len(calls) == 4
    assert all(case.question in str(call["messages"]) for call in calls)
    assert "source fact" in str(calls[1]["messages"])
    assert "invented planning candidate" not in str(calls[1]["messages"])
    assert "doc-1 may help" in str(calls[2]["messages"])


def test_researcher_reviews_all_search_snippets_and_reads_rank_seven() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    class Search:
        def search(self, _case: CaseIdentity, event: SearchEvent) -> SearchResult:
            return SearchResult(
                event,
                tuple(
                    SourcePassage(
                        f"doc-{rank}",
                        f"passage-{rank}",
                        "target clue" if rank == 7 else f"unrelated clue {rank}",
                    )
                    for rank in range(1, 11)
                ),
            )

    class Reader:
        def __init__(self) -> None:
            self.read_ids: list[tuple[str, ...]] = []
            self.read_questions: list[str] = []

        def read_document(
            self,
            _case_identity: tuple[str, str],
            result: SearchResult,
            focused_question: str,
        ) -> tuple[QuoteRecord, ...]:
            self.read_ids.append(tuple(p.document_id for p in result.passages))
            self.read_questions.append(focused_question)
            return (
                QuoteRecord(
                    "quote-7", "doc-7", "passage-7", "target clue", "target fact"
                ),
            )

    responses = [
        {"queries": ["focused query"], "focused_question": "find target"},
        {
            "document_ids": ["doc-7"],
            "focused_question": "extract the target fact",
            "search_observation": "rank seven matches",
        },
        {"queries": []},
        {"candidates": ["target"], "remaining_gap": ""},
    ]
    calls: list[dict[str, object]] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [
                {"message": {"content": json.dumps(responses[len(calls) - 1])}}
            ],
        }, 0.01

    case = CaseIdentity.from_text(qid="hi-354", language="hi", question="प्रश्न")
    assignment = ResearchAssignment("focused", 1, "Find the target", ())
    reader = Reader()
    tools = WorkerTools(
        search=Search(),
        reader=reader,
        case=case,
        assignment=assignment,
        max_searches=3,
        max_reads=3,
        source_registry={},
        seen_query_keys={case.question},
        read_usage={
            "total_reads": 0,
            "backend_calls": 0,
            "worker_invocations": 0,
            "cache_hits": 0,
        },
        read_cache={},
        max_total_reads=10,
    )
    researcher = LunaResearcherBackend(
        case=case,
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    report = researcher.research((case.qid, case.question_sha256), assignment, tools)

    assert all(f"doc-{rank}" in str(calls[1]["messages"]) for rank in range(1, 11))
    assert "target clue" in str(calls[1]["messages"])
    assert reader.read_ids == [("doc-7",)]
    assert reader.read_questions == ["extract the target fact"]
    assert tools.quotes[0].document_id == "doc-7"
    assert report.candidates == ("target",)


@pytest.mark.parametrize(
    "invalid_choice",
    [
        {"document_ids": ["missing"]},
        {"document_ids": ["doc-1", "doc-1"]},
        {"document_ids": ["doc-1", "doc-2"]},
        {"document_ids": ["doc-2"], "focused_question": "Full original question"},
    ],
)
def test_invalid_read_choice_is_repaired_without_new_search(
    invalid_choice: dict[str, object],
) -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    class Tools(_SearchCapacityTools):
        quotes: tuple[QuoteRecord, ...] = ()
        queries_tried: tuple[str, ...] = ()

        def __init__(self) -> None:
            self.searches = 0
            self.read_ids: list[tuple[str, ...]] = []

        def search(self, _query: str, _purpose: str) -> SearchResult:
            self.searches += 1
            return SearchResult(
                SearchEvent("de-1", "a" * 64, "b" * 64, "focused", "a", 1, False),
                (
                    SourcePassage("doc-1", "p-1", "first clue"),
                    SourcePassage("doc-2", "p-2", "target clue"),
                ),
            )

        def read(
            self,
            _result: SearchResult,
            _focused: str,
            *,
            document_ids: tuple[str, ...],
        ) -> tuple[QuoteRecord, ...]:
            self.read_ids.append(document_ids)
            return ()

    case = CaseIdentity.from_text(
        qid="de-1", language="de", question="Full original question"
    )
    responses = [
        {"queries": ["focused"], "focused_question": "find target"},
        invalid_choice,
        {"document_ids": ["doc-2"], "focused_question": "find target"},
        {"queries": []},
    ]
    calls: list[dict[str, object]] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [
                {"message": {"content": json.dumps(responses[len(calls) - 1])}}
            ],
        }, 0.01

    tools = Tools()
    researcher = LunaResearcherBackend(
        case=case,
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        max_read_documents=1,
        provider_call=provider,
    )
    researcher.research(
        (case.qid, case.question_sha256),
        ResearchAssignment("a", 1, "Find target", ()),
        tools,
    )

    assert tools.searches == 1
    assert tools.read_ids == [("doc-2",)]
    assert researcher.provider_calls == 4
    assert "previous document choice was invalid" in str(calls[2]["messages"]).lower()


def test_empty_read_choice_does_not_open_ranked_documents() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    class Tools(_SearchCapacityTools):
        quotes: tuple[QuoteRecord, ...] = ()
        queries_tried: tuple[str, ...] = ()
        reads = 0

        def search(self, _query: str, _purpose: str) -> SearchResult:
            return SearchResult(
                SearchEvent("de-1", "a" * 64, "b" * 64, "focused", "a", 1, False),
                (SourcePassage("doc-1", "p-1", "unrelated clue"),),
            )

        def read(self, *_args: object, **_kwargs: object) -> tuple[QuoteRecord, ...]:
            self.reads += 1
            return ()

    responses = [
        {"queries": ["focused"], "focused_question": "find target"},
        {"document_ids": [], "search_observation": "no useful result"},
    ]
    calls = 0

    def provider(_body: object) -> tuple[dict[str, object], float]:
        nonlocal calls
        calls += 1
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": json.dumps(responses[calls - 1])}}],
        }, 0.01

    case = CaseIdentity.from_text(qid="de-1", language="de", question="Frage")
    tools = Tools()
    researcher = LunaResearcherBackend(
        case=case,
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        max_searches_per_assignment=1,
        provider_call=provider,
    )
    researcher.research(
        (case.qid, case.question_sha256),
        ResearchAssignment("a", 1, "Find target", ()),
        tools,
    )

    assert tools.reads == 0
    assert calls == 2


def test_fallback_plan_stops_after_failed_document_selection() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    class Tools(_SearchCapacityTools):
        quotes: tuple[QuoteRecord, ...] = ()
        queries_tried: tuple[str, ...] = ()

        def __init__(self) -> None:
            self.searches = 0

        def search(self, query: str, _purpose: str) -> SearchResult:
            self.searches += 1
            return SearchResult(
                SearchEvent("de-1", "a" * 64, "b" * 64, query, "a", 1, False),
                (SourcePassage("doc-1", "p-1", "possible evidence"),),
            )

        def read(self, *_args: object, **_kwargs: object) -> tuple[QuoteRecord, ...]:
            raise AssertionError("invalid selection must not read")

    responses = [
        "not-json",  # fallback plan still performs its one focused search
        "not-json",  # selection
        "not-json",  # selection repair
        '{"queries":["unexpected second search"]}',
    ]
    calls = 0

    def provider(_body: object) -> tuple[dict[str, object], float]:
        nonlocal calls
        content = responses[min(calls, len(responses) - 1)]
        calls += 1
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": content}}],
        }, 0.01

    case = CaseIdentity.from_text(qid="de-1", language="de", question="Frage")
    tools = Tools()
    researcher = LunaResearcherBackend(
        case=case,
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    researcher.research(
        (case.qid, case.question_sha256),
        ResearchAssignment("a", 1, "Find evidence", ()),
        tools,
    )

    assert tools.searches == 1


def test_empty_search_skips_document_selection_call() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    class Tools(_SearchCapacityTools):
        quotes: tuple[QuoteRecord, ...] = ()
        queries_tried: tuple[str, ...] = ()

        def search(self, query: str, _purpose: str) -> SearchResult:
            return SearchResult(
                SearchEvent("de-1", "a" * 64, "b" * 64, query, "a", 1, False),
                (),
            )

        def read(self, *_args: object, **_kwargs: object) -> tuple[QuoteRecord, ...]:
            raise AssertionError("empty search must not read")

    call_names: list[str] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        name = body["response_format"]["json_schema"]["name"]
        call_names.append(name)
        if name == "mast_thin_research_next_action":
            content = (
                '{"queries":["focused"],"focused_question":"find target"}'
                if call_names.count(name) == 1
                else '{"queries":[]}'
            )
        else:
            content = "{}"
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": content}}],
        }, 0.01

    case = CaseIdentity.from_text(qid="de-1", language="de", question="Frage")
    researcher = LunaResearcherBackend(
        case=case,
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    researcher.research(
        (case.qid, case.question_sha256),
        ResearchAssignment("a", 1, "Find target", ()),
        Tools(),
    )

    assert "mast_thin_read_selection" not in call_names


def test_failed_document_selection_keeps_model_cost_and_reason() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    class Tools(_SearchCapacityTools):
        quotes: tuple[QuoteRecord, ...] = ()
        queries_tried: tuple[str, ...] = ()

        def search(self, query: str, _purpose: str) -> SearchResult:
            return SearchResult(
                SearchEvent("de-1", "a" * 64, "b" * 64, query, "a", 1, False),
                (SourcePassage("doc-1", "p-1", "possible evidence"),),
            )

        def read(self, *_args: object, **_kwargs: object) -> tuple[QuoteRecord, ...]:
            raise AssertionError("failed selection must not read")

    planning_calls = 0

    def provider(body: object) -> tuple[dict[str, object], float]:
        nonlocal planning_calls
        assert isinstance(body, dict)
        name = body["response_format"]["json_schema"]["name"]
        if name == "mast_thin_read_selection":
            raise RuntimeError("provider unavailable")
        planning_calls += 1
        content = (
            '{"queries":["focused"],"focused_question":"find target"}'
            if planning_calls == 1
            else '{"queries":[]}'
        )
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": content}}],
        }, 0.01

    case = CaseIdentity.from_text(qid="de-1", language="de", question="Frage")
    budget = CostBudget(1.0)
    researcher = LunaResearcherBackend(
        case=case,
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=budget,
        provider_call=provider,
    )

    researcher.research(
        (case.qid, case.question_sha256),
        ResearchAssignment("a", 1, "Find target", ()),
        Tools(),  # type: ignore[arg-type]
    )

    assert researcher.provider_calls == budget.provider_calls
    assert researcher.cost_usd == budget.spent_usd
    assert researcher.interruption_codes == ["provider_transport_error"]


def test_selection_cache_rejects_unknown_document_before_use() -> None:
    class Store:
        def __init__(self) -> None:
            self.evicted: list[str] = []

        def evict_local(self, key: str) -> None:
            self.evicted.append(key)

    class Cache:
        namespace = "test"

        def __init__(self) -> None:
            self.store = Store()
            self.writes = 0

        def read(self, _identity: object, _type: object) -> _StructuredCacheRecord:
            return _StructuredCacheRecord(
                schema="mast-thin-read-selection-v2",
                request_sha256="a" * 64,
                model_requested="openai/gpt-5.6-luna-20260709",
                model_returned="openai/gpt-5.6-luna-20260709",
                provider="OpenAI",
                usage={"cost": 0.0001},
                latency_seconds=0.1,
                content=json.dumps({"document_ids": ["missing"]}),
            )

        def write_deferred(self, *_args: object) -> None:
            self.writes += 1

    provider_calls = 0

    def provider(_body: object) -> tuple[dict[str, object], float]:
        nonlocal provider_calls
        provider_calls += 1
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": '{"document_ids":["doc-7"]}'}}],
        }, 0.01

    cache = Cache()
    result = _structured_call(
        {"model": "openai/gpt-5.6-luna-20260709", "messages": []},
        cache=cache,  # type: ignore[arg-type]
        budget=CostBudget(1.0),
        response_type=_ReadSelectionPayload,
        fallback=_ReadSelectionPayload(),
        provider_call=provider,
        cache_schema="mast-thin-read-selection-v2",
        validate_payload=lambda payload: payload.document_ids == ("doc-7",),
    )

    assert result.payload.document_ids == ("doc-7",)
    assert result.cache_hit is False
    assert provider_calls == 1
    assert len(cache.store.evicted) == 1
    assert cache.writes == 1


def test_adaptive_researcher_recovers_from_repeated_query_action() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    class Search:
        calls: list[str] = []

        def search(self, _case: object, event: SearchEvent) -> SearchResult:
            self.calls.append(event.query)
            return SearchResult(
                event,
                (SourcePassage("doc-1", "p-1", "supported fact"),),
            )

    class Reader:
        def read_document(
            self,
            _case_identity: object,
            _result: object,
            _focused_question: str,
        ) -> tuple[QuoteRecord, ...]:
            return (
                QuoteRecord(
                    "q-1",
                    "doc-1",
                    "p-1",
                    "supported fact",
                    "A supported observation",
                ),
            )

    responses = [
        {"queries": ["focused query"], "focused_question": "verify"},
        {"document_ids": ["doc-1"], "search_observation": "doc-1 is relevant"},
        {"queries": ["focused query"], "focused_question": "verify again"},
        {"queries": [], "focused_question": ""},
        {
            "candidates": ["supported candidate"],
            "uncertainty": [],
            "remaining_gap": "",
        },
    ]
    calls: list[dict[str, object]] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        content = json.dumps(responses[len(calls) - 1])
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": content}}],
        }, 0.01

    case = CaseIdentity.from_text(qid="de-1", language="de", question="Frage")
    assignment = ResearchAssignment("a", 1, "Resolve evidence", ())
    search = Search()
    tools = WorkerTools(
        search=search,
        reader=Reader(),
        case=case,
        assignment=assignment,
        max_searches=3,
        max_reads=3,
        source_registry={},
        seen_query_keys={"frage"},
        read_usage={
            "total_reads": 0,
            "backend_calls": 0,
            "worker_invocations": 0,
            "cache_hits": 0,
        },
        read_cache={},
        max_total_reads=10,
    )
    researcher = LunaResearcherBackend(
        case=case,
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    report = researcher.research((case.qid, case.question_sha256), assignment, tools)

    assert search.calls == ["focused query"]
    assert report.candidates == ("supported candidate",)
    assert "already attempted" in str(calls[3]["messages"])


def test_zero_query_assignment_still_synthesizes_accepted_context() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    class Tools(_SearchCapacityTools):
        quotes: tuple[QuoteRecord, ...] = ()
        queries_tried: tuple[str, ...] = ()

        def search(self, *_args: object) -> SearchResult:
            raise AssertionError("zero-query decision must not search")

        def read(self, *_args: object) -> tuple[QuoteRecord, ...]:
            raise AssertionError("zero-query decision must not read")

    context = QuoteRecord(
        "context-1",
        "doc-1",
        "p-1",
        "accepted context fact",
        "Context resolves the assignment",
    )
    responses = [
        {"queries": [], "focused_question": ""},
        {
            "candidates": ["resolved from context"],
            "uncertainty": [],
            "remaining_gap": "",
        },
    ]
    calls: list[dict[str, object]] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [
                {"message": {"content": json.dumps(responses[len(calls) - 1])}}
            ],
        }, 0.01

    case = CaseIdentity.from_text(qid="de-2", language="de", question="Frage")
    assignment = ResearchAssignment("a", 1, "Resolve from context", (context,))
    researcher = LunaResearcherBackend(
        case=case,
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    report = researcher.research((case.qid, case.question_sha256), assignment, Tools())

    assert len(calls) == 2
    assert "accepted context fact" in str(calls[1]["messages"])
    assert report.candidates == ("resolved from context",)


def test_no_quotes_reports_no_evidence_without_synthesis_call() -> None:
    case = CaseIdentity.from_text(qid="de-empty", language="de", question="Frage")
    assignment = ResearchAssignment("a", 1, "Find the fact", ())
    result = SearchResult(
        SearchEvent("de-empty", "a" * 64, "b" * 64, "focused", "a", 1, False),
        (SourcePassage("doc-1", "p-1", "a possible clue"),),
    )
    tools = SimpleNamespace(
        searches_remaining=1,
        quotes=(),
        queries_tried=(),
        search=lambda *_args: result,
        read=lambda *_args, **_kwargs: pytest.fail("no documents were selected"),
    )
    provider, calls = _lead_provider(
        [
            {"queries": ["focused"], "focused_question": "Find the fact"},
            {
                "document_ids": [],
                "focused_question": "",
                "search_observation": "No relevant evidence in the snippets.",
            },
        ]
    )
    researcher = LunaResearcherBackend(
        case=case,
        cache=_lead_empty_cache(),
        budget=CostBudget(1.0),
        provider_call=provider,
        max_searches_per_assignment=1,
    )

    report = researcher.research(
        (case.qid, case.question_sha256), assignment, tools
    )

    assert [
        call["response_format"]["json_schema"]["name"] for call in calls
    ] == ["mast_thin_research_next_action", "mast_thin_read_selection"]
    assert report.candidates == ()
    assert report.uncertainty == (
        "No validated source evidence was collected for this assignment.",
    )
    assert report.remaining_gap == assignment.objective


def test_finalizer_failure_never_copies_multilingual_candidate_to_fallback() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    def fail(_body: object) -> tuple[dict[str, object], float]:
        raise RuntimeError("provider unavailable")

    case = CaseIdentity.from_text(qid="hi-1", language="hi", question="प्रश्न")
    initial = InitialReport(case.qid, case.question_sha256, (), "")
    report = ResearchReport(
        case.qid,
        case.question_sha256,
        "a",
        1,
        (),
        ("हिंदी उत्तर",),
        (),
        (),
        (),
        (),
        (),
        "",
        0,
    )
    finalizer = LunaFinalizerBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=fail,
    )

    answer = finalizer.finalize(case, initial, (report,), "lead_finalized")

    assert answer.answer.startswith("Best-effort answer unavailable")
    assert "हिंदी" not in answer.answer
    assert "English synthesis" in answer.uncertainty


def test_lead_assignment_ids_include_the_next_wave() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    def provider(_body: object) -> tuple[dict[str, object], float]:
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "action": "research",
                                "assignments": [
                                    {
                                        "assignment_id": "same-gap",
                                        "objective": (
                                            "Verify the unresolved journal date"
                                        ),
                                        "context_quote_ids": [],
                                    }
                                ],
                                "unresolved_gaps": ["The journal date is unresolved."],
                            }
                        )
                    }
                }
            ],
        }, 0.01

    lead = LunaLeadBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )
    case = CaseIdentity.from_text(qid="ru-10", language="ru", question="native")
    initial = InitialReport(case.qid, case.question_sha256, (), "")
    first = lead.decide(case, initial, (), 10)
    prior = ResearchReport(
        case.qid,
        case.question_sha256,
        "prior-w1-1",
        1,
        (),
        (),
        (),
        (),
        (),
        (),
        (),
        "gap",
        1,
    )
    second = lead.decide(case, initial, (prior,), 10)

    assert isinstance(first, LeadDecision)
    assert isinstance(second, LeadDecision)
    assert first.assignments[0].assignment_id == "same-gap-w1-1"
    assert second.assignments[0].assignment_id == "same-gap-w2-1"


@pytest.mark.parametrize(
    "objective",
    ("bad\nobjective", "x" * 1025, "Investigate native question now"),
)
@pytest.mark.parametrize("remaining_searches", (10, 0))
def test_lead_rejects_uncacheable_assignment_objective(
    objective: str, remaining_searches: int
) -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class Store:
        namespace = "test"

        def __init__(self) -> None:
            self.writes = 0

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            self.writes += 1
            return True

        def evict_local(self, _key: str) -> None:
            return None

    def provider(_body: object) -> tuple[dict[str, object], float]:
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "action": "research",
                                "assignments": [
                                    {
                                        "assignment_id": "a",
                                        "objective": objective,
                                        "context_quote_ids": [],
                                    }
                                ],
                                "unresolved_gaps": [
                                    "The requested evidence is unresolved."
                                ],
                            }
                        )
                    }
                }
            ],
        }, 0.01

    case = CaseIdentity.from_text(
        qid="de-1", language="de", question="Native Question"
    )
    store = Store()
    lead = LunaLeadBackend(
        cache=LLMResponseCache(store, namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    decision = lead.decide(
        case, InitialReport(case.qid, case.question_sha256, (), ""), (),
        remaining_searches,
    )

    assert decision.action == "finalize"
    assert decision.assignments == ()
    assert store.writes == 0


@pytest.mark.parametrize(
    "content",
    (
        "not-json",
        json.dumps(
            {
                "action": "finalize",
                "assignments": [],
                "unresolved_gaps": ["The requested fact is still unsupported."],
            }
        ),
    ),
)
def test_lead_repairs_or_finalizes_an_unresolved_case(content: str) -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    def provider(_body: object) -> tuple[dict[str, object], float]:
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": content}}],
        }, 0.01

    lead = LunaLeadBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )
    case = CaseIdentity.from_text(qid="hi-2", language="hi", question="प्रश्न")
    initial = InitialReport(case.qid, case.question_sha256, (), "")

    decision = lead.decide(case, initial, (), 10)

    assert decision.action == "finalize"
    assert decision.assignments == ()
    assert decision.stop_basis == "best_effort_no_promising_search"


def test_lead_accepts_only_evidence_backed_supported_stop() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    def provider(_body: object) -> tuple[dict[str, object], float]:
        content = json.dumps(
            {
                "action": "finalize",
                "assignments": [],
                "unresolved_gaps": [],
                "stop_basis": "supported",
                "selected_candidate": "Time Window",
                "support_quote_ids": ["q-1"],
                "conflict_quote_ids": [],
                "comparison_rationale": "The quoted track list directly names it.",
            }
        )
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": content}}],
        }, 0.01

    case = CaseIdentity.from_text(qid="de-3", language="de", question="Frage")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (QuoteRecord("q-1", "d-1", "p-1", "Time Window", "Track 10"),),
        "Track 10",
    )
    lead = LunaLeadBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    decision = lead.decide(case, initial, (), 10)

    assert decision.action == "finalize"


def test_lead_does_not_veto_finalization_for_a_reported_secondary_gap() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    def provider(_body: object) -> tuple[dict[str, object], float]:
        payload = {
            "action": "finalize",
            "assignments": [],
            "unresolved_gaps": [],
            "stop_basis": "supported",
            "selected_candidate": "Candidate A",
            "support_quote_ids": ["q-1"],
            "conflict_quote_ids": [],
            "comparison_rationale": (
                "The source directly supports the requested answer."
            ),
        }
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": json.dumps(payload)}}],
        }, 0.01

    case = CaseIdentity.from_text(qid="de-6", language="de", question="Frage")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (QuoteRecord("q-1", "d-1", "p-1", "Candidate A", "Answer"),),
        "Answer",
    )
    report = ResearchReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        assignment_id="a",
        wave_index=1,
        quotes=(),
        candidates=("Candidate A",),
        contradictions=(),
        assumptions=(),
        uncertainty=(),
        queries_tried=(),
        document_ids=(),
        remaining_gap="",
        searches_used=1,
        candidate_assessments=(
            CandidateAssessment(
                candidate="Candidate A",
                support_quote_ids=("q-1",),
                missing_links=(
                    "A secondary descriptive clue is not independently stated.",
                ),
                rationale="The direct answer quote is present.",
            ),
        ),
    )
    lead = LunaLeadBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    decision = lead.decide(case, initial, (report,), 10)

    assert decision.action == "finalize"
    assert decision.assignments == ()
    assert decision.stop_basis == "supported"
    assert decision.support_quote_ids == ("q-1",)
    assert lead.decision_rejection_reasons == []


def test_lead_drops_one_invalid_quote_without_starting_recovery_wave() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    calls: list[object] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        calls.append(body)
        payload = {
            "action": "finalize",
            "assignments": [],
            "unresolved_gaps": [],
            "stop_basis": "supported",
            "selected_candidate": "Candidate A",
            "support_quote_ids": [
                "q-1",
                "q-2",
                "q-3",
                "q-4",
                "q-5",
                "q-6",
                "q-7",
                "q-hallucinated",
            ],
            "conflict_quote_ids": [],
            "comparison_rationale": "The accepted quotes directly support the answer.",
        }
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": json.dumps(payload)}}],
        }, 0.01

    case = CaseIdentity.from_text(qid="ru-10", language="ru", question="Вопрос")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        tuple(
            QuoteRecord(
                f"q-{index}", "d-1", f"p-{index}", "Candidate A", f"Evidence {index}"
            )
            for index in range(1, 8)
        ),
        "Evidence supports Candidate A.",
    )
    lead = LunaLeadBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    decision = lead.decide(case, initial, (), 10)

    assert decision.action == "finalize"
    assert decision.stop_basis == "best_effort_no_promising_search"
    assert decision.selected_candidate == ""
    assert decision.support_quote_ids == tuple(f"q-{index}" for index in range(1, 8))
    assert decision.conflict_quote_ids == ()
    assert any("best effort" in gap for gap in decision.unresolved_gaps)
    assert "unsupported_quote_reference" in lead.decision_rejection_reasons
    assert (
        "unsupported_quote_reference_repair_failed"
        in lead.decision_rejection_reasons
    )
    assert len(calls) == 2
    assert isinstance(calls[1], dict)
    repair_text = json.dumps(calls[1]["messages"], ensure_ascii=False)
    assert "bounded finalize repair" in repair_text
    assert "q-hallucinated" not in repair_text


def test_lead_does_not_match_candidate_labels_in_host_code() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    def provider(_body: object) -> tuple[dict[str, object], float]:
        payload = {
            "action": "finalize",
            "assignments": [],
            "unresolved_gaps": [],
            "stop_basis": "supported",
            "selected_candidate": "Candidate",
            "support_quote_ids": ["q-1"],
            "conflict_quote_ids": [],
            "comparison_rationale": (
                "The source directly supports the requested answer."
            ),
        }
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": json.dumps(payload)}}],
        }, 0.01

    case = CaseIdentity.from_text(qid="de-7", language="de", question="Frage")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (QuoteRecord("q-1", "d-1", "p-1", "Candidate", "Answer"),),
        "Answer",
    )
    report = ResearchReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        assignment_id="a",
        wave_index=1,
        quotes=(),
        candidates=("Candidate One",),
        contradictions=(),
        assumptions=(),
        uncertainty=(),
        queries_tried=(),
        document_ids=(),
        remaining_gap="",
        searches_used=1,
        candidate_assessments=(
            CandidateAssessment(candidate="Candidate One", support_quote_ids=("q-1",)),
        ),
    )
    lead = LunaLeadBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    decision = lead.decide(case, initial, (report,), 10)

    assert decision.action == "finalize"
    assert decision.assignments == ()
    assert decision.stop_basis == "supported"
    assert decision.support_quote_ids == ("q-1",)
    assert lead.decision_rejection_reasons == []


def test_lead_preserves_finalization_when_report_contains_a_conflict() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    def provider(_body: object) -> tuple[dict[str, object], float]:
        payload = {
            "action": "finalize",
            "assignments": [],
            "unresolved_gaps": [],
            "stop_basis": "supported",
            "selected_candidate": "Candidate A",
            "support_quote_ids": ["q-1"],
            "conflict_quote_ids": [],
            "comparison_rationale": "Candidate A appears plausible.",
        }
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": json.dumps(payload)}}],
        }, 0.01

    case = CaseIdentity.from_text(qid="de-5", language="de", question="Frage")
    q1 = QuoteRecord("q-1", "d-1", "p-1", "Candidate A", "Possible title")
    q2 = QuoteRecord("q-2", "d-2", "p-2", "Different journal", "Conflict")
    report = ResearchReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        assignment_id="a",
        wave_index=1,
        quotes=(q2,),
        candidates=("Candidate A",),
        contradictions=("The journal does not match.",),
        assumptions=(),
        uncertainty=(),
        queries_tried=(),
        document_ids=("d-2",),
        remaining_gap="Resolve the journal conflict.",
        searches_used=1,
        candidate_assessments=(
            CandidateAssessment(
                candidate="Candidate A",
                support_quote_ids=("q-1",),
                conflict_quote_ids=("q-2",),
                missing_links=("The requested journal relationship is unresolved.",),
                rationale="The title is plausible but conflicted.",
            ),
        ),
    )
    lead = LunaLeadBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    decision = lead.decide(
        case,
        InitialReport(case.qid, case.question_sha256, (q1,), "Possible title"),
        (report,),
        10,
    )

    assert decision.action == "finalize"
    assert decision.assignments == ()
    assert decision.stop_basis == "supported"
    assert decision.support_quote_ids == ("q-1",)
    assert lead.decision_rejection_reasons == []


def test_lead_prompt_receives_unresolved_needs_outside_truncated_summary() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    calls: list[dict[str, object]] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": "not-json"}}],
        }, 0.01

    case = CaseIdentity.from_text(qid="sw-2", language="sw", question="Swali")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (),
        "x" * 2000,
        unresolved_needs=("Verify the funding relationship.",),
    )
    lead = LunaLeadBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    lead.decide(case, initial, (), 10)

    assert "Verify the funding relationship." in str(calls[0]["messages"])


def test_lead_allows_honest_best_effort_stop_with_named_gaps() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    def provider(_body: object) -> tuple[dict[str, object], float]:
        content = json.dumps(
            {
                "action": "finalize",
                "assignments": [],
                "unresolved_gaps": ["The distance clue remains unresolved."],
                "stop_basis": "best_effort_no_promising_search",
                "selected_candidate": "The Aspen Institute",
                "support_quote_ids": ["q-1"],
                "conflict_quote_ids": [],
                "comparison_rationale": "No remaining focused search has clear value.",
            }
        )
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": content}}],
        }, 0.01

    case = CaseIdentity.from_text(qid="ml-3", language="ml", question="ചോദ്യം")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (QuoteRecord("q-1", "d-1", "p-1", "The Aspen Institute", "Candidate"),),
        "Candidate",
    )
    lead = LunaLeadBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    decision = lead.decide(case, initial, (), 10)

    assert decision.action == "finalize"
    assert decision.unresolved_gaps == ("The distance clue remains unresolved.",)


def test_lead_provider_failure_finalizes_with_explicit_uncertainty() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    def provider(_body: object) -> tuple[dict[str, object], float]:
        raise RuntimeError("provider unavailable")

    case = CaseIdentity.from_text(qid="sw-1", language="sw", question="Swali")
    lead = LunaLeadBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    decision = lead.decide(
        case,
        InitialReport(case.qid, case.question_sha256, (), ""),
        (),
        10,
    )

    assert decision.action == "finalize"
    assert decision.assignments == ()
    assert decision.stop_basis == "budget_or_interruption"
    assert decision.unresolved_gaps == ("Lead decision was interrupted.",)
    assert lead.provider_calls == 1
    assert lead.cost_usd == lead.budget.spent_usd
    assert lead.interruption_codes == ["provider_transport_error"]


def test_lead_budget_exhaustion_stops_before_fallback_research() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    def provider(_body: object) -> tuple[dict[str, object], float]:
        raise AssertionError("budget failure must not dispatch")

    case = CaseIdentity.from_text(qid="sw-1", language="sw", question="Swali")
    lead = LunaLeadBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(0.000001),
        provider_call=provider,
    )

    with pytest.raises(ExpectedResearchInterruption) as interrupted:
        lead.decide(case, InitialReport(case.qid, case.question_sha256, (), ""), (), 10)

    assert interrupted.value.reason_code == "budget_exhausted"
    assert lead.provider_calls == 0


def test_researcher_budget_exhaustion_does_not_search() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    class NoSearchTools(_SearchCapacityTools):
        quotes: tuple[QuoteRecord, ...] = ()
        queries_tried: tuple[str, ...] = ()

        def search(self, *_args: object) -> SearchResult:
            raise AssertionError("exhausted budget must not start retrieval")

    case = CaseIdentity.from_text(qid="sw-1", language="sw", question="Swali")
    researcher = LunaResearcherBackend(
        case=case,
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(0.000001),
    )

    with pytest.raises(ExpectedResearchInterruption) as interrupted:
        researcher.research(
            (case.qid, case.question_sha256),
            ResearchAssignment("a", 1, "Find evidence", ()),
            NoSearchTools(),  # type: ignore[arg-type]
        )

    assert interrupted.value.reason_code == "budget_exhausted"


def test_finalizer_repairs_declared_non_english_answer() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    calls: list[dict[str, object]] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        payload = (
            {
                "answer": "Der Titel ist Time Window.",
                "citation_ids": ["q-1"],
                "uncertainty": "",
                "language": "de",
            }
            if len(calls) == 1
            else {
                "answer": "The title is Time Window.",
                "citation_ids": ["q-1"],
                "uncertainty": "",
                "language": "en",
            }
        )
        return {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {"cost": 0.0001},
            "choices": [{"message": {"content": json.dumps(payload)}}],
        }, 0.01

    case = CaseIdentity.from_text(qid="de-4", language="de", question="Frage")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (QuoteRecord("q-1", "d-1", "p-1", "Time Window", "Track title"),),
        "Track title",
    )
    finalizer = LunaFinalizerBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    answer = finalizer.finalize(case, initial, (), "lead_finalized")

    assert len(calls) == 2
    assert answer.answer == "The title is Time Window."


def test_lead_aggregates_duplicate_assessments_with_split_support() -> None:
    case = CaseIdentity.from_text(qid="de-stop-1", language="de", question="Frage")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (
            QuoteRecord("q-1", "d-1", "p-1", "Candidate A", "first link"),
            QuoteRecord("q-2", "d-2", "p-2", "Candidate A", "second link"),
        ),
        "Both links are available.",
    )
    reports = (
        ResearchReport(
            qid=case.qid,
            case_question_sha256=case.question_sha256,
            assignment_id="a-1",
            wave_index=1,
            quotes=(),
            candidates=("Candidate A",),
            contradictions=(),
            assumptions=(),
            uncertainty=(),
            queries_tried=(),
            document_ids=(),
            remaining_gap="",
            searches_used=1,
            candidate_assessments=(
                CandidateAssessment(
                    "Candidate A", support_quote_ids=("q-1",), rationale="first"
                ),
            ),
        ),
        ResearchReport(
            qid=case.qid,
            case_question_sha256=case.question_sha256,
            assignment_id="a-2",
            wave_index=2,
            quotes=(),
            candidates=("Candidate A",),
            contradictions=(),
            assumptions=(),
            uncertainty=(),
            queries_tried=(),
            document_ids=(),
            remaining_gap="",
            searches_used=1,
            candidate_assessments=(
                CandidateAssessment(
                    "Candidate A", support_quote_ids=("q-2",), rationale="second"
                ),
            ),
        ),
    )
    provider, calls = _lead_provider(
        [
            {
                "action": "finalize",
                "assignments": [],
                "unresolved_gaps": [],
                "stop_basis": "supported",
                "selected_candidate": "Candidate A",
                "support_quote_ids": ["q-1", "q-2"],
                "conflict_quote_ids": [],
                "comparison_rationale": "Both links identify Candidate A.",
            }
        ]
    )
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    decision = lead.decide(case, initial, reports, 10)

    assert decision.action == "finalize"
    assert decision.stop_basis == "supported"
    assert decision.support_quote_ids == ("q-1", "q-2")
    assert len(calls) == 1


def test_lead_does_not_override_model_stop_for_sibling_conflict() -> None:
    case = CaseIdentity.from_text(qid="de-stop-2", language="de", question="Frage")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (
            QuoteRecord("q-1", "d-1", "p-1", "Candidate A", "support"),
            QuoteRecord("q-2", "d-2", "p-2", "Candidate A", "conflict"),
        ),
        "Candidate A has conflicting evidence.",
    )
    reports = (
        ResearchReport(
            qid=case.qid,
            case_question_sha256=case.question_sha256,
            assignment_id="a-1",
            wave_index=1,
            quotes=(),
            candidates=("Candidate A",),
            contradictions=(),
            assumptions=(),
            uncertainty=(),
            queries_tried=(),
            document_ids=(),
            remaining_gap="",
            searches_used=1,
            candidate_assessments=(
                CandidateAssessment(
                    "Candidate A", support_quote_ids=("q-1",), rationale="support"
                ),
            ),
        ),
        ResearchReport(
            qid=case.qid,
            case_question_sha256=case.question_sha256,
            assignment_id="a-2",
            wave_index=2,
            quotes=(),
            candidates=("Candidate A",),
            contradictions=(),
            assumptions=(),
            uncertainty=(),
            queries_tried=(),
            document_ids=(),
            remaining_gap="",
            searches_used=1,
            candidate_assessments=(
                CandidateAssessment(
                    "Candidate A",
                    conflict_quote_ids=("q-2",),
                    rationale="conflict",
                ),
            ),
        ),
    )
    provider, calls = _lead_provider(
        [
            {
                "action": "finalize",
                "assignments": [],
                "unresolved_gaps": [],
                "stop_basis": "supported",
                "selected_candidate": "Candidate A",
                "support_quote_ids": ["q-1"],
                "conflict_quote_ids": [],
                "comparison_rationale": "The support quote is direct.",
            },
        ]
        * 2
    )
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    decision = lead.decide(case, initial, reports, 10)

    assert decision.action == "finalize"
    assert decision.stop_basis == "supported"
    assert decision.selected_candidate == "Candidate A"
    assert decision.support_quote_ids == ("q-1",)
    assert len(calls) == 1


def test_lead_allows_best_effort_stop_with_stale_gap_and_no_rationale() -> None:
    case = CaseIdentity.from_text(qid="de-stop-3", language="de", question="Frage")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (QuoteRecord("q-1", "d-1", "p-1", "Candidate A", "support"),),
        "Candidate A is available.",
    )
    provider, calls = _lead_provider(
        [
            {
                "action": "finalize",
                "assignments": [],
                "unresolved_gaps": ["A stale gap from an earlier wave."],
                "stop_basis": "best_effort_no_promising_search",
                "selected_candidate": "Candidate A",
                "support_quote_ids": ["q-1"],
                "conflict_quote_ids": [],
                "comparison_rationale": "",
            }
        ]
    )
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    decision = lead.decide(case, initial, (), 10)

    assert decision.action == "finalize"
    assert decision.stop_basis == "best_effort_no_promising_search"
    assert decision.unresolved_gaps == ("A stale gap from an earlier wave.",)
    assert len(calls) == 1


def test_lead_does_not_require_candidate_rationale_to_stop() -> None:
    case = CaseIdentity.from_text(qid="de-stop-4", language="de", question="Frage")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (QuoteRecord("q-1", "d-1", "p-1", "Candidate A", "support"),),
        "Candidate A is available.",
    )
    malformed = {
        "action": "finalize",
        "assignments": [],
        "unresolved_gaps": [],
        "stop_basis": "supported",
        "selected_candidate": "Candidate A",
        "support_quote_ids": ["q-1"],
        "conflict_quote_ids": [],
        "comparison_rationale": "",
    }
    provider, calls = _lead_provider([malformed, malformed])
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    decision = lead.decide(case, initial, (), 10)

    assert decision.action == "finalize"
    assert decision.stop_basis == "supported"
    assert decision.support_quote_ids == ("q-1",)
    assert len(calls) == 1


def test_lead_keeps_one_valid_citation_but_drops_unsupported_candidate() -> None:
    case = CaseIdentity.from_text(qid="de-stop-5", language="de", question="Frage")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (QuoteRecord("q-1", "d-1", "p-1", "Candidate A", "support"),),
        "Candidate A is available.",
    )
    malformed = {
        "action": "finalize",
        "assignments": [],
        "unresolved_gaps": [],
        "stop_basis": "supported",
        "selected_candidate": "Candidate A",
        "support_quote_ids": ["q-1", "q-hallucinated"],
        "conflict_quote_ids": [],
        "comparison_rationale": "Direct support.",
    }
    provider, calls = _lead_provider([malformed, malformed])
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    decision = lead.decide(case, initial, (), 10)

    assert decision.action == "finalize"
    assert decision.stop_basis == "best_effort_no_promising_search"
    assert decision.selected_candidate == ""
    assert decision.support_quote_ids == ("q-1",)
    assert "q-hallucinated" not in decision.support_quote_ids
    assert len(calls) == 2


def test_lead_requires_material_gap_before_research() -> None:
    case = CaseIdentity.from_text(qid="de-stop-6", language="de", question="Frage")
    provider, calls = _lead_provider(
        [
            {
                "action": "research",
                "assignments": [
                    {
                        "assignment_id": "same-gap",
                        "objective": "Find bounded evidence",
                        "context_quote_ids": [],
                    }
                ],
                "unresolved_gaps": [],
            }
        ]
    )
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    decision = lead.decide(
        case,
        InitialReport(case.qid, case.question_sha256, (), ""),
        (),
        10,
    )

    assert decision.action == "finalize"
    assert decision.stop_basis == "best_effort_no_promising_search"
    assert decision.assignments == ()
    assert len(calls) == 1


def test_lead_does_not_match_candidate_name_spellings_in_host_code() -> None:
    case = CaseIdentity.from_text(qid="de-stop-7", language="de", question="Frage")
    initial = InitialReport(
        case.qid,
        case.question_sha256,
        (QuoteRecord("q-1", "d-1", "p-1", "Candidate A B", "support"),),
        "Candidate A B is available.",
    )
    report = ResearchReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        assignment_id="a-1",
        wave_index=1,
        quotes=(),
        candidates=("Candidate A-B",),
        contradictions=(),
        assumptions=(),
        uncertainty=(),
        queries_tried=(),
        document_ids=(),
        remaining_gap="",
        searches_used=1,
        candidate_assessments=(
            CandidateAssessment(
                "Candidate A-B", support_quote_ids=("q-1",), rationale="support"
            ),
        ),
    )
    payload = {
        "action": "finalize",
        "assignments": [],
        "unresolved_gaps": [],
        "stop_basis": "supported",
        "selected_candidate": "Candidate A B",
        "support_quote_ids": ["q-1"],
        "conflict_quote_ids": [],
        "comparison_rationale": "The source is direct.",
    }
    provider, calls = _lead_provider([payload, payload])
    lead = LunaLeadBackend(
        cache=_lead_empty_cache(), budget=CostBudget(1.0), provider_call=provider
    )

    decision = lead.decide(case, initial, (report,), 10)

    assert decision.action == "finalize"
    assert decision.stop_basis == "supported"
    assert len(calls) == 1
