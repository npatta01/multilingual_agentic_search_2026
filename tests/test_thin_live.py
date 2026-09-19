from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mast_retrieval.openrouter import OpenRouterCallFailure
from mast_retrieval.rag import CostBudget
from mast_retrieval.thin_controller import (
    CaseIdentity,
    InitialReport,
    LeadDecision,
    QuoteRecord,
    ResearchAssignment,
    ResearchReport,
    SearchEvent,
    SearchResult,
    SourcePassage,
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
    _structured_call,
    build_reader_bundle,
    compact_prompt_context,
)
from mast_retrieval.types import Passage, ScoredPassage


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
        search_query_sha256=__import__("hashlib").sha256(
            case.question.encode()
        ).hexdigest(),
        query=case.question,
        worker_id="round-zero",
        wave_index=0,
        original_query=True,
        purpose="round-zero-native-query",
    )
    focused = SearchEvent(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        search_query_sha256=__import__("hashlib").sha256(
            b"focused evidence"
        ).hexdigest(),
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
        cache=__import__("mast_retrieval.llm_cache", fromlist=["LLMResponseCache"])
        .LLMResponseCache(EmptyStore(), namespace="test"),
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
        {
            "passages": (
                SourcePassage("doc-1", "p-1", "private source text"),
            )
        },
    )()
    bundle = build_reader_bundle(case, result)
    assert bundle.question == "native"
    assert bundle.passages[0].text == "private source text"
    compact = compact_prompt_context(
        ["doc-1", "p-1", "private source text"], max_chars=40
    )
    assert "private source text" not in compact


def test_canary_constants_pin_requested_scope_and_limits() -> None:
    assert CANARY_QIDS == ("ar-684", "ml-798", "ru-10")
    assert CANARY_RUN_ID == "mast-thin-controller-canary-v4"
    assert MAX_COST_USD == 6.0
    assert CONTROLLER_LIMITS.max_total_searches == 40
    assert CONTROLLER_LIMITS.max_workers_per_wave == 3
    assert CONTROLLER_LIMITS.max_searches_per_assignment == 3
    assert CONTROLLER_LIMITS.max_reads_per_assignment == 5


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


def test_public_transport_imports_without_dirty_rag_provider_failure() -> None:
    """The clean committed rag module must not be a transport import seam."""

    repository = Path(__file__).resolve().parents[1]
    clean_rag = subprocess.run(
        ["git", "show", "HEAD:src/mast_retrieval/rag.py"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "ProviderCallFailure" not in clean_rag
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


def test_dispatched_structured_and_reader_failures_charge_reservations() -> None:
    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    def provider(_body: object) -> tuple[dict[str, object], float]:
        raise OpenRouterCallFailure(
            reason_code="timeout",
            http_status=None,
            elapsed_ms=1,
            dispatched=True,
            retryable=True,
        )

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
        search_query_sha256=__import__("hashlib").sha256(
            case.question.encode()
        ).hexdigest(),
        query=case.question,
        worker_id="round-zero",
        wave_index=0,
        original_query=True,
        purpose="round-zero-native-query",
    )
    result = SearchResult(event, (SourcePassage("doc-1", "p-1", "fact"),))
    reader_budget = CostBudget(1.0)
    reader = CachedLunaReaderBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=reader_budget,
        provider_call=provider,
    )
    reader.read_initial(case, result)
    assert reader_budget.provider_calls == 1
    assert reader_budget.spent_usd > 0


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

    class Tools:
        quotes = (quote,)

        def search(self, _query: str, _purpose: str) -> SearchResult:
            return result

        def read(self, _result: SearchResult, _focused: str) -> tuple[QuoteRecord, ...]:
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

    researcher = LunaResearcherBackend(
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )
    report = researcher.research(
        ("ar-684", "a" * 64),
        ResearchAssignment("assignment", 1, "Find the fact", ()),
        Tools(),
    )

    assert report.candidates == ("validated candidate",)
    assert "invented planning candidate" not in report.candidates
    assert len(calls) == 2
    assert "source fact" in str(calls[1]["messages"])
    assert "invented planning candidate" not in str(calls[1]["messages"])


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
                                        "objective": "Find bounded evidence",
                                        "context_quote_ids": [],
                                    }
                                ],
                                "unresolved_gaps": [],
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
