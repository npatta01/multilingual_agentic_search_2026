from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget
from mast_retrieval.thin_controller import (
    CaseIdentity,
    ExpectedResearchInterruption,
    FinalAnswer,
    InitialReport,
    LeadDecision,
    QuoteRecord,
    ReadEvidence,
    ResearchAssignment,
    ResearchReport,
    SearchEvent,
    SearchResult,
    SourcePassage,
)
from mast_retrieval.thin_live import _structured_call, _StructuredCacheRecord

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts/run_thin_serverless_canary.py"
SPEC = importlib.util.spec_from_file_location("thin_serverless_canary_runner", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)


def test_runner_source_has_no_local_retrieval_path() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    assert "ServerlessControllerAdapters" in source
    assert "ServerlessRetrievalClient" in source
    assert "FullCorpusRawRetriever" not in source
    assert "HybridSearchBackend" not in source
    assert "load_bm25_artifact" not in source


def test_build_wires_serverless_search_and_full_document_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    sentinel_live = object()

    def fake_build(**kwargs: Any) -> object:
        captured.update(kwargs)
        return sentinel_live

    monkeypatch.setattr(RUNNER, "build_live_controller", fake_build)
    case = CaseIdentity.from_text(qid="de-1", language="de", question="Frage")
    client = object()

    live, adapters = RUNNER.build_serverless_live(
        case=case,
        cache=object(),
        budget=CostBudget(2.0),
        client=client,
    )

    assert live is sentinel_live
    assert captured["search_backend"] is adapters.search
    assert captured["reader_wrapper"].__self__ is adapters
    assert adapters.client is client
    assert adapters.search.result_documents == 10
    assert adapters.search.result_passages_per_document == 3
    assert adapters.max_read_documents == 3


def test_private_case_contract_is_exact(tmp_path: Path) -> None:
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"qid": "de-1", "language": "de", "question": "Frage"}))

    case = RUNNER.load_private_case(path)

    assert case.qid == "de-1"
    assert case.language == "de"
    with pytest.raises(ValueError, match="only qid"):
        path.write_text(
            json.dumps(
                {
                    "qid": "de-1",
                    "language": "de",
                    "question": "Frage",
                    "backend": "local",
                }
            )
        )
        RUNNER.load_private_case(path)


@pytest.mark.parametrize(
    ("operation", "kind"),
    [
        ("mast_thin_lead_decision", "controller"),
        ("mast_document_excerpt_selection", "document_reader"),
        ("mast_document_findings", "document_reader"),
    ],
)
def test_provider_trace_retains_private_request_response_and_timing(
    tmp_path: Path,
    operation: str,
    kind: str,
) -> None:
    events = RUNNER._EventLog(tmp_path / "events.jsonl")
    body = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "private source text"}],
        "response_format": {"json_schema": {"name": operation}},
    }
    response = {
        "choices": [{"message": {"content": "private result"}}],
        "usage": {
            "cost": 0.012,
            "prompt_tokens": 20,
            "completion_tokens": 8,
            "prompt_tokens_details": {
                "cached_tokens": 12,
                "cache_write_tokens": 5,
            },
        },
        "cache_discount": 0.003,
    }

    traced = RUNNER._TracedProviderCall(lambda _body: (response, 0.5), events)
    assert traced(body) == (response, 0.5)

    rows = [json.loads(line) for line in events.path.read_text().splitlines()]
    started, completed = rows
    assert started["operation"] == operation
    assert started["kind"] == completed["kind"] == kind
    assert started["call_id"] == completed["call_id"]
    assert completed["duration_seconds"] >= 0
    assert completed["reported_cost_usd"] == 0.012
    assert completed["cached_prompt_tokens"] == 12
    assert completed["cache_write_tokens"] == 5
    assert completed["cache_discount_usd"] == 0.003
    request_path = tmp_path / started["request_artifact"]
    response_path = tmp_path / completed["response_artifact"]
    assert json.loads(gzip.decompress(request_path.read_bytes())) == body
    assert json.loads(gzip.decompress(response_path.read_bytes())) == response


def test_structured_trace_records_validation_failure_by_operation(
    tmp_path: Path,
) -> None:
    class EmptyStore:
        namespace = "test"

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def write(self, _key: str, _payload: bytes) -> bool:
            return False

        def evict_local(self, _key: str) -> None:
            return None

    events = RUNNER._EventLog(tmp_path / "events.jsonl")
    raw = {
        "model": "openai/gpt-5.6-luna-20260709",
        "provider": "OpenAI",
        "usage": {"cost": 0.000001},
        "choices": [{"message": {"content": "not JSON"}}],
    }
    traced = RUNNER._TracedProviderCall(lambda _body: (raw, 0.1), events)

    result = _structured_call(
        {
            "messages": [{"role": "user", "content": "test"}],
            "response_format": {"json_schema": {"name": "test_operation"}},
            "max_tokens": 10,
        },
        cache=LLMResponseCache(EmptyStore(), namespace="test"),
        budget=CostBudget(1.0),
        response_type=dict[str, object],
        fallback={},
        provider_call=traced,
    )

    assert result.validation_failed is True
    summary = RUNNER._summarize_trace(events.path)
    assert summary["structured_operations"]["test_operation"] == {
        "calls": 1,
        "cache_hits": 0,
        "validation_failures": 1,
    }
    assert "private source text" not in events.path.read_text()
    assert "private result" not in events.path.read_text()


def test_structured_trace_records_application_cache_hit_without_provider_call(
    tmp_path: Path,
) -> None:
    class CachedStore:
        namespace = "test"

        def evict_local(self, _key: str) -> None:
            raise AssertionError("valid cache entry must not be evicted")

    class CachedResponse:
        namespace = "test"
        store = CachedStore()

        def read(self, _identity: object, _type: object) -> _StructuredCacheRecord:
            return _StructuredCacheRecord(
                schema="mast-thin-controller-structured-v1",
                request_sha256="a" * 64,
                model_requested="openai/gpt-5.6-luna-20260709",
                model_returned="openai/gpt-5.6-luna-20260709",
                provider="OpenAI",
                usage={"cost": 0.01},
                latency_seconds=0.1,
                content='{"answer":"cached"}',
            )

    events = RUNNER._EventLog(tmp_path / "events.jsonl")

    def forbidden_provider(_body: object) -> tuple[dict[str, object], float]:
        raise AssertionError("cache hit must not call provider")

    traced = RUNNER._TracedProviderCall(forbidden_provider, events)
    result = _structured_call(
        {
            "messages": [{"role": "user", "content": "test"}],
            "response_format": {"json_schema": {"name": "cached_operation"}},
        },
        cache=CachedResponse(),  # type: ignore[arg-type]
        budget=CostBudget(1.0),
        response_type=dict[str, str],
        fallback={},
        provider_call=traced,
    )

    assert result.payload == {"answer": "cached"}
    assert result.cache_hit is True
    summary = RUNNER._summarize_trace(events.path)
    assert summary["structured_operations"]["cached_operation"] == {
        "calls": 1,
        "cache_hits": 1,
        "validation_failures": 0,
    }
    assert all(
        json.loads(line)["stage"] != "provider_call"
        for line in events.path.read_text().splitlines()
    )


def test_search_trace_retains_query_and_ranked_passages(tmp_path: Path) -> None:
    case = CaseIdentity.from_text(qid="de-1", language="de", question="Frage")
    event = SearchEvent(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        search_query_sha256=case.question_sha256,
        query=case.question,
        worker_id="round-zero",
        wave_index=0,
        original_query=True,
        purpose="round-zero-native-query",
    )
    expected = SearchResult(
        event,
        (SourcePassage("doc-1", "passage-1", "private search snippet"),),
    )

    class Search:
        def search(self, _case: CaseIdentity, _event: SearchEvent) -> SearchResult:
            return expected

    events = RUNNER._EventLog(tmp_path / "events.jsonl")
    actual = RUNNER._TracedSearch(Search(), events).search(case, event)

    assert actual == expected
    rows = [json.loads(line) for line in events.path.read_text().splitlines()]
    assert rows[0]["query"] == "Frage"
    assert rows[0]["worker_id"] == "round-zero"
    assert rows[1]["passages"] == [
        {
            "rank": 1,
            "document_id": "doc-1",
            "passage_id": "passage-1",
            "text": "private search snippet",
            "corpus_release": None,
            "document_hash": None,
            "start_char": None,
            "end_char": None,
        }
    ]
    assert rows[1]["duration_seconds"] >= 0


def test_reader_trace_records_selection_result_and_model_deltas(tmp_path: Path) -> None:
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
    result = SearchResult(event, (SourcePassage("doc-1", "p-1", "snippet"),))
    quote = QuoteRecord("q-1", "doc-1", "p-1", "snippet", "observation")

    class Delegate:
        provider_calls = 0
        cache_hits = 0
        cost_usd = 0.0
        interruption_codes: list[str] = []

        def read_initial(self, _case: CaseIdentity, _result: SearchResult):
            self.provider_calls += 1
            self.cost_usd += 0.01
            return InitialReport(case.qid, case.question_sha256, (quote,), "found")

        def read_document(self, *_args: object):
            self.cache_hits += 1
            return ReadEvidence(
                (SourcePassage("doc-1", "full-1", "full text"),), (quote,)
            )

    events = RUNNER._EventLog(tmp_path / "events.jsonl")
    traced = RUNNER._TracedReader(Delegate(), events)
    traced.read_initial(case, result)
    traced.read_document((case.qid, case.question_sha256), result, "find date")

    rows = [json.loads(line) for line in events.path.read_text().splitlines()]
    assert rows[0]["document_ids"] == ["doc-1"]
    assert rows[1]["quote_ids"] == ["q-1"]
    assert rows[1]["provider_calls"] == 1
    assert rows[1]["model_cost_usd"] == 0.01
    assert rows[2]["focused_question"] == "find date"
    assert rows[3]["complete"] is True
    assert rows[3]["source_bytes"] == len(b"full text")
    assert rows[3]["cache_hits"] == 1


def test_agent_trace_records_research_trajectory(tmp_path: Path) -> None:
    case = CaseIdentity.from_text(qid="de-1", language="de", question="Frage")
    initial = InitialReport(case.qid, case.question_sha256, (), "unresolved")
    assignment = ResearchAssignment("a-1", 1, "find date", ())
    decision = LeadDecision.research(
        assignments=(assignment,), unresolved_gaps=("date",)
    )
    report = ResearchReport(
        case.qid,
        case.question_sha256,
        "a-1",
        1,
        (),
        ("candidate",),
        (),
        (),
        ("date uncertain",),
        ("query one",),
        ("doc-1",),
        "date",
        1,
    )
    answer = FinalAnswer("answer", (), "date uncertain")

    class Lead:
        provider_calls = 1
        cache_hits = 0
        cost_usd = 0.02

        def decide(self, *_args: object):
            return decision

    class Researcher:
        provider_calls = 2
        cache_hits = 1
        cost_usd = 0.03

        def research(self, *_args: object):
            return report

    class Finalizer:
        provider_calls = 1
        cache_hits = 0
        cost_usd = 0.01

        def finalize(self, *_args: object):
            return answer

    events = RUNNER._EventLog(tmp_path / "events.jsonl")
    RUNNER._TracedAgent(Lead(), events).decide(case, initial, (), 39)
    RUNNER._TracedAgent(Researcher(), events).research(
        (case.qid, case.question_sha256), assignment, None
    )
    RUNNER._TracedAgent(Finalizer(), events).finalize(
        case, initial, (report,), "max_research_waves", decision
    )

    rows = [json.loads(line) for line in events.path.read_text().splitlines()]
    assert [(row["stage"], row["outcome"]) for row in rows] == [
        ("lead", "started"),
        ("lead", "completed"),
        ("researcher", "started"),
        ("researcher", "completed"),
        ("finalizer", "started"),
        ("finalizer", "completed"),
    ]
    assert rows[1]["output"]["assignments"][0]["objective"] == "find date"
    assert rows[3]["output"]["queries_tried"] == ["query one"]
    assert rows[5]["output"]["answer"] == "answer"
    assert all(row["duration_seconds"] >= 0 for row in rows[1::2])


def test_agent_trace_records_failure_cost_and_reason(tmp_path: Path) -> None:
    case = CaseIdentity.from_text(qid="de-1", language="de", question="Frage")
    initial = InitialReport(case.qid, case.question_sha256, (), "unresolved")

    class Lead:
        provider_calls = 0
        cache_hits = 0
        cost_usd = 0.0
        interruption_codes: list[str] = []

        def decide(self, *_args: object) -> None:
            self.provider_calls += 1
            self.cost_usd += 0.02
            self.interruption_codes.append("provider_transport_error")
            raise ExpectedResearchInterruption(
                "lead failed", reason_code="provider_transport_error"
            )

    events = RUNNER._EventLog(tmp_path / "events.jsonl")
    with pytest.raises(ExpectedResearchInterruption):
        RUNNER._TracedAgent(Lead(), events).decide(case, initial, (), 0)

    failed = json.loads(events.path.read_text().splitlines()[-1])
    assert failed["provider_calls"] == 1
    assert failed["model_cost_usd"] == 0.02
    assert failed["interruption_codes"] == ["provider_transport_error"]


def test_build_wires_agent_trajectory_when_event_log_is_enabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Lead:
        diagnostic_sink = None

    class Controller:
        lead = Lead()
        researcher = object()
        finalizer = object()

    class Live:
        controller = Controller()
        reader = type("Reader", (), {"diagnostic_sink": None})()

    monkeypatch.setattr(RUNNER, "build_live_controller", lambda **_kwargs: Live())
    events = RUNNER._EventLog(tmp_path / "events.jsonl")
    case = CaseIdentity.from_text(qid="de-1", language="de", question="Frage")

    live, _adapters = RUNNER.build_serverless_live(
        case=case,
        cache=object(),
        budget=CostBudget(2.0),
        client=object(),
        events=events,
    )

    assert isinstance(live.controller.lead, RUNNER._TracedAgent)
    assert isinstance(live.controller.researcher, RUNNER._TracedAgent)
    assert isinstance(live.controller.finalizer, RUNNER._TracedAgent)
    assert callable(live.reader.diagnostic_sink)
    assert callable(live.controller.lead.delegate.diagnostic_sink)
    live.controller.lead.delegate.diagnostic_sink(
        "packet_built", {"visible_quote_ids": ["q-1"]}
    )
    accepted = ResearchReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        assignment_id="a-w1-1",
        wave_index=1,
        quotes=(QuoteRecord("q-1", "d-1", "p-1", "source fact", "fact"),),
        candidates=(),
        contradictions=(),
        assumptions=(),
        uncertainty=(),
        queries_tried=("query",),
        document_ids=("d-1",),
        remaining_gap="",
        searches_used=1,
    )
    live.controller.report_sink(accepted)
    live.reader.diagnostic_sink(
        {
            "outcome": "invalid_output",
            "validation_categories": ["schema_validation_failed"],
        }
    )
    rows = [json.loads(line) for line in events.path.read_text().splitlines()]
    assert rows[0]["stage"] == "lead_context"
    assert rows[0]["visible_quote_ids"] == ["q-1"]
    assert rows[1]["stage"] == "research_report"
    assert rows[1]["report"]["quotes"][0]["quote_id"] == "q-1"
    assert RUNNER._summarize_trace(events.path)["accepted_report_quotes"] == 1
    assert rows[-1]["stage"] == "reader_generation"
    assert rows[-1]["validation_categories"] == ["schema_validation_failed"]


def test_retrieval_trace_separates_startup_search_and_full_read_time(
    tmp_path: Path,
) -> None:
    class Client:
        deadline_seconds = 30.0

        def wait_until_ready(self, **_kwargs: object) -> str:
            return "release-1"

        def search(self, *_args: object, **_kwargs: object) -> object:
            return type(
                "Result", (), {"results": (1, 2), "timings_ms": {"total": 12.0}}
            )()

        def read_full(self, *_args: object, **_kwargs: object) -> object:
            return type("Result", (), {"content": "full private document"})()

    provenance = type("Provenance", (), {"document_id": "doc-1"})()
    events = RUNNER._EventLog(tmp_path / "events.jsonl")
    traced = RUNNER._TracedRetrievalClient(Client(), events)
    assert traced.deadline_seconds == 30.0
    assert traced.wait_until_ready(deadline_seconds=20.0) == "release-1"
    assert (
        len(
            traced.search(
                "query",
                profile="interactive",
                result_documents=10,
                result_passages_per_document=3,
            ).results
        )
        == 2
    )
    assert (
        traced.read_full(provenance, deadline_seconds=30.0).content
        == "full private document"
    )

    rows = [json.loads(line) for line in events.path.read_text().splitlines()]
    completed = [row for row in rows if row["outcome"] == "completed"]
    assert [row["stage"] for row in completed] == [
        "endpoint_ready",
        "serverless_search",
        "serverless_read_full",
    ]
    assert completed[1]["service_timings_ms"] == {"total": 12.0}
    assert completed[2]["document_id"] == "doc-1"
    assert completed[2]["content_bytes"] == len(b"full private document")
    assert all(row["duration_seconds"] >= 0 for row in completed)


def test_trace_summary_counts_failures_and_cost_by_stage(tmp_path: Path) -> None:
    events = RUNNER._EventLog(tmp_path / "events.jsonl")
    events.write("run", "started")
    events.write("serverless_search", "completed", duration_seconds=4.0)
    events.write(
        "provider_call",
        "completed",
        operation="lead",
        kind="controller",
        duration_seconds=2.0,
        reported_cost_usd=0.02,
        request_bytes=100,
    )
    events.write(
        "provider_call",
        "failed",
        operation="reader",
        kind="document_reader",
        duration_seconds=3.0,
        error_type="ProviderTimeout",
    )
    events.write(
        "reader_generation",
        "invalid_output",
        validation_categories=["schema_validation_failed"],
    )
    events.write(
        "reader_generation",
        "completed",
        repair_used=True,
        cache_hit=False,
        provider_calls=2,
        budget_charge_usd=0.02,
        unknown_reserve_usd=0.0,
    )
    events.write(
        "reader_generation",
        "transport_failure",
        provider_calls=1,
        budget_charge_usd=0.1,
        unknown_reserve_usd=0.1,
    )
    events.write("run", "failed", error_type="ProviderTimeout")

    summary = RUNNER._summarize_trace(events.path)

    assert summary["terminal_outcome"] == "failed"
    assert summary["stages"]["serverless_search"]["completed"] == 1
    assert summary["stages"]["serverless_search"]["duration_seconds"] == 4.0
    assert summary["model_operations"]["lead"]["reported_cost_usd"] == 0.02
    assert summary["model_operations"]["reader"]["failed"] == 1
    assert summary["unpriced_provider_failures"] == 1
    assert summary["stages"]["reader_generation"]["outcomes"]["invalid_output"] == 1
    assert summary["reader_validation_categories"] == {"schema_validation_failed": 1}
    assert summary["reader_repairs"] == 1
    assert summary["reader_unknown_reserve_usd"] == 0.1
    assert summary["reader_budget_charge_usd"] == 0.12


def test_trace_summary_reports_provider_cache_usage_separately(tmp_path: Path) -> None:
    events = RUNNER._EventLog(tmp_path / "events.jsonl")
    events.write(
        "provider_call",
        "completed",
        operation="lead",
        reported_cost_usd=0.02,
        prompt_tokens=100,
        completion_tokens=20,
        cached_prompt_tokens=60,
        cache_write_tokens=10,
        cache_discount_usd=0.005,
    )
    events.write(
        "provider_call",
        "completed",
        operation="lead",
        reported_cost_usd=0.03,
        prompt_tokens=80,
        completion_tokens=10,
        cached_prompt_tokens=None,
        cache_write_tokens=None,
    )

    summary = RUNNER._summarize_trace(events.path)
    lead = summary["model_operations"]["lead"]
    assert lead["prompt_tokens"] == 180
    assert lead["completion_tokens"] == 30
    assert lead["cached_prompt_tokens"] == 60
    assert lead["cache_write_tokens"] == 10
    assert lead["cache_usage_reported_calls"] == 1
    assert lead["reported_cost_usd"] == 0.05
    assert lead["cost_reported_calls"] == 2
    assert lead["cache_discount_usd"] == 0.005
    assert lead["cache_discount_reported_calls"] == 1


def test_live_runner_proves_readiness_before_starting_controller(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[str] = []
    case_path = tmp_path / "input.json"
    case_path.write_text(
        json.dumps({"qid": "de-1", "language": "de", "question": "Frage"})
    )

    class StopAfterControllerStarts(Exception):
        pass

    class FakeClient:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def wait_until_ready(self, *, deadline_seconds: float) -> str:
            assert deadline_seconds == 300.0
            events.append("ready")
            return "a" * 64

    class FakeController:
        def run(self, _case: CaseIdentity) -> None:
            events.append("run")
            raise StopAfterControllerStarts

    class FakeStore:
        namespace = "test"

    monkeypatch.setattr(RUNNER, "ServerlessRetrievalClient", FakeClient)
    monkeypatch.setattr(
        RUNNER.ArtifactStore,
        "require_ignored_git_location",
        lambda _path: None,
    )
    monkeypatch.setattr(RUNNER.ArtifactStore, "from_env", lambda: FakeStore())
    monkeypatch.setattr(RUNNER, "LLMResponseCache", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        RUNNER,
        "build_serverless_live",
        lambda **_kwargs: (
            type("FakeLive", (), {"controller": FakeController()})(),
            object(),
        ),
    )

    with pytest.raises(StopAfterControllerStarts):
        RUNNER.run_live(
            case_path=case_path,
            run_dir=tmp_path / "run",
            endpoint_url="https://endpoint.example",
            api_key="secret",
            max_cost_usd=2.0,
        )

    assert events == ["ready", "run"]
    summary = json.loads((tmp_path / "run" / "trace-summary.json").read_text())
    assert summary["terminal_outcome"] == "failed"
    assert summary["stages"]["endpoint_ready"]["completed"] == 1


def test_startup_failure_still_leaves_terminal_trace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    case_path = tmp_path / "input.json"
    case_path.write_text(
        json.dumps({"qid": "de-1", "language": "de", "question": "Frage"})
    )

    class Client:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def wait_until_ready(self, **_kwargs: object) -> str:
            raise RuntimeError("private infrastructure detail")

    monkeypatch.setattr(RUNNER, "ServerlessRetrievalClient", Client)
    monkeypatch.setattr(
        RUNNER.ArtifactStore, "require_ignored_git_location", lambda _path: None
    )
    monkeypatch.setattr(
        RUNNER.ArtifactStore,
        "from_env",
        lambda: type("Store", (), {"namespace": "test"})(),
    )
    monkeypatch.setattr(RUNNER, "LLMResponseCache", lambda *_args, **_kwargs: object())

    with pytest.raises(RuntimeError, match="private infrastructure detail"):
        RUNNER.run_live(
            case_path=case_path,
            run_dir=tmp_path / "run",
            endpoint_url="https://endpoint.example",
            api_key="secret",
            max_cost_usd=2.0,
        )

    failure = json.loads((tmp_path / "run" / "failure.json").read_text())
    assert failure["metrics"]["provider_calls"] == 0
    assert failure["metrics"]["cost_usd"] == 0.0
    summary = json.loads((tmp_path / "run" / "trace-summary.json").read_text())
    events = (tmp_path / "run" / "events.jsonl").read_text()
    assert summary["terminal_outcome"] == "failed"
    assert summary["stages"]["endpoint_ready"]["failed"] == 1
    assert "private infrastructure detail" not in events


def test_adapter_construction_failure_still_leaves_terminal_trace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    case_path = tmp_path / "input.json"
    case_path.write_text(
        json.dumps({"qid": "de-1", "language": "de", "question": "Frage"})
    )

    class Client:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def wait_until_ready(self, **_kwargs: object) -> str:
            return "release-1"

    def fail_build(**_kwargs: object) -> None:
        raise RuntimeError("private adapter detail")

    monkeypatch.setattr(RUNNER, "ServerlessRetrievalClient", Client)
    monkeypatch.setattr(RUNNER, "build_serverless_live", fail_build)
    monkeypatch.setattr(
        RUNNER.ArtifactStore, "require_ignored_git_location", lambda _path: None
    )
    monkeypatch.setattr(
        RUNNER.ArtifactStore,
        "from_env",
        lambda: type("Store", (), {"namespace": "test"})(),
    )
    monkeypatch.setattr(RUNNER, "LLMResponseCache", lambda *_args, **_kwargs: object())

    with pytest.raises(RuntimeError, match="private adapter detail"):
        RUNNER.run_live(
            case_path=case_path,
            run_dir=tmp_path / "run",
            endpoint_url="https://endpoint.example",
            api_key="secret",
            max_cost_usd=2.0,
        )

    summary = json.loads((tmp_path / "run" / "trace-summary.json").read_text())
    assert summary["terminal_outcome"] == "failed"
    assert summary["stages"]["endpoint_ready"]["completed"] == 1
