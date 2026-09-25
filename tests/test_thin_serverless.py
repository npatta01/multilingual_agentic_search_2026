from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest

from mast_retrieval.question_aware_reader import ReaderOutputInvalid
from mast_retrieval.thin_controller import (
    CaseIdentity,
    ExpectedResearchInterruption,
    FinalAnswer,
    InitialReport,
    QuoteRecord,
    ReadEvidence,
    ResearchAssignment,
    SearchEvent,
    SearchResult,
    SourcePassage,
    ThinResearchController,
    WorkerTools,
)
from mast_retrieval.thin_serverless import (
    DocumentProvenance,
    DocumentProvenanceRegistry,
    ServerlessControllerAdapters,
    ServerlessDocumentReaderBackend,
    ServerlessRetrievalClient,
    ServerlessRetrievalError,
    ServerlessSearchBackend,
)

RELEASE = "a" * 64
DOCUMENT_HASH = hashlib.sha256(
    "نافذة الوثيقة الأصلية مع الحقيقة المطلوبة".encode()
).hexdigest()
PASSAGE_HASH = hashlib.sha256("دليل عربي كامل".encode()).hexdigest()


class _State:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        self.ready_statuses: list[int] = []
        self.search_statuses: list[int] = []
        self.search_error_codes: list[str] = []
        self.read_responses: list[dict[str, Any]] = []


@contextmanager
def _server(state: _State) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            state.requests.append((self.path, dict(self.headers), {}))
            if self.path != "/ready":
                self.send_error(404)
                return
            status = state.ready_statuses.pop(0) if state.ready_statuses else 200
            body = (
                {"status": "ready", "corpus_release": RELEASE}
                if status == 200
                else {
                    "error": {
                        "code": "NOT_READY",
                        "message": "worker is not ready",
                        "retryable": True,
                        "request_id": "req-ready",
                    }
                }
            )
            encoded = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_POST(self) -> None:  # noqa: N802
            size = int(self.headers["Content-Length"])
            payload = json.loads(self.rfile.read(size))
            state.requests.append((self.path, dict(self.headers), payload))
            if self.path == "/search":
                status = state.search_statuses.pop(0) if state.search_statuses else 200
                if status != 200:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "0")
                    self.end_headers()
                    self.wfile.write(
                        json.dumps(
                            {
                                "error": {
                                    "code": (
                                        state.search_error_codes.pop(0)
                                        if state.search_error_codes
                                        else "NOT_READY"
                                    ),
                                    "message": "worker is not ready",
                                    "retryable": True,
                                    "request_id": "req-retry",
                                }
                            }
                        ).encode()
                    )
                    return
                body = {
                    "request_id": "req-search",
                    "corpus_release": RELEASE,
                    "profile": "interactive",
                    "config_fingerprint": "c" * 64,
                    "effective_options": {"result_documents": 8},
                    "underfilled": False,
                    "underfill_reason": None,
                    "results": [
                        {
                            "document_id": "doc-1",
                            "document_hash": DOCUMENT_HASH,
                            "title": "Arabic evidence",
                            "rank": 1,
                            "passages": [
                                {
                                    "passage_id": "passage-1",
                                    "text_sha256": PASSAGE_HASH,
                                    "text": "دليل عربي كامل",
                                    "start_char": 10,
                                    "end_char": 25,
                                }
                            ],
                        }
                    ],
                    "timings_ms": {"total": 12.0},
                }
            elif self.path == "/read":
                default_content = "نافذة الوثيقة الأصلية مع الحقيقة المطلوبة"
                body = (
                    state.read_responses.pop(0)
                    if state.read_responses
                    else {
                        "corpus_release": RELEASE,
                        "document_id": "doc-1",
                        "document_hash": DOCUMENT_HASH,
                        "content": default_content,
                        "start_char": 0,
                        "end_char": len(default_content),
                        "next_cursor": None,
                    }
                )
            else:
                self.send_error(404)
                return
            encoded = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, _format: str, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _case() -> CaseIdentity:
    return CaseIdentity.from_text(
        qid="ar-684",
        language="ar",
        question="ما عنوان الدراسة؟",
    )


def _event(case: CaseIdentity) -> SearchEvent:
    return SearchEvent(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        search_query_sha256=hashlib.sha256(case.question.encode()).hexdigest(),
        query=case.question,
        worker_id="round-zero",
        wave_index=0,
        original_query=True,
        purpose="initial evidence discovery",
    )


def test_search_adapter_preserves_native_query_auth_and_provenance() -> None:
    state = _State()
    with _server(state) as endpoint:
        client = ServerlessRetrievalClient(endpoint, "secret-token")
        registry = DocumentProvenanceRegistry()
        backend = ServerlessSearchBackend(client, registry=registry)
        case = _case()

        result = backend.search(case, _event(case))

    assert result.passages[0].text == "دليل عربي كامل"
    assert result.passages[0].corpus_release == RELEASE
    assert result.passages[0].document_hash == DOCUMENT_HASH
    assert result.passages[0].start_char == 10
    assert result.passages[0].end_char == 25
    path, headers, payload = state.requests[0]
    assert path == "/search"
    assert payload["query"] == case.question
    assert payload["profile"] == "interactive"
    assert headers["Authorization"] == "Bearer secret-token"
    provenance = registry.require("doc-1")
    assert provenance.corpus_release == RELEASE
    assert provenance.document_hash == DOCUMENT_HASH


def test_client_retries_only_retryable_server_status() -> None:
    state = _State()
    state.search_statuses = [503, 200]
    with _server(state) as endpoint:
        client = ServerlessRetrievalClient(
            endpoint,
            "secret-token",
            max_attempts=2,
            sleep=lambda _seconds: None,
        )
        registry = DocumentProvenanceRegistry()
        case = _case()
        result = ServerlessSearchBackend(client, registry=registry).search(
            case, _event(case)
        )

    assert len(result.passages) == 1
    assert [request[0] for request in state.requests] == ["/search", "/search"]


def test_client_retries_transient_gateway_failure() -> None:
    state = _State()
    state.search_statuses = [502, 200]
    with _server(state) as endpoint:
        client = ServerlessRetrievalClient(
            endpoint,
            "secret-token",
            max_attempts=2,
            sleep=lambda _seconds: None,
        )
        registry = DocumentProvenanceRegistry()
        case = _case()
        result = ServerlessSearchBackend(client, registry=registry).search(
            case, _event(case)
        )

    assert len(result.passages) == 1
    assert [request[0] for request in state.requests] == ["/search", "/search"]


def test_client_does_not_retry_server_deadline() -> None:
    state = _State()
    state.search_statuses = [504, 200]
    state.search_error_codes = ["DEADLINE_EXCEEDED"]
    with _server(state) as endpoint:
        client = ServerlessRetrievalClient(
            endpoint,
            "secret-token",
            max_attempts=2,
            sleep=lambda _seconds: None,
        )
        registry = DocumentProvenanceRegistry()
        case = _case()

        with pytest.raises(ServerlessRetrievalError) as caught:
            ServerlessSearchBackend(client, registry=registry).search(
                case, _event(case)
            )

    assert caught.value.code == "DEADLINE_EXCEEDED"
    assert [request[0] for request in state.requests] == ["/search"]


def test_streaming_response_cannot_outlive_total_deadline() -> None:
    clock = [0.0]

    class SlowStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            clock[0] = 12.0
            yield b"{}"

    transport = httpx.MockTransport(
        lambda _request: httpx.Response(200, stream=SlowStream())
    )
    with httpx.Client(transport=transport) as http_client:
        client = ServerlessRetrievalClient(
            "https://example.test", "token", http_client=http_client,
            monotonic=lambda: clock[0], deadline_seconds=5.0, max_attempts=1,
        )
        with pytest.raises(ServerlessRetrievalError) as caught:
            client.search(
                "query", profile="interactive", result_documents=1,
                result_passages_per_document=1,
            )

    assert caught.value.code == "DEADLINE_EXCEEDED"


def test_client_waits_for_application_readiness_before_research() -> None:
    state = _State()
    state.ready_statuses = [503, 200]
    with _server(state) as endpoint:
        client = ServerlessRetrievalClient(
            endpoint,
            "secret-token",
            sleep=lambda _seconds: None,
        )

        release = client.wait_until_ready(deadline_seconds=30.0)

    assert release == RELEASE
    assert [request[0] for request in state.requests] == ["/ready", "/ready"]
    assert state.requests[0][1]["Authorization"] == "Bearer secret-token"


def test_search_adapter_turns_empty_retrieval_into_typed_interruption() -> None:
    class EmptyClient:
        def search(self, *_args: object, **_kwargs: object) -> object:
            return type(
                "Response",
                (),
                {
                    "profile": "interactive",
                    "corpus_release": RELEASE,
                    "results": (),
                    "underfilled": True,
                    "underfill_reason": "no_candidates",
                },
            )()

    case = _case()
    backend = ServerlessSearchBackend(
        EmptyClient(),  # type: ignore[arg-type]
        registry=DocumentProvenanceRegistry(),
    )

    with pytest.raises(ServerlessRetrievalError) as interrupted:
        backend.search(case, _event(case))

    assert interrupted.value.reason_code == "retrieval_empty"


class _RecordingReader:
    def __init__(self) -> None:
        self.document_result: SearchResult | None = None

    def read_initial(self, case: CaseIdentity, result: SearchResult) -> InitialReport:
        return InitialReport(case.qid, case.question_sha256, (), "")

    def read_document(
        self,
        case_identity: tuple[str, str],
        result: SearchResult,
        focused_question: str,
    ) -> tuple[QuoteRecord, ...]:
        self.document_result = result
        exact = "الحقيقة المطلوبة"
        passage = next(item for item in result.passages if exact in item.text)
        return (
            QuoteRecord(
                quote_id="quote-remote-window",
                document_id=passage.document_id,
                passage_id=passage.passage_id,
                exact_quote=exact,
                observation="The canonical document supports the requested fact.",
            ),
        )


def test_reader_fetches_complete_document_before_isolated_reader() -> None:
    state = _State()
    with _server(state) as endpoint:
        client = ServerlessRetrievalClient(endpoint, "secret-token")
        adapters = ServerlessControllerAdapters(
            client,
            max_read_documents=1,
        )
        case = _case()
        result = adapters.search.search(case, _event(case))
        delegate = _RecordingReader()
        reader = adapters.wrap_reader(delegate)

        evidence = reader.read_document(
            (case.qid, case.question_sha256), result, "حدد عنوان الدراسة"
        )

    assert evidence.quotes[0].exact_quote == "الحقيقة المطلوبة"
    assert evidence.passages[0].text.startswith("نافذة الوثيقة")
    assert evidence.passages[0].corpus_release == RELEASE
    assert evidence.passages[0].document_hash == DOCUMENT_HASH
    assert evidence.passages[0].start_char == 0
    assert evidence.passages[0].end_char == len(
        "نافذة الوثيقة الأصلية مع الحقيقة المطلوبة"
    )
    assert delegate.document_result is not None
    assert delegate.document_result.passages[0].text.startswith("نافذة الوثيقة")
    read_path, _headers, read_payload = state.requests[1]
    assert read_path == "/read"
    assert read_payload == {
        "corpus_release": RELEASE,
        "document_id": "doc-1",
        "document_hash": DOCUMENT_HASH,
        "mode": "full",
    }


def test_reader_isolates_each_complete_document_in_its_own_delegate_call() -> None:
    case = _case()
    registry = DocumentProvenanceRegistry()
    registry.register(DocumentProvenance(RELEASE, "doc-1", "1" * 64))
    registry.register(DocumentProvenance(RELEASE, "doc-2", "2" * 64))

    class Client:
        deadline_seconds = 30.0

        def read_full(
            self,
            provenance: DocumentProvenance,
            *,
            deadline_seconds: float | None = None,
        ) -> object:
            assert deadline_seconds is not None
            content = f"full text for {provenance.document_id}"
            return type(
                "Response",
                (),
                {
                    "corpus_release": provenance.corpus_release,
                    "document_id": provenance.document_id,
                    "document_hash": provenance.document_hash,
                    "content": content,
                },
            )()

    class Delegate:
        def __init__(self) -> None:
            self.document_ids: list[tuple[str, ...]] = []

        def read_initial(self, _case: object, _result: object) -> InitialReport:
            raise AssertionError("not used")

        def read_document(
            self,
            _case_identity: object,
            result: SearchResult,
            _focused_question: str,
        ) -> tuple[QuoteRecord, ...]:
            self.document_ids.append(
                tuple(passage.document_id for passage in result.passages)
            )
            passage = result.passages[0]
            return (
                QuoteRecord(
                    f"quote-{passage.document_id}",
                    passage.document_id,
                    passage.passage_id,
                    passage.text,
                    f"Observation for {passage.document_id}",
                ),
            )

    delegate = Delegate()
    reader = ServerlessDocumentReaderBackend(
        Client(),  # type: ignore[arg-type]
        registry=registry,
        delegate=delegate,
        max_documents=2,
    )
    result = SearchResult(
        _event(case),
        (
            SourcePassage("doc-1", "p-1", "snippet one"),
            SourcePassage("doc-2", "p-2", "snippet two"),
        ),
    )

    evidence = reader.read_document(
        (case.qid, case.question_sha256), result, "verify target"
    )

    assert delegate.document_ids == [("doc-1",), ("doc-2",)]
    assert {quote.document_id for quote in evidence.quotes} == {"doc-1", "doc-2"}
    assert {passage.document_id for passage in evidence.passages} == {
        "doc-1",
        "doc-2",
    }


def test_reader_keeps_other_documents_when_one_isolated_reader_fails() -> None:
    case = _case()
    registry = DocumentProvenanceRegistry()
    registry.register(DocumentProvenance(RELEASE, "doc-1", "1" * 64))
    registry.register(DocumentProvenance(RELEASE, "doc-2", "2" * 64))

    class Client:
        deadline_seconds = 30.0

        def read_full(
            self,
            provenance: DocumentProvenance,
            *,
            deadline_seconds: float | None = None,
        ) -> object:
            assert deadline_seconds is not None
            content = f"full text for {provenance.document_id}"
            return type(
                "Response",
                (),
                {
                    "corpus_release": provenance.corpus_release,
                    "document_id": provenance.document_id,
                    "document_hash": provenance.document_hash,
                    "content": content,
                },
            )()

    class Delegate:
        def read_initial(self, _case: object, _result: object) -> InitialReport:
            raise AssertionError("not used")

        def read_document(
            self,
            _case_identity: object,
            result: SearchResult,
            _focused_question: str,
        ) -> tuple[QuoteRecord, ...]:
            passage = result.passages[0]
            if passage.document_id == "doc-1":
                raise ExpectedResearchInterruption(
                    "document reader returned invalid evidence",
                    reason_code="reader_output_invalid",
                )
            return (
                QuoteRecord(
                    "quote-doc-2",
                    passage.document_id,
                    passage.passage_id,
                    passage.text,
                    "Observation for doc-2",
                ),
            )

    reader = ServerlessDocumentReaderBackend(
        Client(),  # type: ignore[arg-type]
        registry=registry,
        delegate=Delegate(),
        max_documents=2,
    )
    result = SearchResult(
        _event(case),
        (
            SourcePassage("doc-1", "p-1", "snippet one"),
            SourcePassage("doc-2", "p-2", "snippet two"),
        ),
    )

    evidence = reader.read_document(
        (case.qid, case.question_sha256), result, "verify target"
    )

    assert [quote.document_id for quote in evidence.quotes] == ["doc-2"]
    assert [passage.document_id for passage in evidence.passages] == ["doc-2"]
    assert [
        (item.document_id, item.status, item.reason_code)
        for item in evidence.outcomes
    ] == [
        ("doc-1", "failed", "reader_output_invalid"),
        ("doc-2", "read", ""),
    ]
    assert not evidence.complete


def test_nonretryable_document_failure_is_reported_without_recalling_reader() -> None:
    case = _case()
    registry = DocumentProvenanceRegistry()
    registry.register(DocumentProvenance(RELEASE, "doc-1", "1" * 64))

    class Client:
        deadline_seconds = 30.0
        calls = 0

        def read_full(
            self,
            provenance: DocumentProvenance,
            *,
            deadline_seconds: float | None = None,
        ) -> object:
            self.calls += 1
            return type(
                "Response", (),
                {
                    "corpus_release": provenance.corpus_release,
                    "document_id": provenance.document_id,
                    "document_hash": provenance.document_hash,
                    "content": "full text",
                },
            )()

    class Delegate:
        calls = 0

        def read_initial(self, _case: object, _result: object) -> InitialReport:
            raise AssertionError("not used")

        def read_document(
            self,
            _case_identity: object,
            _result: SearchResult,
            _focused_question: str,
        ) -> tuple[QuoteRecord, ...]:
            self.calls += 1
            cause = RuntimeError("provider rejected payload")
            cause.http_status = 413  # type: ignore[attr-defined]
            raise ExpectedResearchInterruption(
                "provider rejected payload", reason_code="reader_transport_failure"
            ) from cause

    client, delegate = Client(), Delegate()
    reader = ServerlessDocumentReaderBackend(
        client,  # type: ignore[arg-type]
        registry=registry,
        delegate=delegate,
        max_documents=1,
    )
    result = SearchResult(
        _event(case), (SourcePassage("doc-1", "p-1", "snippet"),)
    )
    first = reader.read_document((case.qid, case.question_sha256), result, "verify")
    second = reader.read_document((case.qid, case.question_sha256), result, "verify")
    assert client.calls == delegate.calls == 1
    assert first.outcomes == second.outcomes
    assert first.outcomes[0].http_status == 413
    assert first.outcomes[0].retryable is False
    assert not first.complete and not second.complete


def test_partial_reader_facts_reach_researcher_without_complete_cache_hit() -> None:
    case = _case()
    registry = DocumentProvenanceRegistry()
    registry.register(DocumentProvenance(RELEASE, "doc-1", "1" * 64))

    class Client:
        deadline_seconds = 30.0

        def read_full(
            self, provenance: DocumentProvenance, **_kwargs: object
        ) -> object:
            return type(
                "Response", (),
                {
                    "corpus_release": provenance.corpus_release,
                    "document_id": provenance.document_id,
                    "document_hash": provenance.document_hash,
                    "content": "verified fact and unverified fact",
                },
            )()

    class Delegate:
        def read_initial(self, _case: object, _result: object) -> InitialReport:
            raise AssertionError("not used")

        def read_document(
            self, _identity: object, result: SearchResult, _question: str
        ) -> ReadEvidence:
            source = result.passages[0]
            return ReadEvidence(
                (),
                (
                    QuoteRecord(
                        "verified", source.document_id, source.passage_id,
                        "verified fact", "supported",
                    ),
                ),
                complete=False,
            )

    reader = ServerlessDocumentReaderBackend(
        Client(),  # type: ignore[arg-type]
        registry=registry,
        delegate=Delegate(),
        max_documents=1,
    )
    result = SearchResult(
        _event(case), (SourcePassage("doc-1", "p-1", "snippet"),)
    )
    evidence = reader.read_document((case.qid, case.question_sha256), result, "verify")
    assert [quote.quote_id for quote in evidence.quotes] == ["verified"]
    assert not evidence.complete
    assert [(item.status, item.reason_code) for item in evidence.outcomes] == [
        ("partial", "reader_facts_withheld")
    ]


def test_initial_reader_falls_back_to_isolated_document_packets() -> None:
    case = _case()

    class Client:
        deadline_seconds = 30.0

    class Delegate:
        def read_initial(
            self, _case: CaseIdentity, result: SearchResult
        ) -> InitialReport:
            if len({row.document_id for row in result.passages}) > 1:
                raise ExpectedResearchInterruption(
                    "packet invalid", reason_code="reader_output_invalid"
                )
            passage = result.passages[0]
            return InitialReport(
                case.qid,
                case.question_sha256,
                (
                    QuoteRecord(
                        "quote-" + passage.document_id,
                        passage.document_id,
                        passage.passage_id,
                        passage.text,
                        "observation",
                    ),
                ),
                "summary",
            )

        def read_document(self, *_args: object) -> tuple[QuoteRecord, ...]:
            raise AssertionError("not used")

    reader = ServerlessDocumentReaderBackend(
        Client(),  # type: ignore[arg-type]
        registry=DocumentProvenanceRegistry(),
        delegate=Delegate(),
        max_documents=3,
    )
    result = SearchResult(
        _event(case),
        (
            SourcePassage("doc-1", "p-1", "first evidence"),
            SourcePassage("doc-2", "p-2", "second evidence"),
        ),
    )

    report = reader.read_initial(case, result)

    assert {quote.document_id for quote in report.quotes} == {"doc-1", "doc-2"}
    assert reader.interruption_codes == ["reader_output_invalid"]


@pytest.mark.parametrize(
    "reason_code", ("reader_budget_exhausted", "reader_provider_timeout")
)
def test_initial_reader_does_not_retry_nonrecoverable_packet_failure(
    reason_code: str,
) -> None:
    case = _case()

    class Delegate:
        calls = 0

        def read_initial(self, *_args: object) -> InitialReport:
            self.calls += 1
            raise ExpectedResearchInterruption(
                "packet failure", reason_code=reason_code
            )

        def read_document(self, *_args: object) -> tuple[QuoteRecord, ...]:
            raise AssertionError("not used")

    delegate = Delegate()
    reader = ServerlessDocumentReaderBackend(
        object(),  # type: ignore[arg-type]
        registry=DocumentProvenanceRegistry(),
        delegate=delegate,
        max_documents=3,
    )
    result = SearchResult(
        _event(case),
        (
            SourcePassage("doc-1", "p-1", "first evidence"),
            SourcePassage("doc-2", "p-2", "second evidence"),
        ),
    )

    with pytest.raises(ExpectedResearchInterruption) as interrupted:
        reader.read_initial(case, result)

    assert interrupted.value.reason_code == reason_code
    assert delegate.calls == 1
    assert reader.interruption_codes == [reason_code]


def test_reader_records_safe_invalid_output_categories() -> None:
    case = _case()

    class Client:
        deadline_seconds = 30.0

    class Delegate:
        def read_initial(self, *_args: object) -> InitialReport:
            cause = ReaderOutputInvalid(
                provider_calls=2,
                reported_cost_usd=0.01,
                prompt_tokens=100,
                completion_tokens=20,
                latency_seconds=1.0,
                validation_errors=(
                    "exact_quote_not_found: private source words",
                    "schema_validation_failed: private model response",
                ),
            )
            raise ExpectedResearchInterruption(
                "reader returned invalid evidence",
                reason_code="reader_output_invalid",
            ) from cause

        def read_document(self, *_args: object) -> tuple[QuoteRecord, ...]:
            raise AssertionError("not used")

    reader = ServerlessDocumentReaderBackend(
        Client(),  # type: ignore[arg-type]
        registry=DocumentProvenanceRegistry(),
        delegate=Delegate(),
        max_documents=2,
    )
    result = SearchResult(
        _event(case),
        (
            SourcePassage("doc-1", "p-1", "private evidence one"),
            SourcePassage("doc-2", "p-2", "private evidence two"),
        ),
    )

    with pytest.raises(ExpectedResearchInterruption):
        reader.read_initial(case, result)

    assert reader.interruption_codes == [
        "reader_output_invalid",
        "reader_invalid_exact_quote_not_found",
        "reader_invalid_schema_validation_failed",
    ]


def test_initial_reader_categories_survive_full_controller_path() -> None:
    case = _case()

    class Search:
        def search(self, _case: CaseIdentity, event: SearchEvent) -> SearchResult:
            return SearchResult(
                event,
                (
                    SourcePassage("doc-1", "p-1", "private one"),
                    SourcePassage("doc-2", "p-2", "private two"),
                ),
            )

    class Delegate:
        calls = 0

        def read_initial(self, *_args: object) -> InitialReport:
            self.calls += 1
            cause = ReaderOutputInvalid(
                provider_calls=2,
                reported_cost_usd=0.01,
                prompt_tokens=100,
                completion_tokens=20,
                latency_seconds=1.0,
                validation_errors=("schema_validation_failed: private response",),
            )
            raise ExpectedResearchInterruption(
                "reader returned invalid evidence", reason_code="reader_output_invalid"
            ) from cause

        def read_document(self, *_args: object) -> tuple[QuoteRecord, ...]:
            raise AssertionError("not used")

    class UnusedAgent:
        def decide(self, *_args: object) -> None:
            raise AssertionError("initial failure must not reach lead")

        def research(self, *_args: object) -> None:
            raise AssertionError("initial failure must not reach researcher")

    class Finalizer:
        def finalize(self, *_args: object) -> FinalAnswer:
            return FinalAnswer("", (), "initial reader failed")

    delegate = Delegate()
    reader = ServerlessDocumentReaderBackend(
        object(),  # type: ignore[arg-type]
        registry=DocumentProvenanceRegistry(),
        delegate=delegate,
        max_documents=2,
    )
    controller = ThinResearchController(
        search=Search(),
        reader=reader,
        lead=UnusedAgent(),
        researcher=UnusedAgent(),
        finalizer=Finalizer(),
    )

    run = controller.run(case)

    assert delegate.calls == 3  # packet, then each document packet
    assert run.stop_reason == "initial_reader_interrupted"
    assert run.interruption_codes == (
        "reader_output_invalid",
        "reader_invalid_schema_validation_failed",
    )


def test_reader_reuses_immutable_full_document_across_search_results() -> None:
    case = _case()
    registry = DocumentProvenanceRegistry()
    registry.register(DocumentProvenance(RELEASE, "doc-1", "1" * 64))

    class Client:
        deadline_seconds = 30.0

        def __init__(self) -> None:
            self.calls = 0

        def read_full(
            self,
            provenance: DocumentProvenance,
            *,
            deadline_seconds: float | None = None,
        ) -> object:
            assert deadline_seconds is not None and deadline_seconds > 0
            self.calls += 1
            content = "complete immutable document"
            return type(
                "Response",
                (),
                {
                    "corpus_release": provenance.corpus_release,
                    "document_id": provenance.document_id,
                    "document_hash": provenance.document_hash,
                    "content": content,
                },
            )()

    class Delegate:
        def read_initial(self, _case: object, _result: object) -> InitialReport:
            raise AssertionError("not used")

        def read_document(
            self,
            _case_identity: object,
            result: SearchResult,
            focused_question: str,
        ) -> tuple[QuoteRecord, ...]:
            passage = result.passages[0]
            return (
                QuoteRecord(
                    "quote-" + hashlib.sha256(focused_question.encode()).hexdigest(),
                    passage.document_id,
                    passage.passage_id,
                    passage.text,
                    focused_question,
                ),
            )

    client = Client()
    reader = ServerlessDocumentReaderBackend(
        client,  # type: ignore[arg-type]
        registry=registry,
        delegate=Delegate(),
        max_documents=1,
    )
    first = SearchResult(
        _event(case),
        (SourcePassage("doc-1", "p-1", "first snippet"),),
    )
    second = SearchResult(
        _event(case),
        (SourcePassage("doc-1", "p-2", "second snippet"),),
    )

    reader.read_document((case.qid, case.question_sha256), first, "first focus")
    reader.read_document((case.qid, case.question_sha256), second, "second focus")

    assert client.calls == 1


def test_reader_gives_each_selected_document_its_own_fetch_deadline() -> None:
    case = _case()
    registry = DocumentProvenanceRegistry()
    registry.register(DocumentProvenance(RELEASE, "doc-1", "1" * 64))
    registry.register(DocumentProvenance(RELEASE, "doc-2", "2" * 64))

    class Client:
        deadline_seconds = 10.0

        def __init__(self) -> None:
            self.deadlines: list[float] = []

        def read_full(
            self,
            provenance: DocumentProvenance,
            *,
            deadline_seconds: float | None = None,
        ) -> object:
            assert deadline_seconds is not None
            self.deadlines.append(deadline_seconds)
            content = f"full text for {provenance.document_id}"
            return type(
                "Response",
                (),
                {
                    "corpus_release": provenance.corpus_release,
                    "document_id": provenance.document_id,
                    "document_hash": provenance.document_hash,
                    "content": content,
                },
            )()

    class Delegate:
        def read_initial(self, _case: object, _result: object) -> InitialReport:
            raise AssertionError("not used")

        def read_document(
            self,
            _case_identity: object,
            result: SearchResult,
            _focused_question: str,
        ) -> tuple[QuoteRecord, ...]:
            passage = result.passages[0]
            return (
                QuoteRecord(
                    "quote-" + passage.document_id,
                    passage.document_id,
                    passage.passage_id,
                    passage.text,
                    "observation",
                ),
            )

    client = Client()
    reader = ServerlessDocumentReaderBackend(
        client,  # type: ignore[arg-type]
        registry=registry,
        delegate=Delegate(),
        max_documents=2,
    )
    result = SearchResult(
        _event(case),
        (
            SourcePassage("doc-1", "p-1", "snippet one"),
            SourcePassage("doc-2", "p-2", "snippet two"),
        ),
    )

    reader.read_document((case.qid, case.question_sha256), result, "verify target")

    assert client.deadlines == [10.0, 10.0]


def test_paged_client_read_remains_available_for_other_callers() -> None:
    state = _State()
    state.read_responses = [
        {
            "corpus_release": RELEASE,
            "document_id": "doc-1",
            "document_hash": DOCUMENT_HASH,
            "content": "نافذة الوثيقة الأصلية ",
            "start_char": 0,
            "end_char": 23,
            "next_cursor": "page-two",
        },
        {
            "corpus_release": RELEASE,
            "document_id": "doc-1",
            "document_hash": DOCUMENT_HASH,
            "content": "الحقيقة المطلوبة",
            "start_char": 23,
            "end_char": 40,
            "next_cursor": None,
        },
    ]
    with _server(state) as endpoint:
        client = ServerlessRetrievalClient(endpoint, "secret-token")
        provenance = DocumentProvenanceRegistry()
        provenance.register(DocumentProvenance(RELEASE, "doc-1", DOCUMENT_HASH))
        first = client.read(provenance.require("doc-1"))
        second = client.read(provenance.require("doc-1"), cursor=first.next_cursor)

    assert first.next_cursor == "page-two"
    assert second.next_cursor is None
    assert state.requests[0][2]["cursor"] is None
    assert state.requests[1][2]["cursor"] == "page-two"


def test_full_read_rejects_content_that_does_not_match_document_hash() -> None:
    state = _State()
    state.read_responses = [
        {
            "corpus_release": RELEASE,
            "document_id": "doc-1",
            "document_hash": DOCUMENT_HASH,
            "content": "different content",
            "start_char": 0,
            "end_char": len("different content"),
            "next_cursor": None,
        }
    ]
    with _server(state) as endpoint:
        client = ServerlessRetrievalClient(endpoint, "secret-token")

        with pytest.raises(ServerlessRetrievalError) as caught:
            client.read_full(DocumentProvenance(RELEASE, "doc-1", DOCUMENT_HASH))

    assert caught.value.code == "DOCUMENT_CONTENT_MISMATCH"


def test_search_rejects_passage_hash_mismatch_without_leaking_token() -> None:
    state = _State()
    with _server(state) as endpoint:
        client = ServerlessRetrievalClient(endpoint, "secret-token")
        registry = DocumentProvenanceRegistry()
        backend = ServerlessSearchBackend(client, registry=registry)
        case = _case()
        global PASSAGE_HASH
        original = PASSAGE_HASH
        PASSAGE_HASH = "0" * 64
        try:
            with pytest.raises(ServerlessRetrievalError) as raised:
                backend.search(case, _event(case))
        finally:
            PASSAGE_HASH = original

    assert "hash" in str(raised.value).lower()
    assert "secret-token" not in str(raised.value)


def test_followup_reader_requires_explicit_bounded_selection() -> None:
    case = _case()
    reader = ServerlessDocumentReaderBackend(
        object(),  # type: ignore[arg-type]
        registry=DocumentProvenanceRegistry(),
        delegate=object(),  # type: ignore[arg-type]
        max_documents=3,
    )
    unselected_result = SearchResult(
        _event(case),
        tuple(
            SourcePassage(f"doc-{index}", f"passage-{index}", "snippet")
            for index in range(1, 11)
        ),
    )

    with pytest.raises(ValueError, match="explicit, bounded document selection"):
        reader.read_document(
            (case.qid, case.question_sha256), unselected_result, "find the fact"
        )


def test_partial_selected_read_is_not_cached_as_complete() -> None:
    case = _case()
    registry = DocumentProvenanceRegistry()
    for document_id in ("doc-1", "doc-2"):
        registry.register(DocumentProvenance(RELEASE, document_id, "1" * 64))

    class Search:
        def search(self, _case: CaseIdentity, event: SearchEvent) -> SearchResult:
            return SearchResult(
                event,
                (
                    SourcePassage("doc-1", "p-1", "first snippet"),
                    SourcePassage("doc-2", "p-2", "second snippet"),
                ),
            )

    class Client:
        deadline_seconds = 30.0

        def read_full(
            self,
            provenance: DocumentProvenance,
            *,
            deadline_seconds: float | None = None,
        ) -> object:
            assert deadline_seconds == 30.0
            content = f"evidence from {provenance.document_id}"
            return type(
                "Response",
                (),
                {
                    "corpus_release": provenance.corpus_release,
                    "document_id": provenance.document_id,
                    "document_hash": provenance.document_hash,
                    "content": content,
                },
            )()

    class Delegate:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def read_initial(self, _case: object, _result: object) -> InitialReport:
            raise AssertionError("not used")

        def read_document(
            self,
            _case_identity: object,
            result: SearchResult,
            _focused_question: str,
        ) -> tuple[QuoteRecord, ...]:
            passage = result.passages[0]
            self.calls.append(passage.document_id)
            if passage.document_id == "doc-1" and self.calls.count("doc-1") == 1:
                raise ExpectedResearchInterruption(
                    "temporary reader failure", reason_code="reader_output_invalid"
                )
            return (
                QuoteRecord(
                    "quote-" + passage.document_id,
                    passage.document_id,
                    passage.passage_id,
                    passage.text,
                    "supported observation",
                ),
            )

    delegate = Delegate()
    reader = ServerlessDocumentReaderBackend(
        Client(),  # type: ignore[arg-type]
        registry=registry,
        delegate=delegate,
        max_documents=2,
    )
    tools = WorkerTools(
        search=Search(),
        reader=reader,
        case=case,
        assignment=ResearchAssignment("research", 1, "Find evidence", ()),
        max_searches=1,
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
        max_total_reads=3,
    )
    result = tools.search("focused evidence", "find evidence")

    selected = ("doc-1", "doc-2")
    first = tools.read(result, "which document supports it", document_ids=selected)
    second = tools.read(result, "which document supports it", document_ids=selected)
    third = tools.read(result, "which document supports it", document_ids=selected)

    assert {quote.document_id for quote in first} == {"doc-2"}
    assert {quote.document_id for quote in second} == {"doc-1", "doc-2"}
    assert third == second
    assert delegate.calls == ["doc-1", "doc-2", "doc-1", "doc-2"]
    assert tools.cache_hits == 1


class _OneResultSearch:
    def search(self, case: CaseIdentity, event: SearchEvent) -> SearchResult:
        return SearchResult(
            event,
            (SourcePassage("doc-1", "passage-1", "short snippet"),),
        )


class _CanonicalEvidenceReader:
    def read_initial(self, case: CaseIdentity, result: SearchResult) -> InitialReport:
        return InitialReport(case.qid, case.question_sha256, (), "")

    def read_document(
        self,
        case_identity: tuple[str, str],
        result: SearchResult,
        focused_question: str,
    ) -> ReadEvidence:
        passage = SourcePassage(
            "doc-1",
            "read-window-1",
            "canonical document contains decisive fact",
        )
        quote = QuoteRecord(
            "quote-canonical-1",
            "doc-1",
            "read-window-1",
            "decisive fact",
            "The canonical document supports the fact.",
        )
        return ReadEvidence((passage,), (quote,))


def test_worker_registers_canonical_read_windows_before_quote_validation() -> None:
    case = _case()
    sources: dict[tuple[str, str], SourcePassage] = {}
    tools = WorkerTools(
        search=_OneResultSearch(),
        reader=_CanonicalEvidenceReader(),
        case=case,
        assignment=ResearchAssignment("worker-1", 1, "resolve title", ()),
        max_searches=2,
        max_reads=2,
        source_registry=sources,
        seen_query_keys={case.question.casefold()},
        read_usage={
            "total_reads": 0,
            "backend_calls": 0,
            "worker_invocations": 0,
            "cache_hits": 0,
        },
        read_cache={},
        max_total_reads=4,
    )

    result = tools.search("MRC-5 study title", "find the exact paper title")
    quotes = tools.read(result, "Which title does the document establish?")

    assert quotes[0].passage_id == "read-window-1"
    assert sources[("doc-1", "read-window-1")].text.startswith("canonical")
