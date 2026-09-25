from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from mast_retrieval.thin_controller import (
    CaseIdentity,
    InitialReport,
    QuoteRecord,
    ReadEvidence,
    ResearchAssignment,
    SearchEvent,
    SearchResult,
    SourcePassage,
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
DOCUMENT_HASH = "b" * 64
PASSAGE_HASH = hashlib.sha256("دليل عربي كامل".encode()).hexdigest()


class _State:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        self.search_statuses: list[int] = []
        self.read_responses: list[dict[str, Any]] = []


@contextmanager
def _server(state: _State) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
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
                                    "code": "NOT_READY",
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

    def read_initial(
        self, case: CaseIdentity, result: SearchResult
    ) -> InitialReport:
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
        def read_full(self, provenance: DocumentProvenance) -> object:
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


class _OneResultSearch:
    def search(self, case: CaseIdentity, event: SearchEvent) -> SearchResult:
        return SearchResult(
            event,
            (SourcePassage("doc-1", "passage-1", "short snippet"),),
        )


class _CanonicalEvidenceReader:
    def read_initial(
        self, case: CaseIdentity, result: SearchResult
    ) -> InitialReport:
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
