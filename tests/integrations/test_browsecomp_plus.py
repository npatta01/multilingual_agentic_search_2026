from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from mast_retrieval.integrations.browsecomp_plus import (
    BrowseCompConfig,
    BrowseCompRetrievalAdapter,
    BrowseCompServiceError,
    SearchTrace,
)


def _search_response(
    *,
    release: str = "release-1",
    first_hash: str = "sha256:doc-1",
) -> dict[str, object]:
    return {
        "request_id": "req-search",
        "corpus_release": release,
        "profile": "interactive",
        "config_fingerprint": "config-1",
        "effective_options": {
            "candidate_passages": {
                "semantic_primary": 128,
                "lexical_primary": 32,
            },
            "result_documents": 5,
            "result_passages_per_document": 3,
        },
        "underfilled": True,
        "underfill_reason": "corpus_exhaustion",
        "results": [
            {
                "document_id": "doc-1",
                "document_hash": first_hash,
                "title": "First",
                "rank": 1,
                "passages": [
                    {
                        "passage_id": "passage-1",
                        "text_sha256": "sha256:passage-1",
                        "text": "first passage",
                        "start_char": 0,
                        "end_char": 13,
                    },
                    {
                        "passage_id": "passage-2",
                        "text_sha256": "sha256:passage-2",
                        "text": "second passage",
                        "start_char": 20,
                        "end_char": 34,
                    },
                ],
            },
            {
                "document_id": "doc-2",
                "document_hash": "sha256:doc-2",
                "title": None,
                "rank": 2,
                "passages": [
                    {
                        "passage_id": "passage-3",
                        "text_sha256": "sha256:passage-3",
                        "text": "third passage",
                        "start_char": 0,
                        "end_char": 13,
                    }
                ],
            },
        ],
        "timings_ms": {
            "retrieval": 1.0,
            "candidate_merge": 0.1,
            "rerank": 2.0,
            "total": 3.1,
        },
    }


def _read_response() -> dict[str, object]:
    return {
        "corpus_release": "release-1",
        "document_id": "doc-1",
        "document_hash": "sha256:doc-1",
        "content": "complete original document",
        "start_char": 0,
        "end_char": 26,
        "next_cursor": None,
    }


def _adapter(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    delays: list[float] | None = None,
    auto_ready: bool = True,
    trace_sink: Callable[[SearchTrace], None] | None = None,
) -> BrowseCompRetrievalAdapter:
    def transport(request: httpx.Request) -> httpx.Response:
        if auto_ready and request.method == "GET" and request.url.path == "/ping":
            return httpx.Response(200)
        return handler(request)

    client = httpx.Client(
        transport=httpx.MockTransport(transport),
        base_url="https://endpoint.example",
    )
    return BrowseCompRetrievalAdapter(
        BrowseCompConfig(
            endpoint_base="https://endpoint.example/",
            api_key="test-key",
            retry_delays_seconds=(5.0, 10.0, 20.0),
        ),
        client=client,
        sleep=(delays if delays is not None else []).append,
        trace_sink=trace_sink,
    )


def test_search_preserves_query_and_converts_ranked_documents() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/search"
        assert request.headers["authorization"] == "Bearer test-key"
        assert json.loads(request.read()) == {
            "query": "ursprüngliche Frage",
            "profile": "interactive",
            "options": {"result_documents": 5},
        }
        return httpx.Response(200, json=_search_response())

    assert _adapter(handler).search("ursprüngliche Frage") == [
        {"docid": "doc-1", "text": "first passage\n\nsecond passage"},
        {"docid": "doc-2", "text": "third passage"},
    ]


def test_pod_proxy_mode_omits_authorization_header() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        assert request.headers["user-agent"] == "curl/8.10.1"
        if request.url.path == "/ping":
            return httpx.Response(200)
        assert request.url.path == "/search"
        return httpx.Response(200, json=_search_response())

    client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="https://pod.proxy.runpod.net",
    )
    adapter = BrowseCompRetrievalAdapter(
        BrowseCompConfig(
            endpoint_base="https://pod.proxy.runpod.net",
            api_key=None,
        ),
        client=client,
    )
    assert len(adapter.search("question")) == 2


def test_unknown_document_does_not_call_service() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise AssertionError("unknown documents must not reach the service")

    assert _adapter(handler).get_document("unknown") is None
    assert calls == 0


def test_get_document_uses_identity_from_preceding_search() -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/search":
            return httpx.Response(200, json=_search_response())
        assert json.loads(request.read()) == {
            "corpus_release": "release-1",
            "document_id": "doc-1",
            "document_hash": "sha256:doc-1",
            "mode": "full",
        }
        return httpx.Response(200, json=_read_response())

    adapter = _adapter(handler)
    adapter.search("Frage")

    assert adapter.get_document("doc-1") == {
        "docid": "doc-1",
        "text": "complete original document",
    }
    assert paths == ["/search", "/read"]


def test_conflicting_document_identity_is_rejected() -> None:
    search_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal search_calls
        search_calls += 1
        if search_calls == 1:
            return httpx.Response(200, json=_search_response())
        return httpx.Response(200, json=_search_response(first_hash="sha256:changed"))

    adapter = _adapter(handler)
    adapter.search("first")

    with pytest.raises(BrowseCompServiceError) as caught:
        adapter.search("second")

    assert caught.value.code == "DOCUMENT_IDENTITY_CONFLICT"
    assert caught.value.retryable is False


def test_non_retryable_service_error_is_not_retried() -> None:
    calls = 0
    delays: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _error_response("INVALID_REQUEST", retryable=False, status=400)

    with pytest.raises(BrowseCompServiceError) as caught:
        _adapter(handler, delays=delays).search("question")

    assert caught.value.code == "INVALID_REQUEST"
    assert calls == 1
    assert delays == []


def test_retryable_service_error_retries_then_succeeds() -> None:
    calls = 0
    delays: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _error_response("NOT_READY", retryable=True, status=503)
        return httpx.Response(200, json=_search_response())

    results = _adapter(handler, delays=delays).search("question")

    assert results[0]["docid"] == "doc-1"
    assert calls == 2
    assert delays == [5.0]


def test_retryable_service_error_stops_after_bounded_attempts() -> None:
    calls = 0
    delays: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _error_response("NOT_READY", retryable=True, status=503)

    with pytest.raises(BrowseCompServiceError) as caught:
        _adapter(handler, delays=delays).search("question")

    assert caught.value.code == "NOT_READY"
    assert calls == 4
    assert delays == [5.0, 10.0, 20.0]


def test_malformed_success_is_not_retried_or_leaked() -> None:
    calls = 0
    delays: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"authorization": "test-key"})

    with pytest.raises(BrowseCompServiceError) as caught:
        _adapter(handler, delays=delays).search("question")

    assert caught.value.code == "INVALID_SERVICE_RESPONSE"
    assert caught.value.retryable is False
    assert "test-key" not in str(caught.value)
    assert calls == 1
    assert delays == []


def test_readiness_can_outlast_request_retry_schedule() -> None:
    ping_calls = 0
    delays: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal ping_calls
        if request.method == "GET":
            ping_calls += 1
            return httpx.Response(204 if ping_calls <= 8 else 200)
        return httpx.Response(200, json=_search_response())

    results = _adapter(handler, delays=delays, auto_ready=False).search("question")

    assert results[0]["docid"] == "doc-1"
    assert ping_calls == 9
    assert delays == [5.0] * 8


def test_search_emits_sanitized_retrieval_trace() -> None:
    traces: list[SearchTrace] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_search_response())

    _adapter(handler, trace_sink=traces.append).search("private question")

    assert len(traces) == 1
    assert traces[0].request_id == "req-search"
    assert traces[0].config_fingerprint == "config-1"
    assert traces[0].effective_options["result_documents"] == 5
    assert traces[0].underfilled is True
    assert traces[0].attempts == 1
    assert traces[0].client_latency_ms >= 0
    assert "private question" not in repr(traces[0])


def _error_response(code: str, *, retryable: bool, status: int) -> httpx.Response:
    return httpx.Response(
        status,
        json={
            "error": {
                "code": code,
                "message": "service unavailable" if retryable else "invalid request",
                "retryable": retryable,
                "request_id": "req-error",
            }
        },
    )
