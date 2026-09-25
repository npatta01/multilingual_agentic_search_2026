"""Authenticated RunPod retrieval adapters for the thin research controller."""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar
from urllib.parse import urlsplit

import httpx
import msgspec

from mast_retrieval.thin_controller import (
    CaseIdentity,
    ExpectedResearchInterruption,
    InitialReport,
    QuoteRecord,
    ReaderBackend,
    ReadEvidence,
    SearchBackend,
    SearchEvent,
    SearchResult,
    SourcePassage,
)

_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}\Z")
_RETRYABLE_STATUSES = frozenset({429, 503, 504})
_ResponseT = TypeVar("_ResponseT")


class ServerlessRetrievalError(ExpectedResearchInterruption):
    """A sanitized retrieval-service failure safe for controller handling."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str = "RETRIEVAL_UNAVAILABLE",
        retryable: bool = False,
    ) -> None:
        normalized_code = code.strip().casefold()
        if not re.fullmatch(r"[a-z0-9_]{1,64}", normalized_code):
            normalized_code = "unavailable"
        reason_code = (
            normalized_code
            if normalized_code.startswith("retrieval_")
            else f"retrieval_{normalized_code}"
        )
        super().__init__(message, reason_code=reason_code)
        self.status_code = status_code
        self.code = code
        self.retryable = retryable


class _WirePassage(msgspec.Struct, frozen=True):
    passage_id: str
    text_sha256: str
    text: str
    start_char: int
    end_char: int


class _WireDocument(msgspec.Struct, frozen=True):
    document_id: str
    document_hash: str
    rank: int
    passages: tuple[_WirePassage, ...]
    title: str | None = None


class _WireSearchResponse(msgspec.Struct, frozen=True):
    request_id: str
    corpus_release: str
    profile: str
    config_fingerprint: str
    effective_options: dict[str, Any]
    underfilled: bool
    results: tuple[_WireDocument, ...]
    timings_ms: dict[str, float]
    underfill_reason: str | None = None


class _WireReadResponse(msgspec.Struct, frozen=True):
    corpus_release: str
    document_id: str
    document_hash: str
    content: str
    start_char: int
    end_char: int
    next_cursor: str | None


class _WireErrorBody(msgspec.Struct, frozen=True):
    code: str = "RETRIEVAL_UNAVAILABLE"
    message: str = "retrieval service request failed"
    retryable: bool = False
    request_id: str = ""


class _WireError(msgspec.Struct, frozen=True):
    error: _WireErrorBody


@dataclass(frozen=True, slots=True)
class DocumentProvenance:
    corpus_release: str
    document_id: str
    document_hash: str


class DocumentProvenanceRegistry:
    """Retain immutable service identities without storing query text."""

    def __init__(self) -> None:
        self._documents: dict[str, DocumentProvenance] = {}

    def register(self, provenance: DocumentProvenance) -> None:
        existing = self._documents.get(provenance.document_id)
        if existing is not None and existing != provenance:
            raise ServerlessRetrievalError(
                "retrieval service returned conflicting document provenance"
            )
        self._documents[provenance.document_id] = provenance

    def require(self, document_id: str) -> DocumentProvenance:
        try:
            return self._documents[document_id]
        except KeyError:
            raise ServerlessRetrievalError(
                "document provenance is unavailable for canonical read"
            ) from None


class ServerlessRetrievalClient:
    """Small strict client for the load-balanced `/search` and `/read` API."""

    def __init__(
        self,
        endpoint_url: str,
        api_key: str,
        *,
        request_timeout_seconds: float = 30.0,
        deadline_seconds: float = 240.0,
        max_attempts: int = 4,
        max_response_bytes: int = 32 * 1024 * 1024,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        http_client: httpx.Client | None = None,
    ) -> None:
        endpoint = endpoint_url.rstrip("/")
        parsed = urlsplit(endpoint)
        local_http = parsed.scheme == "http" and parsed.hostname in {
            "127.0.0.1",
            "localhost",
            "::1",
        }
        if not endpoint or (parsed.scheme != "https" and not local_http):
            raise ValueError("serverless endpoint must use HTTPS")
        if not api_key:
            raise ValueError("serverless API key is required")
        if (
            not math.isfinite(request_timeout_seconds)
            or request_timeout_seconds <= 0
            or not math.isfinite(deadline_seconds)
            or deadline_seconds <= 0
            or type(max_attempts) is not int
            or max_attempts <= 0
            or type(max_response_bytes) is not int
            or max_response_bytes <= 0
        ):
            raise ValueError("serverless client bounds are invalid")
        self.endpoint = endpoint
        self.request_timeout_seconds = request_timeout_seconds
        self.deadline_seconds = deadline_seconds
        self.max_attempts = max_attempts
        self.max_response_bytes = max_response_bytes
        self._sleep = sleep
        self._monotonic = monotonic
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"},
            follow_redirects=False,
        )

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> ServerlessRetrievalClient:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def search(
        self,
        query: str,
        *,
        profile: str,
        result_documents: int,
        result_passages_per_document: int,
    ) -> _WireSearchResponse:
        payload = {
            "query": query,
            "profile": profile,
            "options": {
                "result_documents": result_documents,
                "result_passages_per_document": result_passages_per_document,
            },
        }
        return self._post("/search", payload, _WireSearchResponse)

    def read(
        self,
        provenance: DocumentProvenance,
        *,
        cursor: str | None = None,
        max_tokens: int = 4096,
    ) -> _WireReadResponse:
        payload = {
            "corpus_release": provenance.corpus_release,
            "document_id": provenance.document_id,
            "document_hash": provenance.document_hash,
            "cursor": cursor,
            "max_tokens": max_tokens,
        }
        response = self._post("/read", payload, _WireReadResponse)
        if (
            response.corpus_release != provenance.corpus_release
            or response.document_id != provenance.document_id
            or response.document_hash != provenance.document_hash
        ):
            raise ServerlessRetrievalError(
                "canonical read response does not match requested provenance"
            )
        if response.start_char < 0 or response.end_char < response.start_char:
            raise ServerlessRetrievalError("canonical read returned invalid offsets")
        return response

    def read_full(self, provenance: DocumentProvenance) -> _WireReadResponse:
        """Fetch one complete canonical document in a single logical request."""
        payload = {
            "corpus_release": provenance.corpus_release,
            "document_id": provenance.document_id,
            "document_hash": provenance.document_hash,
            "mode": "full",
        }
        response = self._post("/read", payload, _WireReadResponse)
        if (
            response.corpus_release != provenance.corpus_release
            or response.document_id != provenance.document_id
            or response.document_hash != provenance.document_hash
        ):
            raise ServerlessRetrievalError(
                "canonical read response does not match requested provenance"
            )
        if (
            response.start_char != 0
            or response.end_char != len(response.content)
            or response.next_cursor is not None
        ):
            raise ServerlessRetrievalError(
                "full canonical read returned incomplete content"
            )
        return response

    def _post(
        self,
        path: str,
        payload: object,
        response_type: type[_ResponseT],
    ) -> _ResponseT:
        started = self._monotonic()
        last_error: ServerlessRetrievalError | None = None
        for attempt in range(1, self.max_attempts + 1):
            remaining = self.deadline_seconds - (self._monotonic() - started)
            if remaining <= 0:
                break
            try:
                response = self._http.post(
                    f"{self.endpoint}{path}",
                    json=payload,
                    timeout=min(self.request_timeout_seconds, remaining),
                )
            except (httpx.TimeoutException, httpx.TransportError):
                last_error = ServerlessRetrievalError(
                    "retrieval service transport failed",
                    retryable=True,
                )
                if attempt == self.max_attempts:
                    break
                self._sleep(
                    min(_retry_after_seconds(None, attempt), max(0.0, remaining))
                )
                continue
            if len(response.content) > self.max_response_bytes:
                raise ServerlessRetrievalError(
                    "retrieval service response exceeds the byte limit"
                )
            if response.status_code == 200:
                try:
                    return msgspec.json.decode(
                        response.content, type=response_type
                    )
                except msgspec.DecodeError:
                    raise ServerlessRetrievalError(
                        "retrieval service returned an invalid response"
                    ) from None
            retryable = response.status_code in _RETRYABLE_STATUSES
            code = f"HTTP_{response.status_code}"
            message = "retrieval service request failed"
            try:
                decoded = msgspec.json.decode(response.content, type=_WireError)
                code = decoded.error.code or code
                message = decoded.error.message or message
                retryable = retryable and decoded.error.retryable
            except msgspec.DecodeError:
                pass
            last_error = ServerlessRetrievalError(
                message,
                status_code=response.status_code,
                code=code,
                retryable=retryable,
            )
            if not retryable or attempt == self.max_attempts:
                raise last_error
            delay = _retry_after_seconds(response.headers.get("Retry-After"), attempt)
            self._sleep(min(delay, max(0.0, remaining)))
        if last_error is not None:
            raise last_error
        raise ServerlessRetrievalError(
            "retrieval service deadline exceeded", retryable=True
        )


class ServerlessSearchBackend(SearchBackend):
    def __init__(
        self,
        client: ServerlessRetrievalClient,
        *,
        registry: DocumentProvenanceRegistry,
        profile: str = "interactive",
        result_documents: int = 10,
        result_passages_per_document: int = 3,
    ) -> None:
        if not profile or result_documents <= 0 or result_passages_per_document <= 0:
            raise ValueError("serverless search options are invalid")
        self.client = client
        self.registry = registry
        self.profile = profile
        self.result_documents = result_documents
        self.result_passages_per_document = result_passages_per_document

    def search(self, case: CaseIdentity, event: SearchEvent) -> SearchResult:
        if event.qid != case.qid or event.case_question_sha256 != case.question_sha256:
            raise ValueError("search event case identity mismatch")
        if event.original_query != (event.query == case.question):
            raise ValueError("search event original-query identity is invalid")
        query_sha256 = hashlib.sha256(event.query.encode()).hexdigest()
        if query_sha256 != event.search_query_sha256:
            raise ValueError("search event query hash is invalid")
        response = self.client.search(
            event.query,
            profile=self.profile,
            result_documents=self.result_documents,
            result_passages_per_document=self.result_passages_per_document,
        )
        if response.profile != self.profile or not _valid_digest(
            response.corpus_release
        ):
            raise ServerlessRetrievalError("search response identity is invalid")
        passages: list[SourcePassage] = []
        seen: set[tuple[str, str]] = set()
        for document in sorted(response.results, key=lambda row: row.rank):
            _require_identifier(document.document_id, "document")
            if not _valid_digest(document.document_hash):
                raise ServerlessRetrievalError("document hash is invalid")
            provenance = DocumentProvenance(
                response.corpus_release,
                document.document_id,
                document.document_hash,
            )
            self.registry.register(provenance)
            for passage in document.passages:
                _require_identifier(passage.passage_id, "passage")
                key = (document.document_id, passage.passage_id)
                if key in seen:
                    raise ServerlessRetrievalError(
                        "search response contains duplicate passages"
                    )
                seen.add(key)
                if not _digest_matches(passage.text_sha256, passage.text):
                    raise ServerlessRetrievalError("passage text hash is invalid")
                if passage.start_char < 0 or passage.end_char < passage.start_char:
                    raise ServerlessRetrievalError("passage offsets are invalid")
                passages.append(
                    SourcePassage(
                        document.document_id,
                        passage.passage_id,
                        passage.text,
                        corpus_release=response.corpus_release,
                        document_hash=document.document_hash,
                        start_char=passage.start_char,
                        end_char=passage.end_char,
                    )
                )
        if not passages:
            raise ServerlessRetrievalError(
                "retrieval service returned no passages",
                code="RETRIEVAL_EMPTY",
                retryable=False,
            )
        return SearchResult(event, tuple(passages))


class ServerlessDocumentReaderBackend(ReaderBackend):
    """Fetch complete canonical documents, then isolate extraction in the reader."""

    def __init__(
        self,
        client: ServerlessRetrievalClient,
        *,
        registry: DocumentProvenanceRegistry,
        delegate: ReaderBackend,
        max_documents: int = 5,
    ) -> None:
        if max_documents <= 0:
            raise ValueError("serverless reader bounds are invalid")
        self.client = client
        self.registry = registry
        self.delegate = delegate
        self.max_documents = max_documents

    def read_initial(
        self, case: CaseIdentity, result: SearchResult
    ) -> InitialReport:
        return self.delegate.read_initial(case, result)

    def read_document(
        self,
        case_identity: tuple[str, str],
        result: SearchResult,
        focused_question: str,
    ) -> ReadEvidence:
        document_ids = tuple(
            dict.fromkeys(passage.document_id for passage in result.passages)
        )[: self.max_documents]
        documents: list[SourcePassage] = []
        extracted_passages: list[SourcePassage] = []
        quotes: list[QuoteRecord] = []
        for document_id in document_ids:
            provenance = self.registry.require(document_id)
            response = self.client.read_full(provenance)
            identity = hashlib.sha256(
                "\0".join(
                    (
                        response.corpus_release,
                        response.document_id,
                        response.document_hash,
                        hashlib.sha256(response.content.encode()).hexdigest(),
                    )
                ).encode()
            ).hexdigest()
            document = SourcePassage(
                response.document_id,
                f"full-{identity[:32]}",
                response.content,
                corpus_release=response.corpus_release,
                document_hash=response.document_hash,
                start_char=0,
                end_char=len(response.content),
            )
            documents.append(document)
            isolated = SearchResult(result.event, (document,))
            extracted = self.delegate.read_document(
                case_identity, isolated, focused_question
            )
            if isinstance(extracted, ReadEvidence):
                extracted_passages.extend(extracted.passages)
                quotes.extend(extracted.quotes)
            else:
                quotes.extend(extracted)
        unique_passages = {
            (passage.document_id, passage.passage_id): passage
            for passage in (*documents, *extracted_passages)
        }
        unique_quotes = {quote.quote_id: quote for quote in quotes}
        return ReadEvidence(
            tuple(unique_passages.values()),
            tuple(unique_quotes.values()),
        )


class ServerlessControllerAdapters:
    """One shared provenance boundary for a live controller instance."""

    def __init__(
        self,
        client: ServerlessRetrievalClient,
        *,
        profile: str = "interactive",
        result_documents: int = 10,
        result_passages_per_document: int = 3,
        max_read_documents: int = 5,
    ) -> None:
        self.client = client
        self.registry = DocumentProvenanceRegistry()
        self.search = ServerlessSearchBackend(
            client,
            registry=self.registry,
            profile=profile,
            result_documents=result_documents,
            result_passages_per_document=result_passages_per_document,
        )
        self.max_read_documents = max_read_documents

    def wrap_reader(self, delegate: ReaderBackend) -> ReaderBackend:
        return ServerlessDocumentReaderBackend(
            self.client,
            registry=self.registry,
            delegate=delegate,
            max_documents=self.max_read_documents,
        )


def _retry_after_seconds(value: str | None, attempt: int) -> float:
    if value is not None:
        try:
            parsed = float(value)
        except ValueError:
            parsed = -1.0
        if math.isfinite(parsed) and parsed >= 0:
            return min(parsed, 20.0)
    return min(float(5 * 2 ** (attempt - 1)), 20.0)


def _normalized_digest(value: str) -> str:
    return value.removeprefix("sha256:")


def _valid_digest(value: str) -> bool:
    normalized = _normalized_digest(value)
    return len(normalized) == 64 and all(
        char in "0123456789abcdef" for char in normalized
    )


def _digest_matches(declared: str, text: str) -> bool:
    return _valid_digest(declared) and _normalized_digest(declared) == hashlib.sha256(
        text.encode()
    ).hexdigest()


def _require_identifier(value: str, label: str) -> None:
    if not _IDENTIFIER_RE.fullmatch(value):
        raise ServerlessRetrievalError(f"{label} identifier is invalid")


__all__ = [
    "DocumentProvenance",
    "DocumentProvenanceRegistry",
    "ServerlessDocumentReaderBackend",
    "ServerlessControllerAdapters",
    "ServerlessRetrievalClient",
    "ServerlessRetrievalError",
    "ServerlessSearchBackend",
]
