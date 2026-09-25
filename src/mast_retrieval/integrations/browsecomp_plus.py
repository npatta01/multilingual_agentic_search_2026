"""BrowseComp-Plus adapter for the MAST retrieval HTTP service."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from mast_retrieval.serving.contracts import (
    ErrorResponse,
    ReadResponse,
    SearchOptionsRequest,
    SearchRequest,
    SearchResponse,
)

_ResponseT = TypeVar("_ResponseT", bound=BaseModel)
_TRANSIENT_STATUS_CODES = frozenset({429, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class BrowseCompConfig:
    endpoint_base: str
    api_key: str | None = None
    profile: str = "interactive"
    result_documents: int = 5
    timeout_seconds: float = 180.0
    retry_delays_seconds: tuple[float, ...] = (5.0, 10.0, 20.0)
    readiness_deadline_seconds: float = 300.0
    readiness_poll_seconds: float = 5.0
    readiness_cache_seconds: float = 30.0

    def __post_init__(self) -> None:
        if not self.endpoint_base.strip():
            raise ValueError("endpoint_base is required")
        if self.api_key is not None and not self.api_key:
            raise ValueError("api_key cannot be empty")
        if not self.profile.strip():
            raise ValueError("profile is required")
        if type(self.result_documents) is not int or self.result_documents <= 0:
            raise ValueError("result_documents must be a positive integer")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if any(delay < 0 for delay in self.retry_delays_seconds):
            raise ValueError("retry delays cannot be negative")
        if self.readiness_deadline_seconds <= 0:
            raise ValueError("readiness deadline must be positive")
        if self.readiness_poll_seconds <= 0:
            raise ValueError("readiness poll interval must be positive")
        if self.readiness_cache_seconds < 0:
            raise ValueError("readiness cache duration cannot be negative")


class BrowseCompServiceError(RuntimeError):
    def __init__(self, code: str, message: str, *, retryable: bool) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.retryable = retryable


@dataclass(frozen=True, slots=True)
class SearchTrace:
    request_id: str
    profile: str
    config_fingerprint: str
    effective_options: dict[str, object]
    underfilled: bool
    underfill_reason: str | None
    timings_ms: dict[str, float]
    attempts: int
    readiness_checks: int
    client_latency_ms: float


@dataclass(frozen=True, slots=True)
class _DocumentIdentity:
    corpus_release: str
    document_id: str
    document_hash: str


class BrowseCompRetrievalAdapter:
    """Convert MAST search/read responses into BrowseComp-Plus results."""

    def __init__(
        self,
        config: BrowseCompConfig,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        trace_sink: Callable[[SearchTrace], None] | None = None,
    ) -> None:
        self.config = config
        self._client = client or httpx.Client(timeout=config.timeout_seconds)
        self._owns_client = client is None
        self._sleep = sleep
        self._trace_sink = trace_sink
        self._documents: dict[str, _DocumentIdentity] = {}
        self._identity_lock = Lock()
        self._readiness_lock = Lock()
        self._ready_at: float | None = None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def search(self, query: str) -> list[dict[str, object]]:
        started = time.monotonic()
        readiness_checks = self._ensure_ready()
        request = SearchRequest(
            query=query,
            profile=self.config.profile,
            options=SearchOptionsRequest(
                result_documents=self.config.result_documents,
            ),
        )
        response, attempts = self._post(
            "/search",
            request.model_dump(mode="json", exclude_none=True),
            SearchResponse,
        )
        identities = {
            result.document_id: _DocumentIdentity(
                corpus_release=response.corpus_release,
                document_id=result.document_id,
                document_hash=result.document_hash,
            )
            for result in response.results
        }
        with self._identity_lock:
            for docid, identity in identities.items():
                existing = self._documents.get(docid)
                if existing is not None and existing != identity:
                    raise BrowseCompServiceError(
                        "DOCUMENT_IDENTITY_CONFLICT",
                        "a document ID resolved to conflicting immutable identities",
                        retryable=False,
                    )
            self._documents.update(identities)
        results: list[dict[str, object]] = [
            {
                "docid": result.document_id,
                "text": "\n\n".join(passage.text for passage in result.passages),
            }
            for result in response.results
        ]
        if self._trace_sink is not None:
            self._trace_sink(
                SearchTrace(
                    request_id=response.request_id,
                    profile=response.profile,
                    config_fingerprint=response.config_fingerprint,
                    effective_options=dict(response.effective_options),
                    underfilled=response.underfilled,
                    underfill_reason=response.underfill_reason,
                    timings_ms=dict(response.timings_ms),
                    attempts=attempts,
                    readiness_checks=readiness_checks,
                    client_latency_ms=round(
                        (time.monotonic() - started) * 1000.0,
                        3,
                    ),
                )
            )
        return results

    def get_document(self, docid: str) -> dict[str, object] | None:
        with self._identity_lock:
            identity = self._documents.get(docid)
        if identity is None:
            return None
        response, _attempts = self._post(
            "/read",
            {
                "corpus_release": identity.corpus_release,
                "document_id": identity.document_id,
                "document_hash": identity.document_hash,
                "mode": "full",
            },
            ReadResponse,
        )
        actual = _DocumentIdentity(
            corpus_release=response.corpus_release,
            document_id=response.document_id,
            document_hash=response.document_hash,
        )
        if actual != identity:
            raise BrowseCompServiceError(
                "DOCUMENT_IDENTITY_MISMATCH",
                "the read response did not match the requested document identity",
                retryable=False,
            )
        return {"docid": docid, "text": response.content}

    def _post(
        self,
        path: str,
        body: dict[str, object],
        response_type: type[_ResponseT],
    ) -> tuple[_ResponseT, int]:
        url = self.config.endpoint_base.rstrip("/") + path
        delays = self.config.retry_delays_seconds
        for attempt in range(len(delays) + 1):
            try:
                response = self._client.post(
                    url,
                    json=body,
                    headers=self._headers(),
                    timeout=self.config.timeout_seconds,
                )
            except httpx.RequestError:
                error = BrowseCompServiceError(
                    "TRANSPORT_ERROR",
                    "the retrieval service request failed",
                    retryable=True,
                )
            else:
                if response.is_success:
                    try:
                        parsed = response_type.model_validate(response.json())
                        return parsed, attempt + 1
                    except (ValueError, ValidationError):
                        raise BrowseCompServiceError(
                            "INVALID_SERVICE_RESPONSE",
                            "the retrieval service returned an invalid response",
                            retryable=False,
                        ) from None
                error = _service_error(response)
            if not error.retryable or attempt == len(delays):
                raise error
            self._sleep(delays[attempt])
        raise AssertionError("retry loop must return or raise")

    def _ensure_ready(self) -> int:
        with self._readiness_lock:
            now = time.monotonic()
            if (
                self._ready_at is not None
                and now - self._ready_at <= self.config.readiness_cache_seconds
            ):
                return 0
            deadline = now + self.config.readiness_deadline_seconds
            checks = 0
            url = self.config.endpoint_base.rstrip("/") + "/ping"
            while True:
                checks += 1
                try:
                    response = self._client.get(
                        url,
                        headers=self._headers(),
                        timeout=min(self.config.timeout_seconds, 30.0),
                    )
                except httpx.RequestError:
                    response = None
                if response is not None and response.status_code == 200:
                    self._ready_at = time.monotonic()
                    return checks
                if response is not None and response.status_code not in {
                    204,
                    *_TRANSIENT_STATUS_CODES,
                }:
                    raise _service_error(response)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise BrowseCompServiceError(
                        "READINESS_TIMEOUT",
                        "the retrieval service did not become ready "
                        "before its deadline",
                        retryable=True,
                    )
                self._sleep(min(self.config.readiness_poll_seconds, remaining))

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": "curl/8.10.1"}
        if self.config.api_key is not None:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers


def _service_error(response: httpx.Response) -> BrowseCompServiceError:
    try:
        parsed = ErrorResponse.model_validate(response.json())
    except (ValueError, ValidationError):
        retryable = response.status_code in _TRANSIENT_STATUS_CODES
        return BrowseCompServiceError(
            f"HTTP_{response.status_code}",
            "the retrieval service request failed",
            retryable=retryable,
        )
    return BrowseCompServiceError(
        parsed.error.code,
        "the retrieval service rejected the request",
        retryable=parsed.error.retryable,
    )


__all__ = [
    "BrowseCompConfig",
    "BrowseCompRetrievalAdapter",
    "BrowseCompServiceError",
    "SearchTrace",
]
