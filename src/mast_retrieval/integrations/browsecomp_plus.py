"""BrowseComp-Plus adapter for the MAST retrieval HTTP service."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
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
    api_key: str
    profile: str = "interactive"
    result_documents: int = 5
    timeout_seconds: float = 180.0
    retry_delays_seconds: tuple[float, ...] = (5.0, 10.0, 20.0)

    def __post_init__(self) -> None:
        if not self.endpoint_base.strip():
            raise ValueError("endpoint_base is required")
        if not self.api_key:
            raise ValueError("api_key is required")
        if not self.profile.strip():
            raise ValueError("profile is required")
        if type(self.result_documents) is not int or self.result_documents <= 0:
            raise ValueError("result_documents must be a positive integer")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if any(delay < 0 for delay in self.retry_delays_seconds):
            raise ValueError("retry delays cannot be negative")


class BrowseCompServiceError(RuntimeError):
    def __init__(self, code: str, message: str, *, retryable: bool) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.retryable = retryable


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
    ) -> None:
        self.config = config
        self._client = client or httpx.Client(timeout=config.timeout_seconds)
        self._owns_client = client is None
        self._sleep = sleep
        self._documents: dict[str, _DocumentIdentity] = {}

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def search(self, query: str) -> list[dict[str, object]]:
        request = SearchRequest(
            query=query,
            profile=self.config.profile,
            options=SearchOptionsRequest(
                result_documents=self.config.result_documents,
            ),
        )
        response = self._post(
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
        for docid, identity in identities.items():
            existing = self._documents.get(docid)
            if existing is not None and existing != identity:
                raise BrowseCompServiceError(
                    "DOCUMENT_IDENTITY_CONFLICT",
                    "a document ID resolved to conflicting immutable identities",
                    retryable=False,
                )
        self._documents.update(identities)
        return [
            {
                "docid": result.document_id,
                "text": "\n\n".join(passage.text for passage in result.passages),
            }
            for result in response.results
        ]

    def get_document(self, docid: str) -> dict[str, object] | None:
        identity = self._documents.get(docid)
        if identity is None:
            return None
        response = self._post(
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
    ) -> _ResponseT:
        url = self.config.endpoint_base.rstrip("/") + path
        delays = self.config.retry_delays_seconds
        for attempt in range(len(delays) + 1):
            try:
                response = self._client.post(
                    url,
                    json=body,
                    headers={"Authorization": f"Bearer {self.config.api_key}"},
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
                        return response_type.model_validate(response.json())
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
]
