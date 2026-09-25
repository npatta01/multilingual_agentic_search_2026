"""Profile-driven search, reranking, and stateless canonical reads."""

from __future__ import annotations

import base64
import hmac
import json
import logging
import time
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

import msgspec
import numpy as np

from mast_retrieval.chunking import _token_offsets
from mast_retrieval.retrieval import aggregate_documents
from mast_retrieval.serving.config import (
    ConfigError,
    ResolvedSearchOptions,
    ServingConfig,
    resolve_search_options,
)
from mast_retrieval.serving.contracts import (
    DocumentHit,
    PassageHit,
    ReadRequest,
    ReadResponse,
    SearchRequest,
    SearchResponse,
)
from mast_retrieval.serving.release import LoadedServingRelease, StoredDocument
from mast_retrieval.types import Passage, RankedDocument, ScoredPassage

_CURSOR_SCHEMA = "mast-read-cursor-v1"
logger = logging.getLogger(__name__)


def _log_dependency_failure(stage: str, exc: Exception) -> None:
    """Log enough sanitized structure to diagnose a failed model dependency."""

    traceback = exc.__traceback__
    location = "unknown"
    if traceback is not None:
        while traceback.tb_next is not None:
            traceback = traceback.tb_next
        location = (
            f"{traceback.tb_frame.f_code.co_filename.rsplit('/', 1)[-1]}:"
            f"{traceback.tb_frame.f_code.co_name}"
        )
    logger.error(
        json.dumps(
            {
                "event": "search_dependency_failed",
                "stage": stage,
                "exception_type": type(exc).__name__,
                "failure_location": location,
            },
            sort_keys=True,
        )
    )


class SearchRetriever(Protocol):
    def search_passages(
        self,
        query: str,
        *,
        passages: int,
    ) -> tuple[ScoredPassage, ...]: ...


class PassageReranker(Protocol):
    def count_tokens(self, query: str, passages: Sequence[Passage]) -> int: ...

    def score_pairs(self, query: str, passages: Sequence[Passage]) -> np.ndarray: ...


class CursorPayload(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    schema: str
    corpus_release: str
    document_id: str
    document_hash: str
    next_offset: int


class ServiceError(Exception):
    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retryable = retryable

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
        }


class CursorCodec:
    def __init__(self, secret: bytes) -> None:
        if not isinstance(secret, bytes) or len(secret) < 32:
            raise ValueError("cursor secret must contain at least 32 bytes")
        self.secret = secret

    def encode(self, payload: CursorPayload) -> str:
        encoded = msgspec.json.encode(payload)
        signature = hmac.digest(self.secret, encoded, "sha256")
        return base64.urlsafe_b64encode(encoded + b"." + signature).rstrip(
            b"="
        ).decode("ascii")

    def decode(self, value: str) -> CursorPayload:
        if not isinstance(value, str) or not value:
            raise ValueError("cursor is invalid")
        try:
            padding = "=" * (-len(value) % 4)
            envelope = base64.b64decode(
                value + padding,
                altchars=b"-_",
                validate=True,
            )
            if len(envelope) <= 33 or envelope[-33:-32] != b".":
                raise ValueError("cursor envelope is invalid")
            encoded = envelope[:-33]
            signature = envelope[-32:]
            expected = hmac.digest(self.secret, encoded, "sha256")
            if not hmac.compare_digest(signature, expected):
                raise ValueError("cursor signature mismatch")
            payload = msgspec.json.decode(encoded, type=CursorPayload)
        except (ValueError, msgspec.DecodeError, msgspec.ValidationError):
            raise ValueError("cursor is invalid") from None
        if payload.schema != _CURSOR_SCHEMA or payload.next_offset < 0:
            raise ValueError("cursor is invalid")
        return payload


class RetrievalService:
    def __init__(
        self,
        *,
        config: ServingConfig,
        release: LoadedServingRelease,
        retrievers: Mapping[str, SearchRetriever],
        reranker: PassageReranker,
        tokenizer: Any,
        cursor_secret: bytes,
    ) -> None:
        missing = config.retrievers.keys() - retrievers.keys()
        if missing:
            raise ValueError(f"missing serving retriever: {sorted(missing)[0]}")
        self.config = config
        self.release = release
        self.retrievers = dict(retrievers)
        self.reranker = reranker
        self.tokenizer = tokenizer
        self.cursor_codec = CursorCodec(cursor_secret)
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, len(config.retrievers)),
            thread_name_prefix="mast-retrieval",
        )

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)

    def search(self, request: SearchRequest) -> SearchResponse:
        started = time.perf_counter()
        try:
            options = resolve_search_options(self.config, request)
        except ConfigError as exc:
            raise ServiceError(exc.status, exc.code, str(exc)) from None

        retrieval_started = time.perf_counter()
        futures = {
            name: self._executor.submit(
                self.retrievers[name].search_passages,
                request.query,
                passages=depth,
            )
            for name, depth in options.candidate_passages.items()
        }
        try:
            rankings = {name: futures[name].result() for name in futures}
        except Exception as exc:
            for future in futures.values():
                future.cancel()
            _log_dependency_failure("retrieval", exc)
            raise ServiceError(
                503,
                "SEARCH_DEPENDENCY_FAILED",
                "a required search dependency failed",
                retryable=True,
            ) from None
        retrieval_ms = _elapsed_ms(retrieval_started)

        merge_started = time.perf_counter()
        passages_by_id: dict[str, Passage] = {}
        for ranking in rankings.values():
            for item in ranking:
                passage = item.passage
                existing = passages_by_id.setdefault(passage.passage_id, passage)
                if existing != passage:
                    raise ServiceError(
                        503,
                        "RELEASE_IDENTITY_FAILED",
                        "retrievers returned conflicting passage identities",
                    )
        pool = tuple(passages_by_id.values())
        merge_ms = _elapsed_ms(merge_started)

        rerank_started = time.perf_counter()
        try:
            reranker_tokens = self.reranker.count_tokens(request.query, pool)
            if reranker_tokens > self.config.limits.max_reranker_tokens:
                raise ServiceError(
                    413,
                    "RERANK_TOKEN_BUDGET_EXCEEDED",
                    "reranking input exceeds the token budget",
                )
            reranker_scores = np.asarray(
                self.reranker.score_pairs(request.query, pool), dtype=np.float32
            )
        except ServiceError:
            raise
        except Exception as exc:
            _log_dependency_failure("reranker", exc)
            raise ServiceError(
                503,
                "SEARCH_DEPENDENCY_FAILED",
                "a required search dependency failed",
                retryable=True,
            ) from None
        if reranker_scores.shape != (len(pool),) or not np.isfinite(
            reranker_scores
        ).all():
            raise ServiceError(
                503,
                "INVALID_RERANKER_OUTPUT",
                "the reranker returned invalid scores",
                retryable=True,
            )
        reranked = aggregate_documents(
            (
                ScoredPassage(passage, float(score))
                for passage, score in zip(pool, reranker_scores, strict=True)
            ),
            max_passages=options.result_passages_per_document,
        )[: options.result_documents]
        rerank_ms = _elapsed_ms(rerank_started)

        timings = {
            "retrieval": retrieval_ms,
            "candidate_merge": merge_ms,
            "rerank": rerank_ms,
            "total": _elapsed_ms(started),
        }
        return self._materialize_search(request, options, reranked, timings)

    def _materialize_search(
        self,
        request: SearchRequest,
        options: ResolvedSearchOptions,
        ranked: Sequence[RankedDocument],
        timings: dict[str, float],
    ) -> SearchResponse:
        request_id = "req-" + uuid.uuid4().hex
        results: list[DocumentHit] = []
        overflow = False
        for rank, item in enumerate(ranked, 1):
            document = self.release.documents.get(item.docid)
            if document is None:
                raise ServiceError(
                    503,
                    "RELEASE_IDENTITY_FAILED",
                    "a search result is absent from the document store",
                )
            hit = _document_hit(document, item, rank)
            trial = self._search_response(
                request_id,
                request.profile,
                options,
                (*results, hit),
                timings,
                underfilled=True,
                reason="response_budget",
            )
            if (
                len(trial.model_dump_json().encode())
                > self.config.limits.max_response_bytes
            ):
                if not results:
                    raise ServiceError(
                        413,
                        "RESPONSE_TOO_LARGE",
                        "one complete result exceeds the response budget",
                    )
                overflow = True
                break
            results.append(hit)
        if overflow:
            underfilled = True
            reason = "response_budget"
        elif len(results) < options.result_documents:
            underfilled = True
            reason = "corpus_exhaustion"
        else:
            underfilled = False
            reason = None
        return self._search_response(
            request_id,
            request.profile,
            options,
            tuple(results),
            timings,
            underfilled=underfilled,
            reason=reason,
        )

    def _search_response(
        self,
        request_id: str,
        profile: str,
        options: ResolvedSearchOptions,
        results: tuple[DocumentHit, ...],
        timings: dict[str, float],
        *,
        underfilled: bool,
        reason: str | None,
    ) -> SearchResponse:
        return SearchResponse(
            request_id=request_id,
            corpus_release=self.release.manifest.release_sha256,
            profile=profile,
            config_fingerprint=options.fingerprint(),
            effective_options=options.as_dict(),
            underfilled=underfilled,
            underfill_reason=reason,
            results=results,
            timings_ms=timings,
        )

    def read(self, request: ReadRequest) -> ReadResponse:
        release_id = self.release.manifest.release_sha256
        if request.corpus_release != release_id:
            raise ServiceError(409, "RELEASE_MISMATCH", "corpus release is stale")
        document = self.release.documents.get(request.document_id)
        if document is None:
            raise ServiceError(404, "DOCUMENT_NOT_FOUND", "document was not found")
        document_hash = _document_hash(document)
        if request.document_hash != document_hash:
            raise ServiceError(409, "DOCUMENT_MISMATCH", "document identity is stale")
        if request.mode == "full":
            if request.cursor is not None:
                raise ServiceError(
                    400,
                    "INVALID_REQUEST",
                    "full-document reads do not accept a cursor",
                )
            response = ReadResponse(
                corpus_release=release_id,
                document_id=request.document_id,
                document_hash=document_hash,
                content=document.text,
                start_char=0,
                end_char=len(document.text),
                next_cursor=None,
            )
            if (
                len(response.model_dump_json().encode())
                > self.config.limits.max_response_bytes
            ):
                raise ServiceError(
                    413,
                    "RESPONSE_TOO_LARGE",
                    "complete document exceeds the response budget",
                )
            return response
        if (
            type(request.max_tokens) is not int
            or request.max_tokens <= 0
            or request.max_tokens > self.config.limits.max_read_tokens
        ):
            raise ServiceError(400, "LIMIT_EXCEEDED", "max_tokens exceeds its limit")

        start = 0
        if request.cursor is not None:
            try:
                cursor = self.cursor_codec.decode(request.cursor)
            except ValueError:
                raise ServiceError(409, "INVALID_CURSOR", "cursor is stale") from None
            if (
                cursor.corpus_release != release_id
                or cursor.document_id != request.document_id
                or cursor.document_hash != document_hash
                or cursor.next_offset > len(document.text)
            ):
                raise ServiceError(409, "CURSOR_MISMATCH", "cursor is stale")
            start = cursor.next_offset

        remaining = document.text[start:]
        offsets = _token_offsets(self.tokenizer, remaining)
        if len(offsets) <= request.max_tokens:
            end = len(document.text)
        else:
            relative_end = offsets[request.max_tokens - 1][1]
            end = start + relative_end
        content = document.text[start:end]
        next_cursor = None
        if end < len(document.text):
            next_cursor = self.cursor_codec.encode(
                CursorPayload(
                    schema=_CURSOR_SCHEMA,
                    corpus_release=release_id,
                    document_id=request.document_id,
                    document_hash=document_hash,
                    next_offset=end,
                )
            )
        return ReadResponse(
            corpus_release=release_id,
            document_id=request.document_id,
            document_hash=document_hash,
            content=content,
            start_char=start,
            end_char=end,
            next_cursor=next_cursor,
        )


def _document_hit(
    document: StoredDocument,
    ranked: RankedDocument,
    rank: int,
) -> DocumentHit:
    return DocumentHit(
        document_id=document.docid,
        document_hash=_document_hash(document),
        title=document.title,
        rank=rank,
        passages=tuple(
            PassageHit(
                passage_id=item.passage.passage_id,
                text_sha256="sha256:" + item.passage.text_sha256,
                text=item.passage.text,
                start_char=item.passage.start_char,
                end_char=item.passage.end_char,
            )
            for item in ranked.passages
        ),
    )


def _document_hash(document: StoredDocument) -> str:
    return "sha256:" + document.text_sha256.removeprefix("sha256:")


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 3)


__all__ = [
    "CursorCodec",
    "CursorPayload",
    "RetrievalService",
    "ServiceError",
]
