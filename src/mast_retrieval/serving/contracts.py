"""Strict public HTTP request and response contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SearchOptionsRequest(StrictModel):
    candidate_documents: dict[str, StrictInt] | None = None
    passages_per_candidate_document: StrictInt | None = None
    candidate_passages_for_ranking: StrictInt | None = None
    result_documents: StrictInt | None = None
    result_passages_per_document: StrictInt | None = None


class SearchRequest(StrictModel):
    query: str
    profile: str = "interactive"
    options: SearchOptionsRequest = Field(default_factory=SearchOptionsRequest)


class ReadRequest(StrictModel):
    corpus_release: str
    document_id: str
    document_hash: str
    cursor: str | None = None
    max_tokens: StrictInt = 4096


class PassageHit(StrictModel):
    passage_id: str
    text_sha256: str
    text: str
    start_char: int
    end_char: int


class DocumentHit(StrictModel):
    document_id: str
    document_hash: str
    title: str | None = None
    rank: int
    passages: tuple[PassageHit, ...]


class SearchResponse(StrictModel):
    request_id: str
    corpus_release: str
    profile: str
    config_fingerprint: str
    effective_options: dict[str, Any]
    underfilled: bool
    underfill_reason: str | None = None
    results: tuple[DocumentHit, ...]
    timings_ms: dict[str, float]


class ReadResponse(StrictModel):
    corpus_release: str
    document_id: str
    document_hash: str
    content: str
    start_char: int
    end_char: int
    next_cursor: str | None


class ErrorBody(StrictModel):
    code: str
    message: str
    retryable: bool
    request_id: str


class ErrorResponse(StrictModel):
    error: ErrorBody
