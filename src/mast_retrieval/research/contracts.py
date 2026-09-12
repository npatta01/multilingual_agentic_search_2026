"""Serializable, plaintext-safe contracts for supported research runs."""

from __future__ import annotations

import math
from typing import Literal

import msgspec

EvidenceStatus = Literal["supported", "partial", "best_effort"]


class ResearchUsage(msgspec.Struct, frozen=True):
    provider_calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0
    searches: int = 0
    documents: int = 0

    def validate(self) -> None:
        for name in (
            "provider_calls",
            "cache_hits",
            "prompt_tokens",
            "completion_tokens",
            "latency_ms",
            "searches",
            "documents",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if (
            isinstance(self.cost_usd, bool)
            or not isinstance(self.cost_usd, (int, float))
            or not math.isfinite(float(self.cost_usd))
            or self.cost_usd < 0
        ):
            raise ValueError("cost_usd must be a finite non-negative number")


class SearchAudit(msgspec.Struct, frozen=True):
    query_sha256: str
    original_query: bool
    candidate_documents: int
    candidate_passages: int
    retrieved_docids: tuple[str, ...]
    latency_ms: int


class DocumentAudit(msgspec.Struct, frozen=True):
    docid: str
    selection_stage: str
    accepted_fact: bool


class ResearchCaseResult(msgspec.Struct, frozen=True):
    qid: str
    answer: str
    citations: tuple[str, ...]
    evidence_status: EvidenceStatus
    unresolved_needs: tuple[str, ...]
    searches: tuple[SearchAudit, ...]
    documents_read: tuple[DocumentAudit, ...]
    usage: ResearchUsage


class ResearchPreflight(msgspec.Struct, frozen=True):
    schema: Literal["mast-research-preflight-v1"]
    run_id: str
    frozen_manifest_sha256: str
    config_sha256: str
    query_source_sha256: str
    selected_query_sha256: tuple[str, ...]
    query_count: int
    maximum_reserved_cost_usd: float


class ResearchRunResult(msgspec.Struct, frozen=True):
    schema: Literal["mast-research-result-v1"]
    run_id: str
    cases: tuple[ResearchCaseResult, ...]
    usage: ResearchUsage
    frozen_manifest_sha256: str


def _nonempty_unique(values: tuple[str, ...], name: str) -> None:
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{name} must contain non-empty text")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} must not contain duplicates")


def validate_case_result(result: ResearchCaseResult) -> None:
    """Validate domain invariants not represented by the serialized shape."""

    if not isinstance(result.qid, str) or not result.qid.strip():
        raise ValueError("qid must be non-empty text")
    if not isinstance(result.answer, str) or not result.answer.strip():
        raise ValueError("answer must be non-empty text")
    if result.evidence_status not in {"supported", "partial", "best_effort"}:
        raise ValueError("evidence_status is invalid")
    _nonempty_unique(result.citations, "citations")
    _nonempty_unique(result.unresolved_needs, "unresolved_needs")
    if result.evidence_status == "supported" and not result.citations:
        raise ValueError("supported answers require citations")
    result.usage.validate()


__all__ = [
    "DocumentAudit",
    "ResearchCaseResult",
    "ResearchPreflight",
    "ResearchRunResult",
    "ResearchUsage",
    "SearchAudit",
    "validate_case_result",
]
