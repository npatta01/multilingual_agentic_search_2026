"""Deterministic contracts for bounded subresearcher orchestration.

LLMs own semantic choices such as assignments, queries, evidence meaning, and
answer wording.  These records and validators own only provenance, accounting,
grounding, and loop-safety invariants.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Any, Literal

AssignmentAction = Literal["search", "return"]
EvidenceStatus = Literal["supported", "partial", "best_effort"]
NeedStatus = Literal["supported", "partial", "missing", "contradicted"]

_NEED_STATUSES = {"supported", "partial", "missing", "contradicted"}
_EVIDENCE_STATUSES = {"supported", "partial", "best_effort"}


def _require_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    return value.strip()


def _require_text_tuple(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} must be a sequence")
    result = tuple(_require_text(item, field) for item in value)
    if len(result) != len(set(result)):
        raise ValueError(f"{field} must not contain duplicates")
    return result


def _require_nonnegative_int(value: object, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


@dataclass(frozen=True, slots=True)
class SubresearcherLimits:
    max_searches: int = 3
    documents_per_search: int = 5
    max_documents: int = 15

    def __post_init__(self) -> None:
        for field in ("max_searches", "documents_per_search", "max_documents"):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if self.max_documents > self.max_searches * self.documents_per_search:
            raise ValueError("max_documents exceeds search-batch capacity")


@dataclass(frozen=True, slots=True)
class GlobalResearchLimits:
    max_searches: int = 13
    max_documents: int = 65
    max_workers_per_wave: int = 2
    max_waves: int = 2

    def __post_init__(self) -> None:
        for field in (
            "max_searches",
            "max_documents",
            "max_workers_per_wave",
            "max_waves",
        ):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    query: str
    document_ids: tuple[str, ...]
    new_support_fact_ids: tuple[str, ...]
    assignment_resolved: bool
    candidate_changed: bool = False
    contradiction_found: bool = False
    new_strategy_proposed: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "query", _require_text(self.query, "query"))
        object.__setattr__(
            self,
            "document_ids",
            _require_text_tuple(self.document_ids, "document IDs"),
        )
        object.__setattr__(
            self,
            "new_support_fact_ids",
            _require_text_tuple(
                self.new_support_fact_ids, "new support fact IDs"
            ),
        )
        if type(self.assignment_resolved) is not bool:
            raise ValueError("assignment_resolved must be a boolean")
        for field in (
            "candidate_changed",
            "contradiction_found",
            "new_strategy_proposed",
        ):
            if type(getattr(self, field)) is not bool:
                raise ValueError(f"{field} must be a boolean")


@dataclass(frozen=True, slots=True)
class AssignmentState:
    assignment_id: str
    parent_need_ids: tuple[str, ...]
    need: str
    outcomes: tuple[SearchOutcome, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "assignment_id",
            _require_text(self.assignment_id, "assignment_id"),
        )
        parent_ids = _require_text_tuple(self.parent_need_ids, "parent_need_ids")
        if not parent_ids:
            raise ValueError("parent_need_ids must not be empty")
        object.__setattr__(self, "parent_need_ids", parent_ids)
        object.__setattr__(self, "need", _require_text(self.need, "need"))
        if not isinstance(self.outcomes, tuple) or any(
            not isinstance(item, SearchOutcome) for item in self.outcomes
        ):
            raise ValueError("outcomes must contain SearchOutcome records")


@dataclass(frozen=True, slots=True)
class QueryAttempt:
    query: str
    purpose: str
    outcome: str


@dataclass(frozen=True, slots=True)
class DocumentReview:
    document_id: str
    source_locator: str
    relevant: bool
    reason: str


@dataclass(frozen=True, slots=True)
class ResearchUsage:
    searches: int = 0
    documents: int = 0
    provider_calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0

    def __post_init__(self) -> None:
        for field in (
            "searches",
            "documents",
            "provider_calls",
            "cache_hits",
            "prompt_tokens",
            "completion_tokens",
            "latency_ms",
        ):
            _require_nonnegative_int(getattr(self, field), field)
        if (
            isinstance(self.cost_usd, bool)
            or not isinstance(self.cost_usd, (int, float))
            or not math.isfinite(float(self.cost_usd))
            or self.cost_usd < 0
        ):
            raise ValueError("cost_usd must be a finite non-negative number")


@dataclass(frozen=True, slots=True)
class EvidencePacket:
    assignment_id: str
    need: str
    status: NeedStatus
    attempted_queries: tuple[QueryAttempt, ...]
    documents: tuple[DocumentReview, ...]
    accepted_fact_ids: tuple[str, ...]
    candidate_updates: tuple[str, ...]
    candidate_rejections: tuple[str, ...]
    contradictions: tuple[str, ...]
    remaining_gap: str | None
    suggested_next_investigation: str | None
    suggested_strategy_justified: bool
    usage: ResearchUsage


@dataclass(frozen=True, slots=True)
class RequirementEvidence:
    """Orchestrator-owned evidence state for one question requirement."""

    requirement_id: str
    need: str
    status: NeedStatus = "missing"
    support_fact_ids: tuple[str, ...] = ()
    contradictions: tuple[str, ...] = ()
    assignment_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "requirement_id",
            _require_text(self.requirement_id, "requirement_id"),
        )
        object.__setattr__(self, "need", _require_text(self.need, "need"))
        if self.status not in _NEED_STATUSES:
            raise ValueError("requirement status is invalid")
        for field in ("support_fact_ids", "contradictions", "assignment_ids"):
            object.__setattr__(
                self,
                field,
                _require_text_tuple(getattr(self, field), field),
            )
        if self.status == "supported" and not self.support_fact_ids:
            raise ValueError("supported requirement requires a support fact")


@dataclass(frozen=True, slots=True)
class ResearchAnswer:
    answer: str
    evidence_status: EvidenceStatus
    cited_fact_ids: tuple[str, ...]
    unresolved: tuple[str, ...]
    usage: ResearchUsage


def next_assignment_action(
    state: AssignmentState,
    limits: SubresearcherLimits,
) -> AssignmentAction:
    """Return whether a bounded assignment may perform another search."""

    outcomes = state.outcomes
    if len(outcomes) > limits.max_searches:
        raise ValueError("search outcomes exceed the assignment search budget")

    seen_queries: set[str] = set()
    seen_documents: set[str] = set()
    resolved = False
    for outcome in outcomes:
        if resolved:
            raise ValueError("assignment contains a search after resolution")
        if outcome.query in seen_queries:
            raise ValueError("assignment contains a repeated query")
        seen_queries.add(outcome.query)
        if len(outcome.document_ids) > limits.documents_per_search:
            raise ValueError("search outcome exceeds documents_per_search")
        overlap = seen_documents.intersection(outcome.document_ids)
        if overlap:
            raise ValueError("document IDs must be unseen across searches")
        seen_documents.update(outcome.document_ids)
        resolved = outcome.assignment_resolved

    if len(seen_documents) > limits.max_documents:
        raise ValueError("search outcomes exceed the assignment document budget")
    if not outcomes:
        return "search"
    if resolved:
        return "return"
    if len(outcomes) >= limits.max_searches:
        return "return"
    if len(seen_documents) >= limits.max_documents:
        return "return"
    if len(outcomes) < 2:
        return "search"
    if len(outcomes) == 2:
        latest = outcomes[-1]
        if any(outcome.new_support_fact_ids for outcome in outcomes) or any(
            (
                latest.candidate_changed,
                latest.contradiction_found,
                latest.new_strategy_proposed,
            )
        ):
            return "search"
    return "return"


def packet_has_semantic_progress(packet: EvidencePacket) -> bool:
    """Return whether a packet justifies another bounded research wave."""

    return bool(
        packet.accepted_fact_ids
        or packet.candidate_updates
        or packet.candidate_rejections
        or packet.contradictions
        or (
            packet.suggested_next_investigation
            and packet.suggested_strategy_justified
        )
    )


def can_unlock_second_wave(
    packets: Sequence[EvidencePacket],
    *,
    completed_waves: int,
    limits: GlobalResearchLimits,
) -> bool:
    """Require useful grounded progress before allowing wave two."""

    if type(completed_waves) is not int or completed_waves < 0:
        raise ValueError("completed_waves must be a non-negative integer")
    if len(packets) > limits.max_workers_per_wave:
        raise ValueError("packet count exceeds max_workers_per_wave")
    if completed_waves != 1 or completed_waves >= limits.max_waves:
        return False
    return bool(packets) and any(packet_has_semantic_progress(row) for row in packets)


def merge_requirement_evidence(
    current: RequirementEvidence,
    *,
    assignment_id: str,
    packet: EvidencePacket,
) -> RequirementEvidence:
    """Merge one atomic worker packet without erasing prior support."""

    assignment_id = _require_text(assignment_id, "assignment_id")
    if packet.assignment_id != assignment_id:
        raise ValueError("packet assignment does not match ledger update")
    new_support = (
        packet.accepted_fact_ids
        if packet.status in {"supported", "partial"}
        else ()
    )
    support = tuple(dict.fromkeys((*current.support_fact_ids, *new_support)))
    contradictions = tuple(
        dict.fromkeys((*current.contradictions, *packet.contradictions))
    )
    assignment_ids = tuple(
        dict.fromkeys((*current.assignment_ids, assignment_id))
    )

    status = current.status
    if packet.status == "supported":
        status = "supported"
        contradictions = ()
    elif packet.status == "partial":
        status = "partial"
    elif packet.status == "contradicted":
        status = "partial" if support else "contradicted"
    elif status == "missing":
        status = "missing"

    return RequirementEvidence(
        requirement_id=current.requirement_id,
        need=current.need,
        status=status,
        support_fact_ids=support,
        contradictions=contradictions,
        assignment_ids=assignment_ids,
    )


def classify_requirement_evidence(
    requirements: Sequence[RequirementEvidence],
) -> EvidenceStatus:
    """Derive the question-level evidence indicator from explicit coverage."""

    if not requirements:
        raise ValueError("requirement ledger must not be empty")
    if all(row.status == "supported" for row in requirements):
        return "supported"
    if any(
        row.status in {"supported", "partial"} or row.support_fact_ids
        for row in requirements
    ):
        return "partial"
    return "best_effort"


def _parse_usage(value: object) -> ResearchUsage:
    if value is None:
        return ResearchUsage()
    if not isinstance(value, Mapping):
        raise ValueError("usage must be an object")
    expected = {
        "searches",
        "documents",
        "provider_calls",
        "cache_hits",
        "prompt_tokens",
        "completion_tokens",
        "latency_ms",
        "cost_usd",
    }
    if set(value) != expected:
        raise ValueError("usage fields are invalid")
    return ResearchUsage(
        searches=value["searches"],
        documents=value["documents"],
        provider_calls=value["provider_calls"],
        cache_hits=value["cache_hits"],
        prompt_tokens=value["prompt_tokens"],
        completion_tokens=value["completion_tokens"],
        latency_ms=value["latency_ms"],
        cost_usd=float(value["cost_usd"]),
    )


def _parse_query_attempt(value: object) -> QueryAttempt:
    if not isinstance(value, Mapping):
        raise ValueError("attempted query must be an object")
    return QueryAttempt(
        query=_require_text(value.get("query"), "query"),
        purpose=_require_text(value.get("purpose"), "query purpose"),
        outcome=_require_text(value.get("outcome"), "query outcome"),
    )


def _parse_document_review(value: object) -> DocumentReview:
    if not isinstance(value, Mapping):
        raise ValueError("document review must be an object")
    relevant = value.get("relevant")
    if type(relevant) is not bool:
        raise ValueError("document relevance must be a boolean")
    return DocumentReview(
        document_id=_require_text(value.get("document_id"), "document_id"),
        source_locator=_require_text(
            value.get("source_locator"), "source_locator"
        ),
        relevant=relevant,
        reason=_require_text(value.get("reason"), "document reason"),
    )


def _optional_text(value: object, field: str) -> str | None:
    if value is None:
        return None
    return _require_text(value, field)


def validate_evidence_packet(
    value: Mapping[str, Any],
    *,
    allowed_fact_ids: Set[str],
    limits: SubresearcherLimits,
) -> EvidencePacket:
    """Validate a compact worker return without accepting raw source text."""

    assignment_id = _require_text(value.get("assignment_id"), "assignment_id")
    need = _require_text(value.get("need"), "need")
    status = value.get("status")
    if status not in _NEED_STATUSES:
        raise ValueError("status is invalid")

    attempted_raw = value.get("attempted_queries")
    if not isinstance(attempted_raw, list):
        raise ValueError("attempted_queries must be a list")
    attempted = tuple(_parse_query_attempt(item) for item in attempted_raw)
    if len({item.query for item in attempted}) != len(attempted):
        raise ValueError("attempted queries must be unique")

    documents_raw = value.get("documents")
    if not isinstance(documents_raw, list):
        raise ValueError("documents must be a list")
    documents = tuple(_parse_document_review(item) for item in documents_raw)
    if len({item.document_id for item in documents}) != len(documents):
        raise ValueError("document IDs must be unique")

    accepted = _require_text_tuple(
        value.get("accepted_fact_ids"), "accepted_fact_ids"
    )
    unknown = set(accepted).difference(allowed_fact_ids)
    if unknown:
        raise ValueError("evidence packet cites an unknown fact ID")

    candidate_updates = _require_text_tuple(
        value.get("candidate_updates"), "candidate_updates"
    )
    candidate_rejections = _require_text_tuple(
        value.get("candidate_rejections"), "candidate_rejections"
    )
    contradictions = _require_text_tuple(
        value.get("contradictions"), "contradictions"
    )
    remaining_gap = _optional_text(value.get("remaining_gap"), "remaining_gap")
    suggested = _optional_text(
        value.get("suggested_next_investigation"),
        "suggested_next_investigation",
    )
    strategy_justified = value.get("suggested_strategy_justified")
    if type(strategy_justified) is not bool:
        raise ValueError("suggested_strategy_justified must be a boolean")
    if strategy_justified and suggested is None:
        raise ValueError("justified strategy requires a suggested investigation")
    usage = _parse_usage(value.get("usage"))

    if len(attempted) > limits.max_searches:
        raise ValueError("attempted queries exceed the search budget")
    if len(documents) > limits.max_documents:
        raise ValueError("documents exceed the document budget")
    if usage.searches != len(attempted):
        raise ValueError("search usage disagrees with the attempted-query log")
    if usage.documents != len(documents):
        raise ValueError("document usage disagrees with the document log")
    if status in {"supported", "partial"} and not accepted:
        raise ValueError(f"{status} packet requires an accepted fact")
    if status == "supported" and remaining_gap is not None:
        raise ValueError("supported packet cannot retain a remaining gap")
    if status == "supported" and contradictions:
        raise ValueError("supported packet cannot retain contradictions")
    if status in {"partial", "missing", "contradicted"} and remaining_gap is None:
        raise ValueError(f"{status} packet requires a remaining gap")

    return EvidencePacket(
        assignment_id=assignment_id,
        need=need,
        status=status,
        attempted_queries=attempted,
        documents=documents,
        accepted_fact_ids=accepted,
        candidate_updates=candidate_updates,
        candidate_rejections=candidate_rejections,
        contradictions=contradictions,
        remaining_gap=remaining_gap,
        suggested_next_investigation=suggested,
        suggested_strategy_justified=strategy_justified,
        usage=usage,
    )


def validate_research_answer(
    value: Mapping[str, Any],
    *,
    allowed_fact_ids: Set[str],
) -> ResearchAnswer:
    """Validate the mandatory answer and its honest evidence indicator."""

    answer = _require_text(value.get("answer"), "answer")
    evidence_status = value.get("evidence_status")
    if evidence_status not in _EVIDENCE_STATUSES:
        raise ValueError("evidence_status is invalid")
    cited = _require_text_tuple(value.get("cited_fact_ids"), "cited_fact_ids")
    unresolved = _require_text_tuple(value.get("unresolved"), "unresolved")
    unknown = set(cited).difference(allowed_fact_ids)
    if unknown:
        raise ValueError("answer cites an unknown fact ID")
    if evidence_status in {"supported", "partial"} and not cited:
        raise ValueError(f"{evidence_status} answer requires a citation")
    if evidence_status == "supported" and unresolved:
        raise ValueError("supported answer cannot retain unresolved evidence")
    if evidence_status in {"partial", "best_effort"} and not unresolved:
        raise ValueError(f"{evidence_status} answer requires unresolved evidence")
    usage = _parse_usage(value.get("usage"))
    return ResearchAnswer(
        answer=answer,
        evidence_status=evidence_status,
        cited_fact_ids=cited,
        unresolved=unresolved,
        usage=usage,
    )


__all__ = [
    "AssignmentAction",
    "AssignmentState",
    "DocumentReview",
    "EvidencePacket",
    "EvidenceStatus",
    "GlobalResearchLimits",
    "NeedStatus",
    "QueryAttempt",
    "ResearchAnswer",
    "ResearchUsage",
    "RequirementEvidence",
    "SearchOutcome",
    "SubresearcherLimits",
    "can_unlock_second_wave",
    "classify_requirement_evidence",
    "merge_requirement_evidence",
    "next_assignment_action",
    "packet_has_semantic_progress",
    "validate_evidence_packet",
    "validate_research_answer",
]
