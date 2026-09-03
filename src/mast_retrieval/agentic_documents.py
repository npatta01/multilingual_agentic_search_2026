"""Pure contracts for bounded, document-focused agentic research.

The live experiment runner owns retrieval and model I/O.  This module owns the
state invariants that must remain identical across local tests, cached replay,
and paid execution.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, replace
from typing import Any, Literal

Decision = Literal[
    "pending", "answer_ready", "follow_up", "insufficient", "budget_exhausted"
]

_DOCUMENT_ABSENCE = re.compile(
    r"\b(?:document|passage|source|article|text|paper)\b.{0,80}"
    r"\b(?:does|do|did|is|are|was|were) not\b.{0,60}"
    r"\b(?:provide|state|identify|mention|contain|include|specify|establish|"
    r"confirm|give|report|discuss)\b",
    re.IGNORECASE,
)


def is_document_absence_claim(claim: str) -> bool:
    """Return whether a claim reports missing document content, not evidence."""

    return bool(_DOCUMENT_ABSENCE.search(_require_text(claim, "claim")))


def _require_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    return value.strip()


@dataclass(frozen=True, slots=True)
class AgenticLimits:
    """Independent search and document safety limits for one query."""

    max_searches: int = 8
    documents_per_search: int = 5
    max_documents: int = 40

    def __post_init__(self) -> None:
        for name, value in (
            ("max_searches", self.max_searches),
            ("documents_per_search", self.documents_per_search),
            ("max_documents", self.max_documents),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_documents > self.max_searches * self.documents_per_search:
            raise ValueError("document budget exceeds search-batch capacity")


@dataclass(frozen=True, slots=True)
class RankedPassageRef:
    """The document identity exposed by one raw reranked passage."""

    passage_id: str
    docid: str
    rank: int

    def __post_init__(self) -> None:
        _require_text(self.passage_id, "passage_id")
        _require_text(self.docid, "docid")
        if type(self.rank) is not int or self.rank <= 0:
            raise ValueError("rank must be a positive integer")


@dataclass(frozen=True, slots=True)
class SelectedDocument:
    """One unseen document selected by its highest-ranked passage."""

    docid: str
    best_passage_id: str
    best_passage_rank: int


@dataclass(frozen=True, slots=True)
class QueryResearchState:
    """Small resumable state for one query; it never contains raw documents."""

    qid: str
    question: str
    question_sha256: str
    search_count: int = 0
    read_docids: tuple[str, ...] = ()
    fact_ids: tuple[str, ...] = ()
    requirements: tuple[dict[str, Any], ...] = ()
    decision: Decision = "pending"
    focused_query: str | None = None

    def __post_init__(self) -> None:
        _require_text(self.qid, "qid")
        question = _require_text(self.question, "question")
        expected = hashlib.sha256(question.encode("utf-8")).hexdigest()
        if self.question_sha256 != expected:
            raise ValueError("question checksum mismatch")
        if type(self.search_count) is not int or self.search_count < 0:
            raise ValueError("search_count must be non-negative")
        if len(self.read_docids) != len(set(self.read_docids)):
            raise ValueError("read_docids contain duplicates")
        if len(self.fact_ids) != len(set(self.fact_ids)):
            raise ValueError("fact_ids contain duplicates")
        if self.decision not in {
            "pending",
            "answer_ready",
            "follow_up",
            "insufficient",
            "budget_exhausted",
        }:
            raise ValueError("unknown research decision")


def next_search_text(state: QueryResearchState, limits: AgenticLimits) -> str:
    """Return the only query text permitted for the next search round."""

    if state.decision in {"answer_ready", "insufficient", "budget_exhausted"}:
        raise ValueError("terminal query state cannot be searched")
    if state.search_count >= limits.max_searches:
        raise ValueError("search budget is exhausted")
    if state.search_count == 0:
        return state.question
    if not isinstance(state.focused_query, str) or not state.focused_query.strip():
        raise ValueError("later search requires a controller focused query")
    return state.focused_query.strip()


def select_unseen_documents(
    ranked_passages: Sequence[RankedPassageRef],
    *,
    seen_docids: Set[str],
    limit: int,
) -> tuple[SelectedDocument, ...]:
    """Select distinct unseen documents in raw reranked passage order."""

    if type(limit) is not int or limit <= 0:
        raise ValueError("document limit must be a positive integer")
    if any(not isinstance(value, str) or not value for value in seen_docids):
        raise ValueError("seen_docids must contain non-empty strings")
    previous_rank = 0
    selected: list[SelectedDocument] = []
    seen = set(seen_docids)
    passage_ids: set[str] = set()
    for row in ranked_passages:
        if row.rank <= previous_rank:
            raise ValueError(
                "ranked passages must be in strictly increasing rank order"
            )
        previous_rank = row.rank
        if row.passage_id in passage_ids:
            raise ValueError("ranked passages contain duplicate passage IDs")
        passage_ids.add(row.passage_id)
        if row.docid in seen:
            continue
        seen.add(row.docid)
        selected.append(
            SelectedDocument(row.docid, row.passage_id, row.rank)
        )
        if len(selected) == limit:
            break
    return tuple(selected)


def _aligned_quote(quote: str, passage: str) -> bool:
    normalized_quote = " ".join(quote.split())
    normalized_passage = " ".join(passage.split())
    return bool(normalized_quote) and normalized_quote in normalized_passage


def validate_extraction(
    value: Mapping[str, Any],
    *,
    requirement_ids: Set[str],
    passages: Mapping[str, str],
) -> dict[str, Any]:
    """Validate and ground one isolated document-extraction payload."""

    facts = value.get("facts")
    updates = value.get("requirement_updates")
    if not isinstance(facts, list) or len(facts) > 60:
        raise ValueError("extraction facts are invalid")
    if not isinstance(updates, list) or len(updates) > 8:
        raise ValueError("requirement updates are invalid")
    if not requirement_ids or any(
        not isinstance(item, str) or not item for item in requirement_ids
    ):
        raise ValueError("requirement_ids are invalid")
    if not passages or any(
        not isinstance(handle, str)
        or not handle
        or not isinstance(text, str)
        or not text
        for handle, text in passages.items()
    ):
        raise ValueError("passages are invalid")

    accepted: list[dict[str, Any]] = []
    rejected = 0
    seen_fact_ids: set[str] = set()
    for fact in facts:
        if not isinstance(fact, Mapping):
            raise ValueError("fact must be an object")
        fact_id = _require_text(fact.get("fact_id"), "fact_id")
        if fact_id in seen_fact_ids:
            raise ValueError("fact IDs must be unique within a document")
        seen_fact_ids.add(fact_id)
        claim = _require_text(fact.get("claim"), "claim")
        quote = _require_text(fact.get("exact_quote"), "exact_quote")
        handle = _require_text(fact.get("passage_handle"), "passage_handle")
        linked = fact.get("requirement_ids")
        if (
            not isinstance(linked, list)
            or len(linked) != len(set(linked))
            or not set(linked) <= requirement_ids
        ):
            raise ValueError("fact requirement links are invalid")
        passage = passages.get(handle)
        if (
            passage is None
            or not _aligned_quote(quote, passage)
            or is_document_absence_claim(claim)
        ):
            rejected += 1
            continue
        accepted.append(
            {
                "fact_id": fact_id,
                "claim": claim,
                "exact_quote": quote,
                "passage_handle": handle,
                "requirement_ids": list(linked),
            }
        )

    validated_updates: list[dict[str, Any]] = []
    for update in updates:
        if not isinstance(update, Mapping):
            raise ValueError("requirement update must be an object")
        action = update.get("action")
        target = update.get("target_id")
        if action not in {"add", "clarify"}:
            raise ValueError("requirement update action is invalid")
        if action == "clarify" and target not in requirement_ids:
            raise ValueError("clarification target is unknown")
        if action == "add" and target is not None:
            raise ValueError("added requirement must not have a target")
        validated_updates.append(
            {
                "action": action,
                "target_id": target,
                "need": _require_text(update.get("need"), "update need"),
                "reason": _require_text(update.get("reason"), "update reason"),
            }
        )
    return {
        "facts": accepted,
        "requirement_updates": validated_updates,
        "rejected_fact_count": rejected,
    }


def validate_reflection(
    value: Mapping[str, Any],
    *,
    allowed_fact_ids: Set[str],
    original_question: str,
) -> dict[str, Any]:
    """Validate fact-only coverage, linkage, stopping, and follow-up policy."""

    _require_text(original_question, "original_question")
    requirements = value.get("requirements")
    if not isinstance(requirements, list) or not 1 <= len(requirements) <= 8:
        raise ValueError("reflection requirements are invalid")
    expected_ids = [f"R{index}" for index in range(1, len(requirements) + 1)]
    observed_ids = [
        row.get("id") if isinstance(row, Mapping) else None
        for row in requirements
    ]
    if observed_ids != expected_ids:
        raise ValueError("reflection requirement IDs must be sequential")

    statuses: dict[str, str] = {}
    normalized_requirements: list[dict[str, Any]] = []
    for row in requirements:
        assert isinstance(row, Mapping)
        requirement_id = str(row["id"])
        need = _require_text(row.get("need"), "requirement need")
        status = row.get("status")
        support = row.get("support_fact_ids")
        if status not in {"supported", "partial", "missing"}:
            raise ValueError("requirement status is invalid")
        if (
            not isinstance(support, list)
            or len(support) != len(set(support))
            or not set(support) <= allowed_fact_ids
        ):
            raise ValueError("requirement fact citations are invalid")
        if status == "missing" and support:
            status = "partial"
        elif status == "partial" and not support:
            status = "missing"
        if status in {"supported", "partial"} and not support:
            raise ValueError("covered requirement lacks fact citations")
        statuses[requirement_id] = str(status)
        normalized_requirements.append(
            {
                "id": requirement_id,
                "need": need,
                "status": status,
                "support_fact_ids": list(support),
            }
        )

    target = value.get("answer_target_requirement_id")
    if target not in statuses:
        raise ValueError("answer target is not a current requirement")
    link_status = value.get("identity_link_status")
    if link_status not in {"strong", "uncertain", "missing"}:
        raise ValueError("identity link status is invalid")
    link_ids = value.get("identity_link_fact_ids")
    if (
        not isinstance(link_ids, list)
        or len(link_ids) != len(set(link_ids))
        or not set(link_ids) <= allowed_fact_ids
    ):
        raise ValueError("identity link fact citations are invalid")
    if link_status == "strong" and not link_ids:
        raise ValueError("strong identity link lacks fact citations")

    decision = value.get("decision")
    missing_need = value.get("missing_need")
    query = value.get("focused_query")
    if decision == "answer_ready":
        if (
            statuses[str(target)] not in {"supported", "partial"}
            or link_status != "strong"
            or query is not None
        ):
            raise ValueError("answer-ready reflection is inconsistent")
        missing_need = None
    elif decision == "follow_up":
        missing_need = _require_text(missing_need, "missing_need")
        query = _require_text(query, "focused_query")
        if query.casefold() == original_question.strip().casefold():
            raise ValueError("focused query repeats the original question")
        if not 3 <= len(query.split()) <= 24:
            raise ValueError("focused query must contain 3 to 24 words")
    elif decision == "insufficient":
        missing_need = _require_text(missing_need, "missing_need")
        if query is not None:
            raise ValueError("insufficient reflection must not contain a query")
    else:
        raise ValueError("reflection decision is invalid")

    return {
        "requirements": normalized_requirements,
        "answer_target_requirement_id": target,
        "identity_link_status": link_status,
        "identity_link_fact_ids": list(link_ids),
        "decision": decision,
        "missing_need": missing_need,
        "focused_query": query,
    }


def advance_after_reflection(
    state: QueryResearchState,
    *,
    reflection: Mapping[str, Any],
    new_docids: Sequence[str],
    new_fact_ids: Sequence[str],
    limits: AgenticLimits,
) -> QueryResearchState:
    """Commit one completed search/extract/reflect batch to query state."""

    if not 1 <= len(new_docids) <= limits.documents_per_search:
        raise ValueError("search round must add one to the per-search document limit")
    if len(new_docids) != len(set(new_docids)):
        raise ValueError("search round contains duplicate documents")
    if set(new_docids) & set(state.read_docids):
        raise ValueError("search round contains a previously read document")
    combined_docids = (*state.read_docids, *new_docids)
    if len(combined_docids) > limits.max_documents:
        raise ValueError("query document budget is exceeded")
    if len(new_fact_ids) != len(set(new_fact_ids)):
        raise ValueError("search round contains duplicate fact IDs")
    if set(new_fact_ids) & set(state.fact_ids):
        raise ValueError("search round contains a previously recorded fact ID")
    combined_fact_ids = (*state.fact_ids, *new_fact_ids)
    validated = validate_reflection(
        reflection,
        allowed_fact_ids=set(combined_fact_ids),
        original_question=state.question,
    )
    search_count = state.search_count + 1
    decision: Decision = validated["decision"]
    focused_query = validated["focused_query"]
    if decision == "follow_up" and search_count >= limits.max_searches:
        decision = "budget_exhausted"
        focused_query = None
    return replace(
        state,
        search_count=search_count,
        read_docids=tuple(combined_docids),
        fact_ids=tuple(combined_fact_ids),
        requirements=tuple(validated["requirements"]),
        decision=decision,
        focused_query=focused_query,
    )


def validate_answer(
    value: Mapping[str, Any], *, allowed_fact_ids: Set[str]
) -> dict[str, Any]:
    """Validate final fact-only synthesis and citation closure."""

    answer = _require_text(value.get("exact_answer"), "exact_answer")
    explanation = _require_text(value.get("explanation"), "explanation")
    cited = value.get("cited_fact_ids")
    if not isinstance(cited, list) or not cited:
        raise ValueError("answer must cite at least one fact")
    if len(cited) != len(set(cited)):
        raise ValueError("answer contains duplicate fact citations")
    if not set(cited) <= allowed_fact_ids:
        raise ValueError("answer cites an unknown fact")
    if len(answer) > 300 or len(explanation) > 1200:
        raise ValueError("answer text exceeds the frozen length bound")
    return {
        "exact_answer": answer,
        "explanation": explanation,
        "cited_fact_ids": list(cited),
    }


def finite_nonnegative(value: object, field: str) -> float:
    """Validate one aggregate cost or latency value."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    return result


__all__ = [
    "AgenticLimits",
    "QueryResearchState",
    "RankedPassageRef",
    "SelectedDocument",
    "is_document_absence_claim",
    "advance_after_reflection",
    "finite_nonnegative",
    "next_search_text",
    "select_unseen_documents",
    "validate_answer",
    "validate_extraction",
    "validate_reflection",
]
