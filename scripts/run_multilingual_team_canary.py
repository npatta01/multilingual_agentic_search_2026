#!/usr/bin/env python3
"""Run the bounded, source-language multilingual team canary.

The adapter reuses the repository's raw retriever, cached Luna reader, and
budgeted coordinator. It is a sequential feasibility canary; it does not
measure worker concurrency or answer quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol

import msgspec

from mast_retrieval.artifact_store import ArtifactStore
from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.provider_failure import ProviderCallFailure
from mast_retrieval.question_aware_reader import (
    ReaderGenerationResult,
    ReaderOutputInvalid,
    assemble_reader_bundle,
    build_reader_request,
    generate_cached_reader,
)
from mast_retrieval.rag import (
    CostBudget,
    CostCapExceeded,
    EvidenceBundle,
    build_evidence_bundle,
)
from mast_retrieval.research.config import load_research_config
from mast_retrieval.research.queries import SelectedQuery, load_selected_queries
from mast_retrieval.research.raw_retrieval import (
    RankedEvidence,
    rank_evidence,
)
from scripts import run_fixed500_english_regression as fixed

GLOBAL_SEARCH_CAP = 40  # includes the untouched native initial search
WORKER_SEARCH_CAP = 3
MAX_WORKERS = GLOBAL_SEARCH_CAP - 1  # allow workers that finish after one search
MAX_LEAD_REQUIREMENTS = 24
MAX_DOCS_PER_SEARCH = 5
MAX_DOCS_PER_WORKER = 15
CANARY_QIDS = ("de-58", "hi-354")
# Query-only bootstrap interpretation and coverage metadata change replay
# semantics even when the native question and passages are unchanged.
CANARY_SCHEMA = "mast-multilingual-team-canary-v2"
GENERIC_ANSWER_TARGET_NEED = "Return a corpus-grounded answer to the native question."
PINNED_MODEL = "openai/gpt-5.6-luna-20260709"
INPUT_PRICE = 0.40
OUTPUT_PRICE = 1.80
READER_MAX_TOKENS = 32_768

_LEAD_SYSTEM = (
    "You are a multilingual query interpreter. Analyze only the original native "
    "question supplied in the user message. Do not use reader facts, passages, "
    "reader needs, entities, or inferred relationships. Return requested_output "
    "with an output_type preserving the native answer category and a source_quote "
    "copied verbatim from the native question. For each bounded interpretation "
    "return a unique requirement_id, a focused need, an exact source_quote, "
    "interpretation_status (clear, ambiguous, or uninterpreted), and zero or more "
    "alternative readings. A source_quote must be an exact substring; never "
    "fabricate, translate, or paraphrase it. Do not include facts, support IDs, "
    "candidate judgments, acceptance judgments, or reader requirements. The first "
    "coordinator will assess source observations later. Return typed whole-number "
    "native_numeric_constraints only when the native question itself clearly states "
    "the interval; never infer a bound from source prose."
)


budgeted = fixed.BUDGET


@dataclass(frozen=True, slots=True)
class GroundedOriginalFact(budgeted.OriginalFact):
    source_spans: tuple[dict[str, Any], ...] = ()


class Retriever(Protocol):
    def search(self, query: SelectedQuery) -> RankedEvidence: ...


class LeadRequirementPayload(msgspec.Struct, frozen=True):
    requirement_id: str
    need: str
    source_quote: str
    interpretation_status: Literal["clear", "ambiguous", "uninterpreted"]
    alternatives: tuple[str, ...] = ()


class RequestedOutputPayload(msgspec.Struct, frozen=True):
    """The answer type and verbatim native-question phrase it names."""

    output_type: str
    source_quote: str


class NativeNumericConstraintPayload(msgspec.Struct, frozen=True):
    """Typed native bound selected by the provisional bootstrap reader."""

    constraint_id: str
    native_excerpt: str
    subject: str
    predicate: str
    lower: float
    upper: float
    unit: str
    candidate_handle: str | None = None


class LeadBootstrapPayload(msgspec.Struct, frozen=True):
    requirements: tuple[LeadRequirementPayload, ...]
    rationale: str
    requested_output: RequestedOutputPayload | None = None
    native_numeric_constraints: tuple[NativeNumericConstraintPayload, ...] = ()


_STRICT_PAYLOAD_TYPES: tuple[type[Any], ...] = (
    LeadBootstrapPayload,
    budgeted.AssignmentPlan,
    budgeted.ExtractionPayload,
    budgeted.WorkerReflection,
    budgeted.PacketSynthesis,
    budgeted.FinalAnswerPayload,
    budgeted.CoordinatorPlanWire,
    budgeted.CoordinatorPlan,
    budgeted.CoordinatedAnswerPayload,
    budgeted.AnswerGroundingAudit,
)


@dataclass(frozen=True, slots=True)
class LeadBootstrap:
    """Compact lead output; no raw source passages are retained here."""

    requirements: tuple[Any, ...]
    fact_ids: tuple[str, ...]
    cache_hit: bool
    provider_calls: int
    cost_usd: float
    requested_output: dict[str, str]
    native_numeric_constraints: tuple[budgeted.NativeNumericConstraint, ...] = ()
    question_interpretations: tuple[dict[str, Any], ...] = ()
    question_coverage_gaps: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class CanaryCase:
    qid: str
    language: str
    question_sha256: str
    evidence_status: str
    answer: str | None
    searches: int
    documents: int
    provider_calls: int
    cache_hits: int
    cost_usd: float
    subresearchers: int
    coordinator_steps: int
    stop_reason: str | None
    trace: dict[str, Any]
    admission_estimate_usd: float | None = None

    def summary(self) -> dict[str, Any]:
        trace_answer = self.trace.get("answer", {})
        answer_kind = (
            trace_answer.get("answer_kind")
            if isinstance(trace_answer, Mapping)
            else None
        )
        if answer_kind not in {"answer", "tentative_answer", "insufficient_evidence"}:
            # A typed answer kind is required at the public canary boundary.
            # Missing or malformed traces fail closed and never infer success
            # from the presence of an answer string.
            answer_kind = "insufficient_evidence"
        return {
            "qid": self.qid,
            "language": self.language,
            "question_sha256": self.question_sha256,
            "evidence_status": self.evidence_status,
            "answer_target_status": next(
                (
                    row["status"]
                    for row in self.trace.get("requirement_ledger", [])
                    if row["requirement_id"] == "answer-target"
                ),
                None,
            ),
            "answer_present": answer_kind != "insufficient_evidence",
            "answer_kind": answer_kind,
            "searches": self.searches,
            "documents": self.documents,
            "provider_calls": self.provider_calls,
            "cache_hits": self.cache_hits,
            "cost_usd": round(self.cost_usd, 8),
            "subresearchers": self.subresearchers,
            "coordinator_steps": self.coordinator_steps,
            "stop_reason": self.stop_reason,
            "admission_estimate_usd": (
                None
                if self.admission_estimate_usd is None
                else round(self.admission_estimate_usd, 8)
            ),
            "model": PINNED_MODEL,
            "concurrency": "sequential_canary_concurrency_not_exercised",
        }


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _strict_schema_errors(value: object, *, path: str = "$def") -> list[str]:
    errors: list[str] = []
    if isinstance(value, dict):
        if value.get("type") == "object":
            properties = value.get("properties")
            required = value.get("required")
            if not isinstance(properties, dict):
                errors.append(f"{path}.properties is not an object")
            if not isinstance(required, list):
                errors.append(f"{path}.required is not a list")
            if isinstance(properties, dict) and isinstance(required, list):
                if set(properties) != set(required):
                    errors.append(f"{path} properties and required differ")
            if value.get("additionalProperties") is not False:
                errors.append(f"{path}.additionalProperties is not false")
        for key, child in value.items():
            errors.extend(_strict_schema_errors(child, path=f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            errors.extend(_strict_schema_errors(child, path=f"{path}[{index}]"))
    return errors


def _strict_schema_audit() -> int:
    errors: list[str] = []
    for response_type in _STRICT_PAYLOAD_TYPES:
        schema = budgeted._rooted_json_schema(response_type)
        errors.extend(
            f"{response_type.__name__}: {error}"
            for error in _strict_schema_errors(schema)
        )
    if errors:
        raise ValueError("strict response schema audit failed: " + "; ".join(errors))
    return len(_STRICT_PAYLOAD_TYPES)


def _private_dir(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    ArtifactStore.require_ignored_git_location(resolved)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _configure_budget_prompts() -> None:
    """Scope multilingual prompts/model/prices to this imported coordinator."""

    # Reader cache identities include the complete request. This canary uses a
    # different max_tokens/provider-price configuration from the baseline, so
    # a baseline bootstrap reader is not expected to replay unless its request
    # identity matches exactly; a cache hit is never assumed by preflight.
    budgeted.MODEL_ID = PINNED_MODEL
    # The legacy coordinator accepts returned names via these two constants.
    # Requests/cache identities stay pinned; OpenRouter returns this known alias.
    budgeted.MODEL_REVISION = "openai/gpt-5.6-luna"
    budgeted.MODEL_INPUT_PRICE_USD_PER_MILLION = INPUT_PRICE
    budgeted.MODEL_OUTPUT_PRICE_USD_PER_MILLION = OUTPUT_PRICE
    if getattr(budgeted, "_multilingual_canary_configured", False):
        return
    budgeted._multilingual_canary_configured = True
    budgeted.SCHEMA = CANARY_SCHEMA
    budgeted.CACHE_SCHEMA = "mast-multilingual-team-structured-cache-v5"
    fixed.SCHEMA = "mast-multilingual-team-retrieval-v1"
    suffix = (
        " The question may be multilingual; the fixed corpus is "
        "English. Preserve the native query and "
        "use only corpus quotes; a focused follow-up may be English, but must "
        "not repeat or translate the complete native question."
    )
    for name in (
        "_ASSIGNMENT_SYSTEM",
        "_EXTRACTION_SYSTEM",
        "_REFLECTION_SYSTEM",
        "_PACKET_SYSTEM",
        "_FINAL_SYSTEM",
        "_COORDINATOR_SYSTEM",
        "_COORDINATED_FINAL_SYSTEM",
    ):
        setattr(
            budgeted,
            name,
            getattr(budgeted, name).replace(
                "English question", "source-language question"
            )
            + suffix,
        )


def _reader_bundle(query: SelectedQuery, ranked: RankedEvidence) -> EvidenceBundle:
    return build_evidence_bundle(
        qid=query.qid,
        language=query.language,
        question=query.text,
        retrieved_docids=ranked.retrieved_docids,
        reranked_passages=ranked.passages,
        passage_limit=min(50, len(ranked.passages)),
    )


def _lead_prompt(
    query: SelectedQuery,
    compact: EvidenceBundle | None,
    reader: ReaderGenerationResult | None,
) -> str:
    # Keep this prompt byte-independent of the reader and retrieved passages.
    # The reader's unresolved needs are useful search hints, but they are not
    # native question interpretation and are handed to the pool separately.
    return json.dumps(
        {
            "original_question": query.text,
            "question_sha256": query.text_sha256,
            "answer_target": (
                "State a concrete final lookup target and its acceptance "
                "condition for answering the native question."
            ),
            "requested_output": (
                "Return the requested answer type and copy a short source_quote "
                "verbatim from original_question; source_quote must be an exact "
                "substring of original_question."
            ),
            "interpretation_requirements": (
                "Return focused native-question interpretations only. Each row must "
                "contain a unique requirement_id, need, exact source_quote, "
                "interpretation_status, and alternatives. Do not return facts, "
                "support IDs, candidate judgments, or reader needs."
            ),
            "interpretation_status_values": [
                "clear",
                "ambiguous",
                "uninterpreted",
            ],
            "native_numeric_constraint_policy": (
                "Return a typed native_numeric_constraint only for a clearly stated "
                "whole-number interval in original_question."
            ),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _native_integer_spans(text: str) -> tuple[tuple[int, int, str], ...]:
    """Find conservative Unicode decimal literals without interpreting them."""

    spans: list[tuple[int, int, str]] = []
    index = 0
    while index < len(text):
        if not text[index].isdecimal():
            index += 1
            continue
        start = index
        while index < len(text) and text[index].isdecimal():
            index += 1
        end = index
        try:
            "".join(str(unicodedata.digit(char)) for char in text[start:end])
        except (TypeError, ValueError):
            continue
        spans.append((start, end, text[start:end]))
    return tuple(spans)


def _question_interpretations(
    query: SelectedQuery, payload: LeadBootstrapPayload
) -> tuple[dict[str, Any], ...]:
    """Materialize native quotes and host-owned offsets from a lead payload."""

    payload = _ensure_answer_target_requirement(payload)
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in payload.requirements:
        requirement_id = row.requirement_id.strip()
        if not requirement_id or requirement_id in seen_ids:
            raise ValueError(
                "question_contract.requirement_id_invalid: duplicated or empty"
            )
        if not row.source_quote:
            raise ValueError(
                "question_contract.native_quote_not_exact: source_quote must be a "
                "non-empty exact substring"
            )
        start = query.text.find(row.source_quote)
        if start < 0:
            raise ValueError(
                "question_contract.native_quote_not_exact: source_quote must be an "
                "exact substring"
            )
        alternatives = tuple(value.strip() for value in row.alternatives)
        if any(not value for value in alternatives):
            raise ValueError("question_contract.alternatives_invalid: empty value")
        if len(alternatives) != len(set(alternatives)):
            raise ValueError("question_contract.alternatives_invalid: duplicated")
        rows.append(
            {
                "requirement_id": requirement_id,
                "need": row.need.strip(),
                "source_quote": row.source_quote,
                "interpretation_status": row.interpretation_status,
                "alternatives": alternatives,
                "start_offset": start,
                "end_offset": start + len(row.source_quote),
            }
        )
        seen_ids.add(requirement_id)
    if not rows:
        raise ValueError("lead must return at least one interpretation")
    return tuple(rows)


def _question_coverage_gaps(
    query: SelectedQuery,
    interpretations: Sequence[Mapping[str, Any]],
    native_numeric_constraints: Sequence[budgeted.NativeNumericConstraint],
) -> tuple[dict[str, Any], ...]:
    """Record uncovered text and numeric literals as interpretation gaps only."""

    text = query.text
    intervals = sorted(
        (
            int(row["start_offset"]),
            int(row["end_offset"]),
        )
        for row in interpretations
    )
    gaps: list[dict[str, Any]] = []
    cursor = 0
    for start, end in intervals:
        if start < cursor:
            cursor = max(cursor, end)
            continue
        segment = text[cursor:start]
        stripped = segment.strip()
        if stripped:
            left = cursor + len(segment) - len(segment.lstrip())
            right = start - len(segment) + len(segment.rstrip())
            gaps.append(
                {
                    "kind": "native_span",
                    "text": text[left:right],
                    "start_offset": left,
                    "end_offset": right,
                    "reason": "uncovered_by_bootstrap_interpretation",
                }
            )
        cursor = max(cursor, end)
    tail = text[cursor:]
    stripped_tail = tail.strip()
    if stripped_tail:
        left = cursor + len(tail) - len(tail.lstrip())
        gaps.append(
            {
                "kind": "native_span",
                "text": text[left : cursor + len(tail.rstrip())],
                "start_offset": left,
                "end_offset": cursor + len(tail.rstrip()),
                "reason": "uncovered_by_bootstrap_interpretation",
            }
        )

    constraint_intervals: list[tuple[int, int]] = []
    for constraint in native_numeric_constraints:
        start = text.find(constraint.native_excerpt)
        if start >= 0:
            constraint_intervals.append((start, start + len(constraint.native_excerpt)))
    for start, end, literal in _native_integer_spans(text):
        if any(
            cstart <= start and end <= cend for cstart, cend in constraint_intervals
        ):
            continue
        gaps.append(
            {
                "kind": "numeric_literal",
                "text": literal,
                "start_offset": start,
                "end_offset": end,
                "reason": "numeric_literal_has_no_typed_native_constraint",
            }
        )
    return tuple(gaps)


def _validate_lead(
    payload: LeadBootstrapPayload,
    *,
    query: SelectedQuery,
    reader: ReaderGenerationResult | None,
) -> LeadBootstrapPayload:
    # ``reader`` is intentionally ignored: bootstrap semantics must be a
    # function of the native question alone. Reader observations become
    # provisional search leads on the pool and are assessed by coordination.
    del reader
    requested_output = payload.requested_output
    if requested_output is None:
        raise ValueError("requested_output is required")
    output_type = requested_output.output_type.strip()
    source_quote = requested_output.source_quote
    if not output_type:
        raise ValueError("requested output output_type must be non-empty")
    if not source_quote or source_quote not in query.text:
        raise ValueError(
            "question_contract.requested_output_quote_not_exact: source_quote must "
            "be an exact substring of the "
            "native question"
        )
    payload = _ensure_answer_target_requirement(payload)
    requirement_ids = tuple(row.requirement_id for row in payload.requirements)
    if any(not value.strip() for value in requirement_ids):
        raise ValueError("lead requirement ID is empty")
    if any(value != value.strip() for value in requirement_ids):
        raise ValueError("lead requirement IDs must be canonical")
    if len(requirement_ids) != len(set(requirement_ids)):
        raise ValueError("lead requirement IDs are duplicated")
    if len(requirement_ids) > MAX_LEAD_REQUIREMENTS:
        raise ValueError("lead created too many focused requirements")
    for row in payload.requirements:
        native_question = query.text.strip().casefold()
        combined_need = row.need.casefold()
        if not row.need.strip() or native_question in combined_need:
            raise ValueError("lead requirement contains the complete native question")
        if row.interpretation_status not in {
            "clear",
            "ambiguous",
            "uninterpreted",
        }:
            raise ValueError("lead interpretation_status is invalid")
    seen_constraints: set[str] = set()
    for row in payload.native_numeric_constraints:
        constraint = budgeted.NativeNumericConstraint(
            constraint_id=row.constraint_id,
            native_excerpt=row.native_excerpt,
            subject=row.subject,
            predicate=row.predicate,
            lower=row.lower,
            upper=row.upper,
            unit=row.unit,
            candidate_handle=row.candidate_handle,
        )
        if constraint.constraint_id in seen_constraints:
            raise ValueError("native numeric constraint IDs are duplicated")
        if constraint.native_excerpt not in query.text:
            raise ValueError(
                "native numeric constraint excerpt must be an exact substring "
                "of the native question"
            )
        seen_constraints.add(constraint.constraint_id)
    _question_interpretations(query, payload)
    return payload


def _ensure_answer_target_requirement(
    payload: LeadBootstrapPayload,
) -> LeadBootstrapPayload:
    """Materialize the native answer target when a lead omitted its ID.

    ``requested_output`` is already validated against the immutable native
    question. Deriving this one requirement locally keeps older or compact
    lead responses replayable without accepting any reader fact or support
    judgment as bootstrap evidence.
    """

    if any(row.requirement_id == "answer-target" for row in payload.requirements):
        return payload
    requested_output = payload.requested_output
    if requested_output is None:
        raise ValueError(
            "question_contract.answer_target_missing: requested_output is required"
        )
    target = LeadRequirementPayload(
        requirement_id="answer-target",
        need=_canonical_answer_target_need(requested_output),
        source_quote=requested_output.source_quote,
        interpretation_status="clear",
        alternatives=(),
    )
    requirements = (target, *payload.requirements)
    if len(requirements) > MAX_LEAD_REQUIREMENTS:
        raise ValueError("lead created too many focused requirements")
    return msgspec.structs.replace(payload, requirements=requirements)


def _native_numeric_constraints(
    payload: LeadBootstrapPayload,
) -> tuple[budgeted.NativeNumericConstraint, ...]:
    """Convert validated bootstrap bounds into immutable pool metadata."""

    return tuple(
        budgeted.NativeNumericConstraint(
            constraint_id=row.constraint_id,
            native_excerpt=row.native_excerpt,
            subject=row.subject,
            predicate=row.predicate,
            lower=row.lower,
            upper=row.upper,
            unit=row.unit,
            candidate_handle=row.candidate_handle,
        )
        for row in payload.native_numeric_constraints
    )


def _canonical_answer_target_need(
    requested_output: RequestedOutputPayload | Mapping[str, str],
) -> str:
    """Build the immutable answer target from the bootstrap handoff only."""

    if isinstance(requested_output, Mapping):
        output_type = requested_output["output_type"]
        source_quote = requested_output["source_quote"]
    else:
        output_type = requested_output.output_type
        source_quote = requested_output.source_quote
    return (
        f"Identify the requested {output_type.strip()} signaled by the "
        f"native-question phrase {source_quote!r}."
    )


def _canonical_answer_target_acceptance(
    requested_output: RequestedOutputPayload | Mapping[str, str],
) -> str:
    """Describe evidence for the requested output, without a candidate claim."""

    if isinstance(requested_output, Mapping):
        output_type = requested_output["output_type"]
    else:
        output_type = requested_output.output_type
    source_quote = (
        requested_output["source_quote"]
        if isinstance(requested_output, Mapping)
        else requested_output.source_quote
    )
    return (
        f"Corpus evidence identifies the requested {output_type.strip()} signaled by "
        f"native-question phrase {source_quote!r}, consistently with the native "
        "question's identifying constraints and without a material unresolved conflict."
    )


def _materialize_lead_requirements(
    payload: LeadBootstrapPayload,
) -> tuple[Any, ...]:
    """Materialize unassessed native interpretations for coordination."""

    payload = _ensure_answer_target_requirement(payload)
    return tuple(
        budgeted.OriginalRequirement(
            requirement_id=row.requirement_id,
            need=(
                _canonical_answer_target_need(payload.requested_output)
                if row.requirement_id == "answer-target"
                and payload.requested_output is not None
                else row.need.strip()
            ),
            status="missing",
            support_fact_ids=(),
            acceptance_condition=(
                _canonical_answer_target_acceptance(payload.requested_output)
                if row.requirement_id == "answer-target"
                and payload.requested_output is not None
                else (
                    "Corpus evidence must address the native interpretation "
                    "anchored by "
                    f"{row.source_quote!r}."
                )
            ),
            provisional=True,
        )
        for row in payload.requirements
    )


def _fallback_lead(
    query: SelectedQuery, reader: ReaderGenerationResult | None
) -> LeadBootstrap:
    del reader
    requested_output = {
        "output_type": "requested answer",
        "source_quote": query.text,
    }
    fallback_payload = LeadBootstrapPayload(
        requirements=(
            LeadRequirementPayload(
                "answer-target",
                "Identify the requested answer from the native question.",
                query.text,
                "uninterpreted",
                (),
            ),
        ),
        rationale=(
            "Reader or lead interpretation was unavailable; "
            "preserve the native question verbatim."
        ),
        requested_output=RequestedOutputPayload("requested answer", query.text),
    )
    requirements = _materialize_lead_requirements(fallback_payload)
    interpretations = _question_interpretations(query, fallback_payload)
    numeric_constraints: tuple[budgeted.NativeNumericConstraint, ...] = ()
    return LeadBootstrap(
        tuple(requirements),
        (),
        False,
        0,
        0.0,
        requested_output,
        numeric_constraints,
        interpretations,
        _question_coverage_gaps(query, interpretations, numeric_constraints),
    )


def _build_pool(
    query: SelectedQuery,
    source: EvidenceBundle,
    ranked: RankedEvidence,
    reader: ReaderGenerationResult | None,
    lead: LeadBootstrap,
) -> Any:
    provisional_reader_leads = (
        tuple(msgspec.to_builtins(need) for need in reader.record.unresolved_needs)
        if reader is not None
        else ()
    )
    original_facts: list[Any] = []
    if reader is not None:
        for fact in reader.record.facts:
            span = fact.spans[0]
            original_facts.append(
                GroundedOriginalFact(
                    fact_id=fact.evidence_id,
                    claim=fact.text,
                    exact_quote=span.exact_quote,
                    passage_id=span.source_passage_id,
                    source_spans=tuple(
                        msgspec.to_builtins(item) for item in fact.spans
                    ),
                    requirement_ids=tuple(
                        row.requirement_id
                        for row in lead.requirements
                        if fact.evidence_id in row.support_fact_ids
                    ),
                )
            )
    exposed = {row.passage_id for row in source.passages}
    passages = tuple(
        row.passage for row in ranked.passages if row.passage.passage_id in exposed
    )
    original_documents = tuple(dict.fromkeys(row.docid for row in passages))
    return budgeted.CachedPassagePool(
        qid=query.qid,
        question=query.text,
        question_sha256=query.text_sha256,
        original_query_verified=True,
        passages=passages,
        original_fact_ids=tuple(row.fact_id for row in original_facts),
        original_documents=original_documents,
        original_facts=tuple(original_facts),
        original_requirements=lead.requirements,
        requested_output=lead.requested_output,
        native_numeric_constraints=lead.native_numeric_constraints,
        question_interpretations=lead.question_interpretations,
        question_coverage_gaps=lead.question_coverage_gaps,
        provisional_reader_leads=provisional_reader_leads,
        prior_searches=1,
    )


class SharedRetriever:
    def __init__(self, config: Any, runtime: Any):
        self.config = config
        self.runtime = runtime

    def search(self, query: SelectedQuery) -> RankedEvidence:
        return rank_evidence(
            query=query,
            dense_candidates=self.runtime.dense_candidates(query.text),
            reranker=self.runtime.reranker,
            candidate_documents=self.config.retrieval.candidate_documents,
            passages_per_document=self.config.retrieval.passages_per_document,
            candidate_passages=self.config.reranking.candidate_passages,
            answer_passages=self.config.reranking.answer_passages,
        )


def _document_search(retriever: Any, run_dir: Path) -> Any:
    return fixed.Fixed500DocumentSearch(
        run_dir=run_dir / "retrieval",
        dense_candidates=retriever.runtime.dense_candidates,
        reranker=retriever.runtime.reranker,
        document_passages=retriever.runtime.document_passages,
    )


def _scoped_run_qid(original_run_qid: Callable[..., Any]) -> Callable[..., Any]:
    """Scope evidence while preserving the source question and identity."""

    def run(pool: Any, **kwargs: Any) -> Any:
        assignment = kwargs.get("assignment_override")
        if assignment is None:
            raise ValueError("worker assignment is required")
        parent = assignment.parent_need_ids[0]
        scoped_requirements = tuple(
            row for row in pool.original_requirements if row.requirement_id == parent
        )
        if not scoped_requirements:
            raise ValueError("worker parent requirement is absent")
        if (
            parent == "answer-target"
            and scoped_requirements[0].need.strip().casefold()
            == GENERIC_ANSWER_TARGET_NEED.casefold()
        ):
            raise ValueError("generic answer-target fallback cannot be dispatched")
        scoped_facts = tuple(
            fact
            for fact in pool.original_facts
            if parent in fact.requirement_ids
            or fact.fact_id in scoped_requirements[0].support_fact_ids
        )
        scoped_pool = replace(
            pool,
            original_requirements=scoped_requirements,
            original_fact_ids=tuple(fact.fact_id for fact in scoped_facts),
            original_facts=scoped_facts,
        )
        scoped_assignment = msgspec.structs.replace(
            assignment,
            assignment_id=(
                f"{assignment.assignment_id}@{pool.qid}:{pool.question_sha256}"
            ),
        )
        result = original_run_qid(
            scoped_pool,
            **{**kwargs, "assignment_override": scoped_assignment},
        )
        if hasattr(result, "assignment") and hasattr(result, "packet"):
            packet = replace(result.packet, assignment_id=assignment.assignment_id)
            return replace(
                result,
                assignment=msgspec.structs.replace(
                    result.assignment,
                    assignment_id=assignment.assignment_id,
                ),
                packet=packet,
                packet_evidence_sha256=budgeted._packet_evidence_hash(packet),
            )
        return result

    return run


def run_case(
    query: SelectedQuery,
    *,
    config: Any,
    retriever: Retriever,
    cache: LLMResponseCache,
    provider_call: Callable[[Mapping[str, Any]], tuple[dict[str, Any], float]],
    budget: CostBudget,
    run_dir: Path,
    document_search: Any | None = None,
    ranked: RankedEvidence | None = None,
) -> CanaryCase:
    starting_cost = budget.spent_usd
    calls: list[dict[str, Any]] = []
    transport = provider_call
    bootstrap_budget = budgeted._ResearchBudget(
        budget, budgeted._finalization_reserve()
    )
    active_budget: Any = bootstrap_budget

    def counted_provider(body: Mapping[str, Any]) -> tuple[dict[str, Any], float]:
        reservation = budgeted._maximum_request_cost_usd(body)
        active_budget.ensure_call_allowed(reservation)
        call_record = {
            "model": body.get("model"),
            "response_schema": body.get("response_format", {})
            .get("json_schema", {})
            .get("name"),
        }
        calls.append(call_record)

        def record_failure(failure: ProviderCallFailure) -> None:
            call_record["failure"] = {
                "reason_code": failure.reason_code,
                "http_status": failure.http_status,
                "elapsed_ms": failure.elapsed_ms,
                "dispatched": failure.dispatched,
                "retryable": failure.retryable,
            }

        try:
            result = transport(body)
        except ProviderCallFailure as exc:
            record_failure(exc)
            if exc.dispatched:
                active_budget.charge_unknown(reservation)
            raise
        except (RuntimeError, ValueError):
            active_budget.charge_unknown(reservation)
            raise
        call_record["model_returned"] = result[0].get("model")
        call_record["provider"] = result[0].get("provider")
        try:
            budgeted._provider_usage(result[0])
        except ProviderCallFailure as exc:
            record_failure(exc)
            raise
        except (RuntimeError, ValueError):
            failure = ProviderCallFailure(
                reason_code="invalid_usage",
                http_status=None,
                elapsed_ms=max(0, round(float(result[1]) * 1000)),
                dispatched=True,
                retryable=False,
            )
            record_failure(failure)
            active_budget.charge_unknown(reservation)
            raise failure from None
        return result

    provider_call = counted_provider
    ranked = retriever.search(query) if ranked is None else ranked
    _validate_initial_ranked(query, ranked)
    source = _reader_bundle(query, ranked)
    case_dir = _private_dir(run_dir / "cases" / query.qid)
    (case_dir / "initial-source.json").write_bytes(msgspec.json.encode(source))
    reader: ReaderGenerationResult | None = None
    reader_attempt: ReaderGenerationResult | None = None
    reader_error: str | None = None
    error_details: dict[str, Any] = {}
    compact: EvidenceBundle | None = None

    def bootstrap_terminal_case(
        *,
        reader_for_evidence: ReaderGenerationResult | None,
        lead_error_name: str | None,
        stop_reason: str,
        bootstrap_reason: str | None = None,
    ) -> CanaryCase:
        """Return an incomplete bootstrap result while retaining valid facts."""

        terminal_lead = _fallback_lead(query, reader_for_evidence)
        (case_dir / "bootstrap.json").write_bytes(_json(asdict(terminal_lead)))
        terminal_pool = _build_pool(
            query, source, ranked, reader_for_evidence, terminal_lead
        )
        retained_facts: list[dict[str, Any]] = []
        if reader_for_evidence is not None:
            retained_facts.extend(
                {
                    "fact_id": fact.evidence_id,
                    "claim": fact.text,
                    "citations": [span.exact_quote for span in fact.spans],
                }
                for fact in reader_for_evidence.record.facts
            )
        trace = {
            "schema": CANARY_SCHEMA,
            "qid": query.qid,
            "language": query.language,
            "question": query.text,
            "question_sha256": query.text_sha256,
            "reader_error": reader_error,
            "lead_error": lead_error_name,
            "stop_reason": stop_reason,
            "error_details": error_details,
            "coordinator": {"status": "not_dispatched"},
            "worker_dispatches": 0,
            "provider_attempts": calls,
            "search_events": [],
            "reader": (
                None
                if reader_for_evidence is None
                else msgspec.to_builtins(reader_for_evidence.record)
            ),
            "reader_evidence": retained_facts,
            "answer": {
                "answer": "Insufficient evidence.",
                "substantive_answer": None,
                "answer_kind": "insufficient_evidence",
                "evidence_status": "best_effort",
                "cited_fact_ids": [],
                "operational_stop_reason": stop_reason,
            },
            "pool": {
                "original_fact_ids": list(terminal_pool.original_fact_ids),
                "original_documents": list(terminal_pool.original_documents),
                "source_passage_count": len(terminal_pool.passages),
            },
            "concurrency": "sequential_canary_concurrency_not_exercised",
        }
        if bootstrap_reason is not None:
            trace["bootstrap_reason"] = bootstrap_reason
        return CanaryCase(
            query.qid,
            query.language,
            query.text_sha256,
            "partial" if retained_facts else "best_effort",
            "Insufficient evidence.",
            1,
            len(terminal_pool.original_documents),
            len(calls),
            int(reader_attempt.cache_hit if reader_attempt else False),
            budget.spent_usd - starting_cost,
            0,
            0,
            stop_reason,
            trace,
        )

    reader_cost_exhausted = False
    try:
        reader = generate_cached_reader(
            source,
            cache=cache,
            provider_call=provider_call,
            budget=bootstrap_budget,
            model=PINNED_MODEL,
            model_revision=PINNED_MODEL,
            provider="OpenAI",
            max_tokens=READER_MAX_TOKENS,
            input_price_usd_per_million=INPUT_PRICE,
            output_price_usd_per_million=OUTPUT_PRICE,
            reading_scope="packet",
        )
        reader_attempt = reader
    except CostCapExceeded as exc:
        reader_cost_exhausted = True
        reader = None
        reader_error = type(exc).__name__
        error_details["reader"] = {
            "message": str(exc),
            "provider_calls": getattr(exc, "provider_calls", 0),
            "reported_cost_usd": getattr(exc, "reported_cost_usd", 0.0),
            "reserved_cost_usd": getattr(exc, "reserved_cost_usd", 0.0),
        }
        compact = None
    except (RuntimeError, ValueError, ReaderOutputInvalid) as exc:
        reader_error = type(exc).__name__
        error_details["reader"] = {
            "message": str(exc),
            "validation_errors": list(getattr(exc, "validation_errors", ())),
        }
        compact = None
        provider_failure = (
            exc
            if isinstance(exc, ProviderCallFailure)
            else exc.__cause__
            if isinstance(exc.__cause__, ProviderCallFailure)
            else None
        )
        if provider_failure is not None and (
            provider_failure.reason_code == "configuration_error"
            or provider_failure.http_status in {401, 403}
        ):
            return bootstrap_terminal_case(
                reader_for_evidence=reader,
                lead_error_name=None,
                stop_reason="ProviderConfigurationError",
            )

    if reader_cost_exhausted:
        return bootstrap_terminal_case(
            reader_for_evidence=None,
            lead_error_name=None,
            stop_reason="CostCapExceeded",
        )

    if reader is not None:
        try:
            compact_result = assemble_reader_bundle(
                source, reader.record, expected_provider="OpenAI"
            )
            compact = compact_result.bundle
        except (RuntimeError, ValueError, ReaderOutputInvalid) as exc:
            # A generation result is not evidence until strict assembly also
            # succeeds. Keep its accounting, but quarantine its facts.
            reader_attempt = reader
            reader = None
            reader_error = type(exc).__name__
            error_details["reader"] = {
                "message": str(exc),
                "validation_errors": list(getattr(exc, "validation_errors", ())),
            }
            compact = None

    if reader is not None:
        (case_dir / "initial-reader.json").write_bytes(
            msgspec.json.encode(reader.record)
        )
    lead = _fallback_lead(query, reader)
    lead_error: str | None = None
    lead_budget_denied = False
    try:
        call = budgeted._structured_call(
            response_name="multilingual_compact_lead",
            response_type=LeadBootstrapPayload,
            system_prompt=_LEAD_SYSTEM,
            user_prompt=_lead_prompt(query, compact, reader),
            max_tokens=8_192,
            cache=cache,
            provider_call=provider_call,
            cost_budget=bootstrap_budget,
            payload_validator=lambda payload: _validate_lead(
                payload, query=query, reader=reader
            ),
        )
        lead_payload = _ensure_answer_target_requirement(call.payload)
        lead = LeadBootstrap(
            requirements=tuple(_materialize_lead_requirements(lead_payload)),
            # Bootstrap is query-only; reader evidence is carried by the pool
            # as observations and assessed by the coordinator.
            fact_ids=(),
            cache_hit=call.cache_hit,
            provider_calls=call.provider_calls,
            cost_usd=call.cost_usd,
            requested_output=msgspec.to_builtins(lead_payload.requested_output),
            native_numeric_constraints=_native_numeric_constraints(lead_payload),
            question_interpretations=_question_interpretations(query, lead_payload),
            question_coverage_gaps=(),
        )
        lead = replace(
            lead,
            question_coverage_gaps=_question_coverage_gaps(
                query,
                lead.question_interpretations,
                lead.native_numeric_constraints,
            ),
        )
    except CostCapExceeded as exc:
        # Keep the deterministic fallback lead when either the protected
        # reserve wrapper or the underlying shared-cap guard denies a lead
        # attempt. The coordinator can still finalize from the reader pool.
        lead_budget_denied = True
        if budget.cap_usd - budget.spent_usd < budgeted._finalization_reserve():
            return bootstrap_terminal_case(
                reader_for_evidence=reader,
                lead_error_name=type(exc).__name__,
                stop_reason="CostCapExceeded",
            )
        lead_error = type(exc).__name__
        error_details["lead"] = {
            "message": str(exc),
            "provider_calls": getattr(exc, "provider_calls", 0),
            "reported_cost_usd": getattr(exc, "reported_cost_usd", 0.0),
            "reserved_cost_usd": getattr(exc, "reserved_cost_usd", 0.0),
        }
    except (RuntimeError, ValueError) as exc:
        lead_error = type(exc).__name__
        error_details["lead"] = {"message": str(exc)}

    (case_dir / "bootstrap.json").write_bytes(_json(asdict(lead)))
    if lead_error is not None and not lead_budget_denied:
        return bootstrap_terminal_case(
            reader_for_evidence=reader,
            lead_error_name=lead_error,
            stop_reason=lead_error,
            bootstrap_reason="lead_bootstrap_invalid",
        )
    pool = _build_pool(query, source, ranked, reader, lead)
    case_dir = _private_dir(run_dir / "cases" / query.qid)
    search_adapter = (
        document_search
        if document_search is not None
        else _document_search(retriever, case_dir)
    )
    search_events: list[dict[str, Any]] = []

    def measured_search(
        pool: Any, text: str, *, seen_docids: set[str], limit: int
    ) -> Any:
        event = {"query_sha256": _sha(text), "documents": []}
        search_events.append(event)
        docs = search_adapter(pool, text, seen_docids=seen_docids, limit=limit)
        event["documents"] = [doc.docid for doc in docs]
        return docs

    progress: dict[str, Any] = {}
    structured_cache_hits = 0
    original_structured_call = budgeted._structured_call

    def measured_structured_call(**kwargs: Any) -> Any:
        nonlocal structured_cache_hits
        call = original_structured_call(**kwargs)
        structured_cache_hits += int(call.cache_hit)
        return call

    budgeted._structured_call = measured_structured_call
    original_run_qid = budgeted.run_qid
    budgeted.run_qid = _scoped_run_qid(original_run_qid)
    active_budget = budget
    try:
        result = budgeted.run_coordinated_qid(
            pool,
            run_dir=case_dir,
            cache=cache,
            provider_call=provider_call,
            cost_budget=budget,
            progress=progress,
            document_search=measured_search,
            local_limits=budgeted.SubresearcherLimits(
                max_searches=WORKER_SEARCH_CAP,
                documents_per_search=MAX_DOCS_PER_SEARCH,
                max_documents=MAX_DOCS_PER_WORKER,
            ),
            global_limits=budgeted.GlobalResearchLimits(
                max_searches=GLOBAL_SEARCH_CAP,
                max_documents=len(pool.original_documents)
                + (GLOBAL_SEARCH_CAP - 1) * MAX_DOCS_PER_SEARCH,
                max_subresearchers=MAX_WORKERS,
                max_consecutive_zero_yield_subresearchers=2,
            ),
        )
    except (RuntimeError, ValueError) as exc:
        trace = {
            "schema": CANARY_SCHEMA,
            "qid": query.qid,
            "language": query.language,
            "question": query.text,
            "question_sha256": query.text_sha256,
            "reader_error": reader_error,
            "lead_error": lead_error,
            "stop_reason": type(exc).__name__,
            "answer": {
                "answer": "Insufficient evidence.",
                "answer_kind": "insufficient_evidence",
                "evidence_status": "best_effort",
                "cited_fact_ids": [],
            },
            "error_details": {**error_details, "coordinator": {"message": str(exc)}},
            "search_events": search_events,
            "coordinator_progress": dict(progress),
            "provider_attempts": calls,
            "concurrency": "sequential_canary_concurrency_not_exercised",
        }
        return CanaryCase(
            query.qid,
            query.language,
            query.text_sha256,
            "best_effort" if reader is None else "partial",
            "Insufficient evidence.",
            1 + len(search_events),
            len(pool.original_documents)
            + sum(len(e["documents"]) for e in search_events),
            len(calls),
            budgeted_calls_cache_hits(lead)
            + structured_cache_hits
            + int(reader_attempt.cache_hit if reader_attempt else False),
            budget.spent_usd - starting_cost,
            progress.get("subresearchers", 0),
            progress.get("coordinator_steps", 0),
            type(exc).__name__,
            trace,
        )
    finally:
        budgeted.run_qid = original_run_qid
        budgeted._structured_call = original_structured_call
    trace = {
        "schema": CANARY_SCHEMA,
        "qid": query.qid,
        "language": query.language,
        "question": query.text,
        "question_sha256": query.text_sha256,
        "reader_error": reader_error,
        "lead_error": lead_error,
        "coordinator": budgeted.summarize_coordinated_trial(result),
        "coordinator_progress": dict(progress),
        "error_details": error_details,
        "answer": asdict(result.answer),
        "evidence_packets": [asdict(packet) for packet in result.packets],
        "accepted_facts": list(result.accepted_facts),
        "requirement_ledger": [asdict(row) for row in result.requirement_ledger],
        "provider_attempts": calls,
        "search_events": search_events,
        "initial_search": msgspec.to_builtins(ranked.search_audit),
        "pool": {
            "original_fact_ids": list(pool.original_fact_ids),
            "original_documents": list(pool.original_documents),
            "source_passage_count": len(pool.passages),
        },
        "concurrency": "sequential_canary_concurrency_not_exercised",
    }
    return CanaryCase(
        query.qid,
        query.language,
        query.text_sha256,
        result.answer.evidence_status,
        result.answer.answer,
        1 + len(search_events),
        len(pool.original_documents)
        + sum(len(event["documents"]) for event in search_events),
        len(calls),
        structured_cache_hits
        + int(lead.cache_hit)
        + int(reader_attempt.cache_hit if reader_attempt else False),
        budget.spent_usd - starting_cost,
        result.subresearchers,
        result.coordinator_steps,
        result.stop_reason,
        trace,
    )


def budgeted_calls_cache_hits(lead: LeadBootstrap) -> int:
    return int(lead.cache_hit)


def _qids(raw: Sequence[str]) -> tuple[str, ...]:
    values = tuple(
        qid.strip() for item in raw for qid in item.split(",") if qid.strip()
    )
    if not values or len(values) != len(set(values)):
        raise ValueError("qids must be unique non-empty values")
    return values


def _case_admission_reserve_usd(source: EvidenceBundle) -> float:
    """Return the packet-specific reader plus finalization admission need.

    The reader request contains the sealed native retrieval packet, so its
    input reservation is calculated from the actual request bytes. Both the
    initial and one repair attempt are admitted conservatively. The existing
    coordinator reserve protects its final answer; this estimate does not cap
    spending after admission, and all admitted calls use the shared budget.
    """

    reader_requests = tuple(
        build_reader_request(
            source,
            repair=repair,
            validation_errors=("schema_validation_failed",),
            model=PINNED_MODEL,
            model_revision=PINNED_MODEL,
            provider="OpenAI",
            max_tokens=READER_MAX_TOKENS,
            input_price_usd_per_million=INPUT_PRICE,
            output_price_usd_per_million=OUTPUT_PRICE,
            reading_scope="packet",
        )
        for repair in (False, True)
    )
    reader_reserve = math.fsum(
        budgeted._maximum_request_cost_usd(body) for body in reader_requests
    )
    reserve = reader_reserve + budgeted._finalization_reserve()
    if not math.isfinite(reserve) or reserve <= 0:
        raise ValueError("case admission reserve is invalid")
    return reserve


def _validate_initial_ranked(query: SelectedQuery, ranked: RankedEvidence) -> None:
    if ranked.qid != query.qid or ranked.question_sha256 != query.text_sha256:
        raise ValueError("initial retrieval changed native query identity")
    if (
        not ranked.search_audit.original_query
        or ranked.search_audit.query_sha256 != query.text_sha256
    ):
        raise ValueError("initial retrieval did not use the original native query")


def _unstarted_case(
    query: SelectedQuery,
    *,
    ranked: RankedEvidence,
    admission_estimate_usd: float,
    remaining_usd: float,
) -> CanaryCase:
    """Record a case refused before provider work begins.

    Native retrieval already ran to price the packet-specific reader request;
    no reader, bootstrap provider call, worker, or finalizer is started.
    """

    stop_reason = "BudgetAdmissionDenied"
    trace = {
        "schema": CANARY_SCHEMA,
        "qid": query.qid,
        "language": query.language,
        "question_sha256": query.text_sha256,
        "status": "unstarted",
        "stop_reason": stop_reason,
        "initial_search": msgspec.to_builtins(ranked.search_audit),
        "error_details": {
            "budget": {
                "admission_estimate_usd": round(admission_estimate_usd, 8),
                "remaining_usd": round(max(0.0, remaining_usd), 8),
            }
        },
        "coordinator": {"status": "not_dispatched"},
        "answer": {
            "answer": "Insufficient evidence.",
            "answer_kind": "insufficient_evidence",
            "evidence_status": "best_effort",
            "cited_fact_ids": [],
        },
        "worker_dispatches": 0,
        "provider_attempts": [],
        "search_events": [],
        "concurrency": "sequential_canary_concurrency_not_exercised",
    }
    return CanaryCase(
        query.qid,
        query.language,
        query.text_sha256,
        "unstarted",
        "Insufficient evidence.",
        1,
        len(ranked.retrieved_docids),
        0,
        0,
        0.0,
        0,
        0,
        stop_reason,
        trace,
        admission_estimate_usd,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/research/luna-baseline-canary.toml"),
    )
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--index-inputs", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--qids", nargs="+", default=list(CANARY_QIDS))
    parser.add_argument("--max-cost-usd", type=float, default=1.00)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        qids = _qids(args.qids)
        if args.max_cost_usd <= 0 or not math.isfinite(args.max_cost_usd):
            raise ValueError("max-cost-usd must be finite and positive")
        if args.preflight:
            _configure_budget_prompts()
            strict_schema_types = _strict_schema_audit()
            print(
                json.dumps(
                    {
                        "schema": CANARY_SCHEMA,
                        "status": "preflight_passed",
                        "qids": list(qids),
                        "native_initial_searches_per_case": 1,
                        "focused_searches_per_worker_cap": WORKER_SEARCH_CAP,
                        "worker_count_cap": MAX_WORKERS,
                        "global_search_cap_per_case": GLOBAL_SEARCH_CAP,
                        "max_cost_usd": args.max_cost_usd,
                        "budget_scope": "shared_aggregate",
                        "case_admission_policy": (
                            "native_search_then_exact_reader_plus_finalization_reserve"
                        ),
                        "case_admission_estimate_usd": None,
                        "finalization_reserve_usd": round(
                            budgeted._finalization_reserve(), 8
                        ),
                        "admission_estimate_requires_native_packet": True,
                        "model": PINNED_MODEL,
                        "prices_usd_per_million": [INPUT_PRICE, OUTPUT_PRICE],
                        "reader_cache_replay_guaranteed": False,
                        "reader_cache_identity": [
                            "model",
                            "max_tokens",
                            "messages",
                            "response_format",
                            "provider_options",
                        ],
                        "provider_calls": 0,
                        "network_calls": 0,
                        "strict_schema_types": strict_schema_types,
                        "concurrency": "sequential_canary_concurrency_not_exercised",
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.queries is None or args.index_inputs is None or args.run_dir is None:
            raise ValueError(
                "live mode requires --queries, --index-inputs, and --run-dir"
            )
        _configure_budget_prompts()
        config = load_research_config(args.config)
        selector = replace(config.queries, language=None, languages=(), qids=qids)
        queries = load_selected_queries(args.queries, selector)
        run_dir = _private_dir(args.run_dir)
        _private_dir(run_dir / "cases")
        store = ArtifactStore.from_env()
        cache = LLMResponseCache(store, namespace=store.namespace)
        from mast_retrieval.research.runner import _openrouter

        runtime = fixed.LocalFullCorpusRuntime(
            index_inputs_path=args.index_inputs, artifact_store=store, device="cuda"
        )
        retriever = SharedRetriever(config, runtime)
        aggregate_budget = CostBudget(args.max_cost_usd)
        cases: list[CanaryCase] = []
        admission_estimates: dict[str, float] = {}
        for query in queries:
            ranked = retriever.search(query)
            _validate_initial_ranked(query, ranked)
            source = _reader_bundle(query, ranked)
            admission_estimate = _case_admission_reserve_usd(source)
            admission_estimates[query.qid] = admission_estimate
            remaining_usd = aggregate_budget.cap_usd - aggregate_budget.spent_usd
            if remaining_usd < admission_estimate:
                case = _unstarted_case(
                    query,
                    ranked=ranked,
                    admission_estimate_usd=admission_estimate,
                    remaining_usd=remaining_usd,
                )
                case.trace["budget"] = {
                    "scope": "shared_aggregate",
                    "admission_status": "unstarted",
                    "admission_estimate_usd": round(admission_estimate, 8),
                    "remaining_before_usd": round(max(0.0, remaining_usd), 8),
                    "actual_usd": 0.0,
                }
                (run_dir / "cases" / f"{query.qid}.json").write_bytes(
                    _json(case.trace) + b"\n"
                )
                cases.append(case)
                continue
            starting_cost = aggregate_budget.spent_usd
            case = run_case(
                query,
                config=config,
                retriever=retriever,
                cache=cache,
                provider_call=_openrouter,
                budget=aggregate_budget,
                run_dir=run_dir,
                ranked=ranked,
            )
            actual = float(case.cost_usd)
            ledger_delta = aggregate_budget.spent_usd - starting_cost
            if (
                not math.isfinite(actual)
                or actual < 0
                or not math.isfinite(ledger_delta)
                or ledger_delta < 0
                or not math.isclose(actual, ledger_delta, rel_tol=1e-8, abs_tol=1e-8)
            ):
                raise ValueError(
                    f"case {query.qid} spend does not match shared budget ledger"
                )
            case = replace(
                case,
                admission_estimate_usd=admission_estimate,
            )
            case.trace["budget"] = {
                "scope": "shared_aggregate",
                "admission_status": "admitted",
                "admission_estimate_usd": round(admission_estimate, 8),
                "remaining_before_usd": round(max(0.0, remaining_usd), 8),
                "actual_usd": round(actual, 8),
            }
            (run_dir / "cases" / f"{query.qid}.json").write_bytes(
                _json(case.trace) + b"\n"
            )
            cases.append(case)
        execution_complete = all(
            case.stop_reason is None and case.answer is not None for case in cases
        )
        summary = {
            "schema": CANARY_SCHEMA,
            "status": (
                "execution_failed"
                if not execution_complete
                else "complete"
                if all(case.evidence_status == "supported" for case in cases)
                else "partial"
            ),
            "qids": [case.qid for case in cases],
            "global_search_cap_per_case": GLOBAL_SEARCH_CAP,
            "searches": sum(case.searches for case in cases),
            "max_cost_usd": args.max_cost_usd,
            "cost_usd": round(aggregate_budget.spent_usd, 8),
            "provider_calls": sum(case.provider_calls for case in cases),
            "runtime": runtime.sanitized_metrics(),
            "model": PINNED_MODEL,
            "concurrency": "sequential_canary_concurrency_not_exercised",
            "budget": {
                "max_cost_usd": args.max_cost_usd,
                "actual_cost_usd": round(aggregate_budget.spent_usd, 8),
                "scope": "shared_aggregate",
                "case_admission_estimates": {
                    qid: round(value, 8) for qid, value in admission_estimates.items()
                },
                "case_actuals": {case.qid: round(case.cost_usd, 8) for case in cases},
                "unstarted_qids": [
                    case.qid for case in cases if case.evidence_status == "unstarted"
                ],
            },
            "cases": [case.summary() for case in cases],
        }
        (run_dir / "summary.json").write_bytes(_json(summary) + b"\n")
        print(json.dumps(summary, sort_keys=True))
        return 0 if execution_complete else 2
    except (OSError, RuntimeError, ValueError) as exc:
        print(
            json.dumps(
                {
                    "schema": CANARY_SCHEMA,
                    "status": "failed",
                    "error": type(exc).__name__,
                }
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
