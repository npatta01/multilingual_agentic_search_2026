"""Deterministic contracts for bounded subresearcher orchestration.

LLMs own semantic choices such as assignments, queries, evidence meaning, and
answer wording.  These records and validators own only provenance, accounting,
grounding, and loop-safety invariants.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence, Set
from dataclasses import asdict, dataclass
from typing import Any, Literal

from .candidate_context import eligible_bindings
from .evidence_context import EvidenceContext

AssignmentAction = Literal["search", "return"]
EvidenceStatus = Literal["supported", "partial", "best_effort"]
AnswerKind = Literal["answer", "tentative_answer", "insufficient_evidence"]
NeedStatus = Literal["supported", "partial", "missing", "contradicted"]
CandidateDispositionKind = Literal["support", "reject", "other", "uncertain"]
CandidateDispositionBasis = Literal["direct", "inferred", "unspecified"]

_NEED_STATUSES = {"supported", "partial", "missing", "contradicted"}
_EVIDENCE_STATUSES = {"supported", "partial", "best_effort"}
_STATUS_ONLY_CONTRADICTION = "Unresolved contradiction (details unavailable)."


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


_WHOLE_NUMBER_TOKEN = re.compile(r"\d+", re.UNICODE)


def _literal_whole_number_witness(value: float, text: object) -> bool:
    """Accept only a literal whole-number witness in source/native text.

    This deliberately supports a small set of decimal digit scripts and does
    not parse signs, grouping, decimals, units, or number words. Unsupported
    forms remain unverified rather than becoming deterministic judgments.
    """

    if not isinstance(text, str) or not text.strip():
        return False
    if not math.isfinite(float(value)) or not float(value).is_integer():
        return False
    target = int(value)
    for match in _WHOLE_NUMBER_TOKEN.finditer(text):
        start, end = match.span()
        before = text[start - 1] if start else ""
        after = text[end] if end < len(text) else ""
        if before in "+-":
            continue
        if before in ".,_" and start >= 2 and text[start - 2].isdigit():
            continue
        if after in ".,_" and end + 1 < len(text) and text[end + 1].isdigit():
            continue
        if before.isspace() and start >= 2 and text[start - 2].isdigit():
            continue
        if after.isspace() and end + 1 < len(text) and text[end + 1].isdigit():
            continue
        token = match.group()
        try:
            normalized = "".join(str(unicodedata.digit(char)) for char in token)
        except (TypeError, ValueError):
            continue
        if int(normalized) == target:
            return True
    return False


@dataclass(frozen=True, slots=True)
class CandidateDisposition:
    """A candidate-scoped judgment over source-linked observations.

    Facts remain observations.  This record is the separate, revisable
    judgment that says how those observations relate to one lightweight
    candidate handle.  ``relationship_ids`` names explicit joins or
    constraints; a shared name alone is never a relationship.
    """

    candidate_handle: str
    disposition: CandidateDispositionKind
    fact_ids: tuple[str, ...] = ()
    relationship_ids: tuple[str, ...] = ()
    basis: CandidateDispositionBasis = "unspecified"
    assumptions: tuple[str, ...] = ()
    rationale: str = ""
    revises_prior: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "candidate_handle",
            _require_text(self.candidate_handle, "candidate handle"),
        )
        if self.disposition not in {"support", "reject", "other", "uncertain"}:
            raise ValueError("candidate disposition is invalid")
        object.__setattr__(
            self,
            "fact_ids",
            _require_text_tuple(self.fact_ids, "candidate fact IDs"),
        )
        object.__setattr__(
            self,
            "relationship_ids",
            _require_text_tuple(self.relationship_ids, "candidate relationship IDs"),
        )
        if self.basis not in {"direct", "inferred", "unspecified"}:
            raise ValueError("candidate disposition basis is invalid")
        object.__setattr__(
            self,
            "assumptions",
            _require_text_tuple(self.assumptions, "candidate assumptions"),
        )
        if not isinstance(self.rationale, str):
            raise ValueError("candidate rationale must be text")
        object.__setattr__(self, "rationale", self.rationale.strip())
        if type(self.revises_prior) is not bool:
            raise ValueError("candidate revision flag is invalid")
        if self.basis == "inferred" and not self.rationale:
            raise ValueError("inferred candidate disposition requires rationale")
        if self.assumptions and not self.rationale:
            raise ValueError("candidate assumptions require rationale")
        if self.basis == "direct" and self.assumptions:
            raise ValueError("direct candidate disposition cannot have assumptions")
        if self.revises_prior and (not self.rationale or not self.fact_ids):
            raise ValueError(
                "candidate disposition revision requires rationale and fact provenance"
            )


@dataclass(frozen=True, slots=True)
class RequirementInterpretationRevision:
    """Audited replacement for an inferred requirement interpretation."""

    revision_id: str
    old_need: str
    old_acceptance_condition: str
    new_need: str
    new_acceptance_condition: str
    reason: str
    native_excerpt: str
    fact_ids: tuple[str, ...] = ()
    preserved_native_constraint_ids: tuple[str, ...] = ()
    prior_candidate_rejections: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in (
            "revision_id",
            "old_need",
            "old_acceptance_condition",
            "new_need",
            "new_acceptance_condition",
            "reason",
            "native_excerpt",
        ):
            object.__setattr__(self, field, _require_text(getattr(self, field), field))
        object.__setattr__(
            self,
            "fact_ids",
            _require_text_tuple(self.fact_ids, "interpretation fact IDs"),
        )
        object.__setattr__(
            self,
            "preserved_native_constraint_ids",
            _require_text_tuple(
                self.preserved_native_constraint_ids,
                "preserved native constraint IDs",
            ),
        )
        object.__setattr__(
            self,
            "prior_candidate_rejections",
            _require_text_tuple(
                self.prior_candidate_rejections,
                "prior candidate rejections",
            ),
        )


@dataclass(frozen=True, slots=True)
class NumericInterval:
    """Typed numeric interval metadata linked to one source fact."""

    subject: str
    predicate: str
    lower: float
    upper: float
    unit: str
    source_fact_id: str
    value: float | None = None
    constraint_id: str | None = None

    def __post_init__(self) -> None:
        for field in ("subject", "predicate", "unit", "source_fact_id"):
            object.__setattr__(self, field, _require_text(getattr(self, field), field))
        for field in ("lower", "upper"):
            value = getattr(self, field)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"numeric interval {field} must be finite")
            object.__setattr__(self, field, float(value))
        if self.lower > self.upper:
            raise ValueError("numeric interval lower exceeds upper")
        if self.value is not None:
            if (
                isinstance(self.value, bool)
                or not isinstance(self.value, (int, float))
                or not math.isfinite(float(self.value))
            ):
                raise ValueError("numeric interval value must be finite")
            object.__setattr__(self, "value", float(self.value))
        if self.constraint_id is not None:
            object.__setattr__(
                self,
                "constraint_id",
                _require_text(self.constraint_id, "constraint ID"),
            )


@dataclass(frozen=True, slots=True)
class NumericIntervalConflict:
    """A typed conflict between two source-linked numeric observations."""

    fact_id_a: str
    fact_id_b: str
    subject: str
    predicate: str
    description: str


@dataclass(frozen=True, slots=True)
class NativeNumericConstraint:
    """A typed numeric bound anchored to an exact native-question excerpt."""

    constraint_id: str
    native_excerpt: str
    subject: str
    predicate: str
    lower: float
    upper: float
    unit: str
    candidate_handle: str | None = None

    def __post_init__(self) -> None:
        for field in (
            "constraint_id",
            "native_excerpt",
            "subject",
            "predicate",
            "unit",
        ):
            object.__setattr__(self, field, _require_text(getattr(self, field), field))
        for field in ("lower", "upper"):
            value = getattr(self, field)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"native constraint {field} must be finite")
            object.__setattr__(self, field, float(value))
        if self.lower > self.upper:
            raise ValueError("native constraint lower exceeds upper")
        if self.candidate_handle is not None:
            object.__setattr__(
                self,
                "candidate_handle",
                _require_text(self.candidate_handle, "native candidate handle"),
            )


@dataclass(frozen=True, slots=True)
class NumericConstraintViolation:
    fact_id: str
    constraint_id: str
    subject: str
    predicate: str
    description: str


def numeric_constraint_violations(
    facts: Sequence[Mapping[str, Any]],
    constraints: Sequence[NativeNumericConstraint],
) -> tuple[NumericConstraintViolation, ...]:
    """Classify out-of-range typed observations as candidate failures.

    The native constraint must already be anchored to the exact question by a
    caller.  This function performs no prose parsing and emits a candidate
    violation, never a source-source contradiction.
    """

    result: list[NumericConstraintViolation] = []
    for row in facts:
        if not isinstance(row, Mapping):
            raise ValueError("numeric fact must be an object")
        fact_id = _require_text(row.get("fact_id"), "numeric fact ID")
        claim = _typed_numeric_claim(row, fact_id=fact_id)
        if claim is None or claim.value is None:
            continue
        if not _literal_whole_number_witness(
            claim.value, row.get("exact_quote", row.get("claim", ""))
        ):
            continue
        for constraint in constraints:
            if (claim.predicate, claim.unit) != (
                constraint.predicate,
                constraint.unit,
            ):
                continue
            if not all(
                _literal_whole_number_witness(bound, constraint.native_excerpt)
                for bound in (constraint.lower, constraint.upper)
            ):
                continue
            # A constraint ID is an explicit extraction/reflection binding. It
            # allows the native wording to use a generic subject (for example,
            # "the institution") while the source observation names the
            # concrete candidate. Without that binding, require the typed
            # subject to match exactly.
            if claim.constraint_id != constraint.constraint_id and (
                claim.constraint_id is not None or claim.subject != constraint.subject
            ):
                continue
            candidate_handle = row.get("candidate_handle")
            if (
                constraint.candidate_handle is not None
                and candidate_handle != constraint.candidate_handle
            ):
                continue
            if constraint.lower <= claim.value <= constraint.upper:
                continue
            result.append(
                NumericConstraintViolation(
                    fact_id=fact_id,
                    constraint_id=constraint.constraint_id,
                    subject=claim.subject,
                    predicate=claim.predicate,
                    description=(
                        f"Typed observation for {claim.subject}/{claim.predicate} "
                        f"falls outside native constraint {constraint.constraint_id}."
                    ),
                )
            )
    return tuple(result)


def _typed_numeric_interval(value: object, *, fact_id: str) -> NumericInterval | None:
    if isinstance(value, NumericInterval):
        if value.source_fact_id != fact_id:
            raise ValueError("numeric interval source fact mismatch")
        return value
    if not isinstance(value, Mapping):
        return None
    required = ("subject", "predicate", "lower", "upper", "unit")
    if any(key not in value for key in required):
        raise ValueError("numeric interval metadata is incomplete")
    source_fact_id = value.get("source_fact_id", fact_id)
    interval_value = value.get("value")
    return NumericInterval(
        subject=value["subject"],
        predicate=value["predicate"],
        lower=value["lower"],
        upper=value["upper"],
        unit=value["unit"],
        source_fact_id=source_fact_id,
        value=interval_value,
        constraint_id=value.get("constraint_id"),
    )


def _typed_numeric_claim(value: object, *, fact_id: str) -> NumericInterval | None:
    """Read typed numeric metadata; never infer numbers from claim text."""

    interval = value.get("numeric_interval") if isinstance(value, Mapping) else None
    if interval is not None:
        parsed = _typed_numeric_interval(interval, fact_id=fact_id)
        if parsed is None:
            raise ValueError("numeric interval metadata is invalid")
        return parsed
    if not isinstance(value, Mapping) or "numeric_value" not in value:
        return None
    required = ("numeric_subject", "numeric_predicate", "numeric_unit")
    if any(key not in value for key in required):
        raise ValueError("numeric claim metadata is incomplete")
    numeric_value = value["numeric_value"]
    return NumericInterval(
        subject=value["numeric_subject"],
        predicate=value["numeric_predicate"],
        lower=numeric_value,
        upper=numeric_value,
        unit=value["numeric_unit"],
        source_fact_id=value.get("source_fact_id", fact_id),
        value=numeric_value,
        constraint_id=value.get("numeric_constraint_id"),
    )


def numeric_interval_conflicts(
    facts: Sequence[Mapping[str, Any]],
) -> tuple[NumericIntervalConflict, ...]:
    """Find typed interval conflicts for the same subject and predicate.

    This deliberately consumes structured metadata only.  A number appearing
    in prose is not parsed or compared, and observations for different
    subjects or predicates are never joined.
    """

    typed: list[tuple[str, NumericInterval, Mapping[str, Any]]] = []
    for row in facts:
        if not isinstance(row, Mapping):
            raise ValueError("numeric fact must be an object")
        fact_id = _require_text(row.get("fact_id"), "numeric fact ID")
        claim = _typed_numeric_claim(row, fact_id=fact_id)
        if claim is not None:
            typed.append((fact_id, claim, row))
    conflicts: list[NumericIntervalConflict] = []
    for index, (fact_id_a, first, first_row) in enumerate(typed):
        for fact_id_b, second, second_row in typed[index + 1 :]:
            if (first.subject, first.predicate, first.unit) != (
                second.subject,
                second.predicate,
                second.unit,
            ):
                continue
            first_text = first_row.get("exact_quote", first_row.get("claim", ""))
            second_text = second_row.get("exact_quote", second_row.get("claim", ""))
            if first.value is not None and not _literal_whole_number_witness(
                first.value, first_text
            ):
                continue
            if second.value is not None and not _literal_whole_number_witness(
                second.value, second_text
            ):
                continue
            first_value_outside = first.value is not None and not (
                second.lower <= first.value <= second.upper
            )
            second_value_outside = second.value is not None and not (
                first.lower <= second.value <= first.upper
            )
            intervals_disjoint = (
                first.upper < second.lower or second.upper < first.lower
            )
            if not (first_value_outside or second_value_outside or intervals_disjoint):
                continue
            conflicts.append(
                NumericIntervalConflict(
                    fact_id_a=fact_id_a,
                    fact_id_b=fact_id_b,
                    subject=first.subject,
                    predicate=first.predicate,
                    description=(
                        f"Typed values for {first.subject}/{first.predicate} "
                        "are incompatible."
                    ),
                )
            )
    return tuple(conflicts)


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
    max_subresearchers: int = 8
    max_consecutive_zero_yield_subresearchers: int = 2

    def __post_init__(self) -> None:
        for field in (
            "max_searches",
            "max_documents",
            "max_subresearchers",
            "max_consecutive_zero_yield_subresearchers",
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
            _require_text_tuple(self.new_support_fact_ids, "new support fact IDs"),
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
    candidate_dispositions: tuple[CandidateDisposition, ...] = ()
    candidate_fact_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RequirementEvidence:
    """Orchestrator-owned evidence state for one question requirement."""

    requirement_id: str
    need: str
    status: NeedStatus = "missing"
    support_fact_ids: tuple[str, ...] = ()
    contradictions: tuple[str, ...] = ()
    assignment_ids: tuple[str, ...] = ()
    acceptance_condition: str = ""
    candidate_rejections: tuple[str, ...] = ()
    candidate_dispositions: tuple[CandidateDisposition, ...] = ()
    interpretation_history: tuple[RequirementInterpretationRevision, ...] = ()
    assessment_history: tuple[CandidateDisposition, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "requirement_id",
            _require_text(self.requirement_id, "requirement_id"),
        )
        object.__setattr__(self, "need", _require_text(self.need, "need"))
        if not isinstance(self.acceptance_condition, str):
            raise ValueError("acceptance_condition must be text")
        object.__setattr__(
            self, "acceptance_condition", self.acceptance_condition.strip()
        )
        if self.status not in _NEED_STATUSES:
            raise ValueError("requirement status is invalid")
        for field in (
            "support_fact_ids",
            "contradictions",
            "assignment_ids",
            "candidate_rejections",
        ):
            object.__setattr__(
                self,
                field,
                _require_text_tuple(getattr(self, field), field),
            )
        if not isinstance(self.candidate_dispositions, tuple) or any(
            not isinstance(item, CandidateDisposition)
            for item in self.candidate_dispositions
        ):
            raise ValueError("candidate_dispositions are invalid")
        if not isinstance(self.interpretation_history, tuple) or any(
            not isinstance(item, RequirementInterpretationRevision)
            for item in self.interpretation_history
        ):
            raise ValueError("interpretation_history is invalid")
        if not isinstance(self.assessment_history, tuple) or any(
            not isinstance(item, CandidateDisposition)
            for item in self.assessment_history
        ):
            raise ValueError("assessment_history is invalid")
        if self.status == "contradicted" and not self.contradictions:
            # Keep an underspecified contradiction visible to callers that
            # carry only the existing contradiction tuple between rounds.
            object.__setattr__(
                self,
                "contradictions",
                (_STATUS_ONLY_CONTRADICTION,),
            )
        if self.status == "supported" and not self.support_fact_ids:
            raise ValueError("supported requirement requires a support fact")


def has_validated_contradiction(contradictions: Sequence[str]) -> bool:
    """Return whether contradictions contain evidence beyond the status marker."""

    return any(
        isinstance(value, str)
        and value.strip()
        and value != _STATUS_ONLY_CONTRADICTION
        for value in contradictions
    )


@dataclass(frozen=True, slots=True)
class EvidenceStateTransition:
    """One host-owned, canonical transition of requirement evidence."""

    requirement: RequirementEvidence
    withheld_support_fact_ids: tuple[str, ...] = ()
    displaced_assessments: tuple[CandidateDisposition, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.requirement, RequirementEvidence):
            raise ValueError("transition requirement is invalid")
        object.__setattr__(
            self,
            "withheld_support_fact_ids",
            _require_text_tuple(
                self.withheld_support_fact_ids, "withheld support fact IDs"
            ),
        )
        if not isinstance(self.displaced_assessments, tuple) or any(
            not isinstance(item, CandidateDisposition)
            for item in self.displaced_assessments
        ):
            raise ValueError("displaced assessments are invalid")


@dataclass(frozen=True, slots=True)
class ResearchAnswer:
    answer: str
    evidence_status: EvidenceStatus
    cited_fact_ids: tuple[str, ...]
    unresolved: tuple[str, ...]
    usage: ResearchUsage
    answer_kind: AnswerKind = "answer"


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
                latest.contradiction_found,
                latest.new_strategy_proposed,
            )
        ):
            return "search"
    return "return"


def reached_zero_yield_stop(
    packets: Sequence[EvidencePacket],
    *,
    limits: GlobalResearchLimits,
) -> bool:
    """Stop after consecutive workers recover no facts or relevant documents."""

    count = limits.max_consecutive_zero_yield_subresearchers
    if len(packets) < count:
        return False
    return all(
        not packet.accepted_fact_ids
        and not any(document.relevant for document in packet.documents)
        for packet in packets[-count:]
    )


def merge_candidate_assessments(
    current: Sequence[CandidateDisposition],
    incoming: Sequence[CandidateDisposition],
) -> tuple[tuple[CandidateDisposition, ...], tuple[CandidateDisposition, ...]]:
    """Merge candidate judgments while auditing explicit replacements.

    Ordinary judgments are append-only and deduplicated.  A judgment marked
    ``revises_prior`` replaces active judgments for its own candidate, while
    displaced rows remain available to the caller for audit and conflict
    protection.
    """

    active: list[CandidateDisposition] = []
    for row in current:
        if not isinstance(row, CandidateDisposition):
            raise ValueError("candidate assessments are invalid")
        if row not in active:
            active.append(row)
    displaced: list[CandidateDisposition] = []
    for row in incoming:
        if not isinstance(row, CandidateDisposition):
            raise ValueError("candidate assessments are invalid")
        if row in active:
            continue
        if row.revises_prior:
            prior = [
                value
                for value in active
                if value.candidate_handle == row.candidate_handle
            ]
            for value in prior:
                # A candidate reassessment cannot silently clear a prior
                # rejection.  Requirement correction owns that reset and can
                # clear the active ledger deliberately.
                if value.disposition != "reject" and value not in displaced:
                    displaced.append(value)
            active = [
                value
                for value in active
                if (
                    value.candidate_handle != row.candidate_handle
                    or value.disposition == "reject"
                )
            ]
        if row not in active:
            active.append(row)
    return tuple(active), tuple(displaced)


def unresolved_assumptions(
    dispositions: Sequence[CandidateDisposition],
    support_fact_ids: Sequence[str],
    candidate_handle: str | None = None,
) -> tuple[str, ...]:
    """Return unresolved premises attached to supporting overlapping rows."""

    support_ids = set(support_fact_ids)
    if candidate_handle is not None:
        candidate_handle = _require_text(candidate_handle, "candidate handle")
    result: list[str] = []
    for row in dispositions:
        if not isinstance(row, CandidateDisposition):
            raise ValueError("candidate assessments are invalid")
        if row.disposition != "support":
            continue
        if candidate_handle is not None and row.candidate_handle != candidate_handle:
            continue
        if not support_ids.intersection(row.fact_ids):
            continue
        for assumption in row.assumptions:
            if assumption not in result:
                result.append(assumption)
    return tuple(result)


def _canonical_eligible_fact_ids(
    canonical_facts: Mapping[str, Mapping[str, Any]],
    assessments: Sequence[CandidateDisposition],
) -> set[str]:
    """Return eligible IDs only for complete host-owned fact records.

    ``eligible_bindings`` intentionally accepts compact mappings because it is
    also used by prompt and audit helpers.  The requirement reducer is the
    authoritative state boundary, so it refuses ID-only rows before accepting
    a binding.  In particular, a missing candidate disposition is meaningful
    only when the canonical row carries the field explicitly as ``None``.
    """

    return set(canonical_eligible_bindings(canonical_facts, assessments))


def canonical_eligible_bindings(
    canonical_facts: Mapping[str, Mapping[str, Any]],
    assessments: Sequence[CandidateDisposition],
) -> dict[str, set[str]]:
    """Return eligible bindings only for complete canonical fact records.

    This is the public eligibility gate shared by the requirement reducer and
    final evidence projection.  Compact prompt rows may still be displayed as
    context, but they cannot create a supported binding without every field
    owned by the canonical fact contract.
    """

    required_fields = {
        "fact_id",
        "claim",
        "exact_quote",
        "passage_id",
        "requirement_ids",
        "candidate_handle",
        "candidate_disposition",
        "relationship_ids",
        "deterministic_rejection",
        "basis",
        "assumptions",
        "rationale",
    }
    fact_rows: dict[str, Mapping[str, Any]] = {}
    for key, row in canonical_facts.items():
        if not isinstance(key, str) or not key.strip() or not isinstance(row, Mapping):
            continue
        if row.get("fact_id") != key or not required_fields <= set(row):
            continue
        fact_rows[key] = row
    normalized = [
        asdict(disposition)
        if isinstance(disposition, CandidateDisposition)
        else dict(disposition)
        for disposition in assessments
    ]
    return eligible_bindings(fact_rows, normalized)


def reduce_requirement_evidence(
    current: RequirementEvidence,
    *,
    canonical_facts: Mapping[str, Mapping[str, Any]],
    proposed_dispositions: Sequence[CandidateDisposition],
    proposed_support_fact_ids: Sequence[str],
    proposed_status: NeedStatus,
    contradictions: Sequence[str] = (),
    assignment_id: str | None = None,
    candidate_rejections: Sequence[str] = (),
) -> EvidenceStateTransition:
    """Merge judgments and derive support from one complete canonical fact map."""

    if not isinstance(current, RequirementEvidence):
        raise ValueError("current requirement evidence is invalid")
    if not isinstance(canonical_facts, Mapping):
        raise ValueError("canonical facts must be a mapping")
    if proposed_status not in _NEED_STATUSES:
        raise ValueError("proposed requirement status is invalid")
    if assignment_id is not None:
        assignment_id = _require_text(assignment_id, "assignment_id")
    proposed_support = _require_text_tuple(
        proposed_support_fact_ids, "proposed support fact IDs"
    )
    proposed_conflicts = _require_text_tuple(contradictions, "contradictions")
    proposed_rejections = _require_text_tuple(
        candidate_rejections, "candidate rejections"
    )

    active, displaced = merge_candidate_assessments(
        current.candidate_dispositions,
        proposed_dispositions,
    )
    eligible = _canonical_eligible_fact_ids(canonical_facts, active)
    support = tuple(
        fact_id
        for fact_id in dict.fromkeys((*current.support_fact_ids, *proposed_support))
        if fact_id in eligible
    )
    withheld = tuple(
        fact_id for fact_id in proposed_support if fact_id not in set(support)
    )

    merged_contradictions = tuple(
        dict.fromkeys((*current.contradictions, *proposed_conflicts))
    )
    if (
        proposed_status == "contradicted"
        and not proposed_conflicts
        and not current.contradictions
    ):
        merged_contradictions = tuple(
            dict.fromkeys((*merged_contradictions, _STATUS_ONLY_CONTRADICTION))
        )
    merged_assignments = current.assignment_ids
    if assignment_id is not None:
        merged_assignments = tuple(
            dict.fromkeys((*merged_assignments, assignment_id))
        )
    merged_rejections = tuple(
        dict.fromkeys((*current.candidate_rejections, *proposed_rejections))
    )
    assessment_history = tuple(
        dict.fromkeys((*current.assessment_history, *displaced))
    )

    status = current.status
    if proposed_status in {"supported", "partial"}:
        if current.status != "supported":
            status = "partial"
    elif proposed_status == "contradicted":
        status = "partial" if support else "contradicted"
    elif status == "missing":
        status = "missing"

    if not support and status in {"supported", "partial"}:
        status = "contradicted" if merged_contradictions else "missing"
    if merged_contradictions and status == "supported":
        status = "partial"
    if status == "supported" and unresolved_assumptions(active, support):
        status = "partial"

    requirement = RequirementEvidence(
        requirement_id=current.requirement_id,
        need=current.need,
        status=status,
        support_fact_ids=support,
        contradictions=merged_contradictions,
        assignment_ids=merged_assignments,
        acceptance_condition=current.acceptance_condition,
        candidate_rejections=merged_rejections,
        candidate_dispositions=active,
        interpretation_history=current.interpretation_history,
        assessment_history=assessment_history,
    )
    return EvidenceStateTransition(
        requirement=requirement,
        withheld_support_fact_ids=withheld,
        displaced_assessments=displaced,
    )


def merge_requirement_evidence(
    current: RequirementEvidence,
    *,
    assignment_id: str,
    packet: EvidencePacket,
    canonical_facts: Mapping[str, Mapping[str, Any]],
) -> RequirementEvidence:
    """Merge one atomic worker packet without erasing prior support."""

    assignment_id = _require_text(assignment_id, "assignment_id")
    if packet.assignment_id != assignment_id:
        raise ValueError("packet assignment does not match ledger update")
    accepted_fact_ids = (
        packet.accepted_fact_ids
        if packet.status in {"supported", "partial"}
        else ()
    )
    transition = reduce_requirement_evidence(
        current,
        canonical_facts=canonical_facts,
        proposed_dispositions=packet.candidate_dispositions,
        proposed_support_fact_ids=accepted_fact_ids,
        proposed_status=packet.status,
        contradictions=packet.contradictions,
        assignment_id=assignment_id,
        candidate_rejections=packet.candidate_rejections,
    )
    return transition.requirement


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
        source_locator=_require_text(value.get("source_locator"), "source_locator"),
        relevant=relevant,
        reason=_require_text(value.get("reason"), "document reason"),
    )


def _parse_candidate_disposition(value: object) -> CandidateDisposition:
    if not isinstance(value, Mapping):
        raise ValueError("candidate disposition must be an object")
    return CandidateDisposition(
        candidate_handle=value.get("candidate_handle"),
        disposition=value.get("disposition"),
        fact_ids=tuple(value.get("fact_ids", ())),
        relationship_ids=tuple(value.get("relationship_ids", ())),
        basis=value.get("basis", "unspecified"),
        assumptions=tuple(value.get("assumptions", ())),
        rationale=value.get("rationale", ""),
        revises_prior=value.get("revises_prior", False),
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
    known_fact_ids: Set[str] | None = None,
    new_fact_ids: Set[str] | None = None,
) -> EvidencePacket:
    """Validate a compact worker return without accepting raw source text."""

    context = EvidenceContext.from_scopes(
        allowed_fact_ids,
        known_fact_ids=known_fact_ids,
        new_fact_ids=new_fact_ids,
    )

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

    accepted = _require_text_tuple(value.get("accepted_fact_ids"), "accepted_fact_ids")
    unknown = set(accepted).difference(context.new_fact_ids)
    if unknown:
        raise ValueError("evidence packet cites an unknown fact ID")

    candidate_updates = _require_text_tuple(
        value.get("candidate_updates"), "candidate_updates"
    )
    candidate_rejections = _require_text_tuple(
        value.get("candidate_rejections"), "candidate_rejections"
    )
    candidate_fact_ids = _require_text_tuple(
        value.get("candidate_fact_ids", ()), "candidate_fact_ids"
    )
    if not set(candidate_fact_ids) <= context.new_fact_ids:
        raise ValueError("candidate fact IDs must be known observations")
    dispositions_raw = value.get("candidate_dispositions", ())
    if not isinstance(dispositions_raw, (list, tuple)):
        raise ValueError("candidate_dispositions must be a sequence")
    candidate_dispositions = tuple(
        _parse_candidate_disposition(item) for item in dispositions_raw
    )
    disposition_fact_ids = {
        fact_id
        for disposition in candidate_dispositions
        for fact_id in disposition.fact_ids
    }
    if not disposition_fact_ids <= context.known_fact_ids:
        raise ValueError("candidate disposition cites an unknown fact ID")
    if candidate_fact_ids and not (
        set(accepted).intersection(candidate_fact_ids) <= disposition_fact_ids
    ):
        raise ValueError(
            "accepted candidate facts must have an explicit candidate disposition"
        )
    contradictions = _require_text_tuple(value.get("contradictions"), "contradictions")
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
        candidate_dispositions=candidate_dispositions,
        candidate_fact_ids=candidate_fact_ids,
    )


def validate_research_answer(
    value: Mapping[str, Any],
    *,
    allowed_fact_ids: Set[str],
) -> ResearchAnswer:
    """Validate the mandatory answer and its honest evidence indicator."""

    raw_answer_kind = value.get("answer_kind")
    evidence_status = value.get("evidence_status")
    if evidence_status not in _EVIDENCE_STATUSES:
        raise ValueError("evidence_status is invalid")
    cited = _require_text_tuple(value.get("cited_fact_ids"), "cited_fact_ids")
    unresolved = _require_text_tuple(value.get("unresolved"), "unresolved")
    if raw_answer_kind is None:
        # Preserve the legacy typed boundary for internal callers that have
        # not yet added the field; public payloads and canary summaries still
        # require an explicit answer_kind.  The inferred kind follows the
        # same evidence contract and never upgrades partial/best-effort data.
        answer_kind = (
            "answer"
            if evidence_status == "supported"
            else "tentative_answer"
            if evidence_status == "partial" and cited
            else "insufficient_evidence"
        )
    else:
        answer_kind = raw_answer_kind
    if raw_answer_kind is None and (
        value.get("answer") is None or not str(value.get("answer", "")).strip()
    ):
        raise ValueError("answer is required when answer_kind is omitted")
    if answer_kind not in {
        "answer",
        "tentative_answer",
        "insufficient_evidence",
    }:
        raise ValueError("answer_kind is invalid")
    raw_answer = value.get("answer", "")
    if answer_kind == "insufficient_evidence" and (
        raw_answer is None or not str(raw_answer).strip()
    ):
        answer = "Insufficient evidence."
    else:
        answer = _require_text(raw_answer, "answer")
    unknown = set(cited).difference(allowed_fact_ids)
    if unknown:
        raise ValueError("answer cites an unknown fact ID")
    if answer_kind == "insufficient_evidence":
        if cited:
            raise ValueError("insufficient evidence cannot carry citations")
    elif answer_kind == "answer":
        if evidence_status != "supported":
            raise ValueError("answer requires fully supported evidence")
        if not cited:
            raise ValueError("answer requires a citation")
        if unresolved:
            raise ValueError("supported answer cannot retain unresolved evidence")
    else:
        if evidence_status != "partial":
            raise ValueError("tentative answer requires partial evidence")
        if not cited:
            raise ValueError("tentative answer requires a citation")
        if not unresolved:
            raise ValueError(
                "tentative answer requires a conditional identity or assumption"
            )
    if answer_kind == "insufficient_evidence":
        if evidence_status in {"partial", "best_effort"} and not unresolved:
            raise ValueError(
                f"{evidence_status} abstention requires unresolved evidence"
            )
    elif evidence_status == "best_effort":
        raise ValueError("best-effort evidence can only produce insufficient evidence")
    usage = _parse_usage(value.get("usage"))
    return ResearchAnswer(
        answer=answer,
        evidence_status=evidence_status,
        cited_fact_ids=cited,
        unresolved=unresolved,
        usage=usage,
        answer_kind=answer_kind,
    )


__all__ = [
    "AssignmentAction",
    "AnswerKind",
    "AssignmentState",
    "CandidateDisposition",
    "CandidateDispositionBasis",
    "CandidateDispositionKind",
    "DocumentReview",
    "EvidenceStateTransition",
    "EvidencePacket",
    "EvidenceContext",
    "EvidenceStatus",
    "GlobalResearchLimits",
    "NativeNumericConstraint",
    "NeedStatus",
    "NumericInterval",
    "NumericIntervalConflict",
    "NumericConstraintViolation",
    "QueryAttempt",
    "ResearchAnswer",
    "ResearchUsage",
    "RequirementEvidence",
    "RequirementInterpretationRevision",
    "SearchOutcome",
    "SubresearcherLimits",
    "classify_requirement_evidence",
    "canonical_eligible_bindings",
    "has_validated_contradiction",
    "merge_candidate_assessments",
    "merge_requirement_evidence",
    "numeric_constraint_violations",
    "numeric_interval_conflicts",
    "next_assignment_action",
    "reached_zero_yield_stop",
    "reduce_requirement_evidence",
    "unresolved_assumptions",
    "validate_evidence_packet",
    "validate_research_answer",
]
