"""Deterministic evidence projection for coordinated final answers.

The research ledger is authoritative and can be much larger than the final
model context. This module creates a fresh view for one final call. It never
mutates the ledger, uses only active ledger judgments for eligibility, and
keeps candidate proof bundles closed over their cited premises. An explicit
byte bound is available for diagnostics; the default retains the complete
view and leaves genuine context enforcement to the provider.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from mast_retrieval.subresearch import canonical_eligible_bindings

PROJECTION_SCHEMA = "final-evidence-v1"
# A byte bound is still available for replay diagnostics and focused tests,
# but production finalization must let the provider's real context window
# decide whether the complete evidence view fits.
DEFAULT_MAX_BYTES: int | None = None

ProposalEvidenceStatus = Literal["supported", "partial", "best_effort"]


@dataclasses.dataclass(frozen=True, slots=True)
class AnswerProposal:
    """Host-owned answer candidate and its closed citation bundle.

    A final model may select ``proposal_id`` but cannot add facts to this
    bundle.  The proposal is deliberately a value object so a checkpoint can
    be replayed against a newer canonical evidence view without trusting
    model-authored candidate or citation identifiers.
    """

    proposal_id: str
    candidate_handle: str
    admissible_fact_ids: tuple[str, ...]
    value_witness_fact_ids: tuple[str, ...]
    identity_premise_fact_ids: tuple[str, ...]
    assumptions: tuple[str, ...]
    evidence_status: ProposalEvidenceStatus

    def __post_init__(self) -> None:
        for field in ("proposal_id", "candidate_handle"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be non-empty text")
            object.__setattr__(self, field, value.strip())
        for field in (
            "admissible_fact_ids",
            "value_witness_fact_ids",
            "identity_premise_fact_ids",
            "assumptions",
        ):
            values = getattr(self, field)
            if not isinstance(values, tuple) or any(
                not isinstance(value, str) or not value.strip() for value in values
            ):
                raise ValueError(f"{field} must contain non-empty text")
            if len(values) != len(set(values)):
                raise ValueError(f"{field} must not contain duplicates")
            object.__setattr__(self, field, tuple(value.strip() for value in values))
        if not self.value_witness_fact_ids:
            raise ValueError("answer proposal requires a value witness")
        if not set(self.value_witness_fact_ids) <= set(self.admissible_fact_ids):
            raise ValueError("value witnesses must be admissible citations")
        if not set(self.identity_premise_fact_ids) <= set(self.admissible_fact_ids):
            raise ValueError("identity premises must be admissible citations")
        if self.evidence_status not in {"supported", "partial", "best_effort"}:
            raise ValueError("answer proposal evidence status is invalid")


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    fields = getattr(value, "__struct_fields__", ())
    if fields:
        return {field: getattr(value, field) for field in fields}
    raise TypeError(f"expected a mapping or record, got {type(value).__name__}")


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {
            key: _jsonable(item) for key, item in dataclasses.asdict(value).items()
        }
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(item) for item in value), key=repr)
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _encode(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _ids(value: Any) -> list[str]:
    if value is None:
        return []
    return sorted({str(item) for item in value if isinstance(item, str) and item})


def _text_tuple(value: Any) -> list[str]:
    if value is None:
        return []
    return list(dict.fromkeys(str(item) for item in value if str(item).strip()))


def _fact_row(value: Any) -> dict[str, Any]:
    """Keep source-facing fact fields and discard claims/bulk provenance."""

    row = _mapping(value)
    fact_id = row.get("fact_id")
    if not isinstance(fact_id, str) or not fact_id:
        raise ValueError("final evidence fact_id must be non-empty")
    result: dict[str, Any] = {"fact_id": fact_id}
    # passage_handle is the accepted-fact name; passage_id is the immutable
    # fact name. Keep both when present for source resolution.
    for key in (
        "claim",
        "requirement_ids",
        "exact_quote",
        "passage_id",
        "passage_handle",
        "source_docid",
        "source_locator",
        "source",
        "subject",
        "candidate_handle",
        "candidate_disposition",
        "relationship_ids",
        "deterministic_rejection",
        "rejection_reason",
        "basis",
        "assumptions",
        "rationale",
        "numeric_interval",
    ):
        if key not in row:
            continue
        item = row[key]
        if key == "assumptions":
            item = _text_tuple(item)
        result[key] = _jsonable(item)
    if "exact_quote" not in result:
        raise ValueError(f"final evidence fact {fact_id} has no exact quote")
    return result


def _public_fact_row(value: Mapping[str, Any]) -> dict[str, Any]:
    """Expose source/provenance fields without leaking canonical internals."""

    return {
        key: item
        for key, item in value.items()
        if key not in {"claim", "requirement_ids", "relationship_ids"}
    }


def _disposition_row(value: Any) -> dict[str, Any]:
    row = _mapping(value)
    result = {
        "candidate_handle": str(row.get("candidate_handle", "")),
        "disposition": str(row.get("disposition", "")),
        "fact_ids": _ids(row.get("fact_ids", ())),
        "relationship_ids": _ids(row.get("relationship_ids", ())),
        "basis": str(row.get("basis", "unspecified")),
        "assumptions": _text_tuple(row.get("assumptions", ())),
        "rationale": str(row.get("rationale", "")),
        "revises_prior": bool(row.get("revises_prior", False)),
    }
    if not result["candidate_handle"]:
        raise ValueError("candidate disposition has no candidate handle")
    if result["disposition"] not in {"support", "reject", "other", "uncertain"}:
        raise ValueError("candidate disposition is invalid")
    return result


def _disposition_key(row: Mapping[str, Any]) -> str:
    return _encode(dict(row)).decode("utf-8")


def _unique_dispositions(values: Sequence[Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in values:
        row = _disposition_row(value)
        key = _disposition_key(row)
        if key in seen:
            continue
        seen.add(key)
        result.append(row)
    return sorted(result, key=_disposition_key)


def _candidate_id(label: str) -> str:
    return "cand_" + hashlib.sha256(label.encode("utf-8")).hexdigest()[:24]


def _registry_rows(
    registry: Sequence[Any] | None, labels: Sequence[str]
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if registry is not None:
        for value in registry:
            row = _mapping(value)
            label = row.get("label")
            candidate_id = row.get("candidate_id")
            if isinstance(label, str) and label and isinstance(candidate_id, str):
                rows.append({"candidate_id": candidate_id, "label": label})
    by_label = {row["label"]: row for row in rows}
    for label in labels:
        by_label.setdefault(
            label, {"candidate_id": _candidate_id(label), "label": label}
        )
    return sorted(
        by_label.values(), key=lambda row: (row["label"], row["candidate_id"])
    )


def _fact_map(
    values: Sequence[Any], accepted: Sequence[Any]
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    result: dict[str, dict[str, Any]] = {}
    original_ids: set[str] = set()
    for value in values:
        row = _fact_row(value)
        fact_id = row["fact_id"]
        if fact_id in result and result[fact_id] != row:
            raise ValueError(f"conflicting final evidence fact {fact_id}")
        result[fact_id] = row
        original_ids.add(fact_id)
    for value in accepted:
        row = _fact_row(value)
        fact_id = row["fact_id"]
        if fact_id in result:
            if result[fact_id] != row:
                raise ValueError(f"conflicting final evidence fact {fact_id}")
            continue
        result[fact_id] = row
    return result, original_ids


def _ledger_rows(values: Sequence[Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for value in values:
        source = _mapping(value)
        dispositions = _unique_dispositions(
            source.get("candidate_dispositions", ())
        )
        assessment_history = [
            _disposition_row(item)
            for item in source.get("assessment_history", ())
        ]
        interpretation_history = [
            _jsonable(_mapping(item))
            for item in source.get("interpretation_history", ())
        ]
        rows.append(
            {
                "requirement_id": str(source.get("requirement_id", "")),
                "need": str(source.get("need", "")),
                "status": str(source.get("status", "missing")),
                "support_fact_ids": _ids(source.get("support_fact_ids", ())),
                "contradictions": _text_tuple(source.get("contradictions", ())),
                "acceptance_condition": str(
                    source.get("acceptance_condition", "")
                ),
                "candidate_rejections": _text_tuple(
                    source.get("candidate_rejections", ())
                ),
                "candidate_dispositions": dispositions,
                "assessment_history": assessment_history,
                "interpretation_history": interpretation_history,
                "_history_counts": {
                    "assessment": len(assessment_history),
                    "interpretation": len(interpretation_history),
                },
            }
        )
    if any(not row["requirement_id"] for row in rows):
        raise ValueError("requirement ledger row has no requirement_id")
    return sorted(rows, key=lambda row: row["requirement_id"])


def _active_eligibility(
    facts: Mapping[str, Mapping[str, Any]], ledger: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, dict[str, set[str]]], dict[str, set[str]]]:
    by_requirement: dict[str, dict[str, set[str]]] = {}
    all_bindings: dict[str, set[str]] = defaultdict(set)
    for row in ledger:
        bindings = canonical_eligible_bindings(facts, row["candidate_dispositions"])
        # A disposition can mention useful premises without asserting that the
        # requirement itself is supported by those premises.  Only the
        # requirement's authoritative support set may advertise a binding.
        bindings = {
            fact_id: candidates
            for fact_id, candidates in bindings.items()
            if fact_id in set(row["support_fact_ids"])
        }
        for fact_id, candidates in bindings.items():
            all_bindings[fact_id].update(candidates)
        by_requirement[row["requirement_id"]] = bindings
    return by_requirement, dict(all_bindings)


def _packet_rows(
    packets: Sequence[Any],
    visible_fact_ids: set[str],
    ledger: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    ledger_contradictions = {
        value for row in ledger for value in row["contradictions"]
    }
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    seen_gaps: set[str] = set()
    seen_contradictions: set[str] = set()
    for value in packets:
        source = _mapping(value)
        row = {
            "assignment_id": str(source.get("assignment_id", "")),
            "status": str(source.get("status", "missing")),
            "accepted_fact_ids": [
                fact_id
                for fact_id in _ids(source.get("accepted_fact_ids", ()))
                if fact_id in visible_fact_ids
            ],
            "candidate_fact_ids": [
                fact_id
                for fact_id in _ids(source.get("candidate_fact_ids", ()))
                if fact_id in visible_fact_ids
            ],
            "contradictions": [
                text
                for text in _text_tuple(source.get("contradictions", ()))
                if text not in ledger_contradictions
            ],
            "remaining_gap": source.get("remaining_gap"),
        }
        row["contradictions"] = [
            text
            for text in row["contradictions"]
            if text not in seen_contradictions
        ]
        seen_contradictions.update(row["contradictions"])
        if not row["remaining_gap"]:
            row["remaining_gap"] = None
        elif row["remaining_gap"] in seen_gaps:
            row["remaining_gap"] = None
        else:
            seen_gaps.add(row["remaining_gap"])
        key = _encode(row).decode("utf-8")
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
    return sorted(rows, key=lambda row: (row["assignment_id"], _encode(row)))


def _candidate_bundles(
    ledger: Sequence[Mapping[str, Any]],
    eligibility: Mapping[str, Mapping[str, set[str]]],
    fact_ids: set[str],
    facts: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    bundles: dict[str, dict[str, Any]] = {}
    all_dispositions: list[dict[str, Any]] = []
    for row in ledger:
        requirement_id = row["requirement_id"]
        for disposition in row["candidate_dispositions"]:
            all_dispositions.append(disposition)
            label = disposition["candidate_handle"]
            item = bundles.setdefault(
                label,
                {
                    "requirements": set(),
                    "eligible_fact_ids": set(),
                    "fact_ids": set(),
                    "premise_ids": set(),
                    "assumptions": set(),
                    "missing_fact_ids": set(),
                },
            )
            requirement_bindings = eligibility.get(requirement_id, {})
            if any(
                label in candidates
                for fact_id, candidates in requirement_bindings.items()
                if fact_id in disposition["fact_ids"]
            ):
                item["requirements"].add(requirement_id)
            item["fact_ids"].update(disposition["fact_ids"])
            item["missing_fact_ids"].update(
                fact_id
                for fact_id in disposition["fact_ids"]
                if fact_id not in fact_ids
            )
            item["assumptions"].update(disposition["assumptions"])
            if disposition["disposition"] == "support":
                item["premise_ids"].update(disposition["fact_ids"])
                item["eligible_fact_ids"].update(
                    fact_id
                    for fact_id in disposition["fact_ids"]
                    if label in requirement_bindings.get(fact_id, set())
                )
    # A candidate's source-scoped rejection/uncertainty observations are part
    # of its proof bundle even when no active judgment copied those fact IDs.
    # Dropping them could turn a conditionally supported candidate into an
    # apparently unconditional one.
    for label, item in bundles.items():
        item["fact_ids"].update(
            fact_id
            for fact_id, fact in facts.items()
            if fact.get("candidate_handle") == label
            and (
                fact.get("candidate_disposition") in {"reject", "uncertain", "other"}
                or fact.get("deterministic_rejection")
                or fact.get("assumptions")
            )
        )
    # Close every candidate bundle over judgments that share a premise. This
    # retains source-subject rejections and revising assessments that make an
    # inferred cross-subject binding eligible; otherwise compaction can remove
    # the revision and invalidate the remaining advertised candidate.
    for item in bundles.values():
        closure = set(item["fact_ids"])
        changed = True
        while changed:
            changed = False
            for disposition in all_dispositions:
                fact_ids_for_judgment = set(disposition["fact_ids"])
                if not closure.intersection(fact_ids_for_judgment):
                    continue
                before = len(closure)
                closure.update(fact_ids_for_judgment)
                item["assumptions"].update(disposition["assumptions"])
                if disposition["disposition"] == "support":
                    item["premise_ids"].update(fact_ids_for_judgment)
                changed |= len(closure) != before
            subjects = {
                facts[fact_id].get("candidate_handle")
                for fact_id in closure
                if fact_id in facts
                and isinstance(facts[fact_id].get("candidate_handle"), str)
                and facts[fact_id].get("candidate_handle")
            }
            source_only = {
                fact_id
                for fact_id, fact in facts.items()
                if fact.get("candidate_handle") in subjects
                and (
                    fact.get("candidate_disposition")
                    in {"reject", "uncertain", "other"}
                    or fact.get("deterministic_rejection")
                    or fact.get("assumptions")
                )
            }
            before = len(closure)
            closure.update(source_only)
            changed |= len(closure) != before
        item["fact_ids"] = closure
        item["missing_fact_ids"].update(
            fact_id for fact_id in closure if fact_id not in fact_ids
        )
    return bundles


def _proposal_reference(
    *,
    candidate_handle: str,
    admissible_fact_ids: Sequence[str],
    value_witness_fact_ids: Sequence[str],
    identity_premise_fact_ids: Sequence[str],
    assumptions: Sequence[str],
    evidence_status: str,
) -> str:
    payload = {
        "candidate_handle": candidate_handle,
        "admissible_fact_ids": list(admissible_fact_ids),
        "value_witness_fact_ids": list(value_witness_fact_ids),
        "identity_premise_fact_ids": list(identity_premise_fact_ids),
        "assumptions": list(assumptions),
        "evidence_status": evidence_status,
    }
    return "proposal_" + hashlib.sha256(_encode(payload)).hexdigest()[:24]


def _compile_proposal_objects(
    *,
    ledger: Sequence[Mapping[str, Any]],
    eligibility: Mapping[str, Mapping[str, set[str]]],
    target_labels: set[str],
    visible_fact_ids: set[str],
    facts: Mapping[str, Mapping[str, Any]],
    target_requirement_id: str,
) -> tuple[AnswerProposal, ...]:
    """Compile answer proposals from explicit answer-target bindings only."""

    proposals: list[AnswerProposal] = []
    for label in sorted(target_labels):
        target_rows = [
            row for row in ledger if row["requirement_id"] == target_requirement_id
        ]
        target_eligible = {
            fact_id
            for row in target_rows
            for fact_id, candidates in eligibility.get(
                target_requirement_id, {}
            ).items()
            if label in candidates and fact_id in visible_fact_ids
        }
        if not target_eligible:
            continue
        target_dispositions = [
            disposition
            for row in target_rows
            for disposition in row["candidate_dispositions"]
            if disposition["candidate_handle"] == label
        ]
        identity_premises = {
            fact_id
            for disposition in target_dispositions
            if disposition["disposition"] == "support"
            for fact_id in disposition["fact_ids"]
            if fact_id in target_eligible
        }
        assumptions = {
            assumption
            for disposition in target_dispositions
            for assumption in disposition["assumptions"]
        }
        assumptions.update(
            assumption
            for fact_id in identity_premises
            for assumption in _text_tuple(facts.get(fact_id, {}).get("assumptions"))
        )
        target_statuses = {row["status"] for row in target_rows}
        target_contradictions = any(row["contradictions"] for row in target_rows)
        evidence_status: ProposalEvidenceStatus = (
            "supported"
            if target_statuses == {"supported"}
            and not assumptions
            and not target_contradictions
            else "partial"
        )
        admissible = tuple(sorted(target_eligible | identity_premises))
        value_witnesses = tuple(sorted(target_eligible))
        identity = tuple(sorted(identity_premises or target_eligible))
        proposal_id = _proposal_reference(
            candidate_handle=label,
            admissible_fact_ids=admissible,
            value_witness_fact_ids=value_witnesses,
            identity_premise_fact_ids=identity,
            assumptions=tuple(sorted(assumptions)),
            evidence_status=evidence_status,
        )
        proposals.append(
            AnswerProposal(
                proposal_id=proposal_id,
                candidate_handle=label,
                admissible_fact_ids=admissible,
                value_witness_fact_ids=value_witnesses,
                identity_premise_fact_ids=identity,
                assumptions=tuple(sorted(assumptions)),
                evidence_status=evidence_status,
            )
        )
    return tuple(proposals)


def compile_answer_proposals(
    *,
    facts: Sequence[Any],
    accepted_facts: Sequence[Any],
    requirement_ledger: Sequence[Any],
    target_requirement_id: str = "answer-target",
) -> tuple[AnswerProposal, ...]:
    """Compile stable proposal bundles from the canonical evidence ledger."""

    fact_map, _original_ids = _fact_map(facts, accepted_facts)
    ledger = _ledger_rows(requirement_ledger)
    eligibility_by_requirement, _all_eligibility = _active_eligibility(
        fact_map, ledger
    )
    bundles = _candidate_bundles(
        ledger, eligibility_by_requirement, set(fact_map), fact_map
    )
    valid_labels = {
        label
        for label, bundle in bundles.items()
        if bundle["eligible_fact_ids"] and not bundle["missing_fact_ids"]
    }
    target_labels = {
        label
        for label, bundle in bundles.items()
        if label in valid_labels and target_requirement_id in bundle["requirements"]
    }
    return _compile_proposal_objects(
        ledger=ledger,
        eligibility=eligibility_by_requirement,
        target_labels=target_labels,
        visible_fact_ids=set(fact_map),
        facts=fact_map,
        target_requirement_id=target_requirement_id,
    )


def _compact_ledger(
    ledger: Sequence[Mapping[str, Any]],
    visible_fact_ids: set[str],
    selected_candidates: set[str],
    eligibility: Mapping[str, Mapping[str, set[str]]],
    related_candidates: set[str] | None = None,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    retained_candidates = selected_candidates | (related_candidates or set())
    for source in ledger:
        requirement_eligibility = eligibility.get(source["requirement_id"], {})
        support = [
            fact_id
            for fact_id in source["support_fact_ids"]
            if fact_id in visible_fact_ids
            and requirement_eligibility.get(fact_id, set()).intersection(
                selected_candidates
            )
        ]
        original_support = source["support_fact_ids"]
        active = [
            disposition
            for disposition in source["candidate_dispositions"]
            if disposition["candidate_handle"] in retained_candidates
            and set(disposition["fact_ids"]) <= visible_fact_ids
        ]
        active = _unique_dispositions(active)
        row = {
            "requirement_id": source["requirement_id"],
            "need": source["need"],
            "status": source["status"],
            "support_fact_ids": support,
            "contradictions": list(source["contradictions"]),
            "acceptance_condition": source["acceptance_condition"],
            "candidate_rejections": list(source["candidate_rejections"])
            if retained_candidates
            and any(
                item["candidate_handle"] in retained_candidates
                for item in source["candidate_dispositions"]
            )
            else [],
            "candidate_dispositions": active,
            "assessment_history": list(source["assessment_history"][-4:]),
            "interpretation_history": list(source["interpretation_history"][-4:]),
            "omitted_support_fact_count": len(
                [
                    fact_id
                    for fact_id in original_support
                    if fact_id not in visible_fact_ids
                ]
            ),
            "omitted_candidate_disposition_count": len(
                source["candidate_dispositions"]
            )
            - len(active),
            "omitted_assessment_history_count": source["_history_counts"][
                "assessment"
            ],
            "omitted_interpretation_history_count": source["_history_counts"][
                "interpretation"
            ] - min(4, source["_history_counts"]["interpretation"]),
        }
        row["omitted_assessment_history_count"] = max(
            0,
            source["_history_counts"]["assessment"]
            - len(row["assessment_history"]),
        )
        omitted_support_count = len(original_support) - len(support)
        if omitted_support_count:
            if support:
                row["status"] = "partial"
            else:
                row["status"] = "contradicted" if row["contradictions"] else "missing"
        elif row["status"] in {"supported", "partial"} and not support:
            row["status"] = "contradicted" if row["contradictions"] else "missing"
        result.append(row)
    return result


def _base_capacity_fallback(
    base: Mapping[str, Any], max_bytes: int, reason: str
) -> dict[str, Any]:
    question = base.get("original_question")
    minimal: dict[str, Any] = {
        "projection_schema": PROJECTION_SCHEMA,
        "original_question": question if isinstance(question, str) else "",
        "validated_original_facts": [],
        "accepted_new_fact_details": [],
        "evidence_packets": [],
        "requirement_evidence_ledger": [],
        "candidate_registry": [],
        "eligible_answer_candidates": [],
        "answer_proposals": [],
        "answer_proposal_ids": [],
        "contextual_facts": [],
        "candidate_omissions": [],
        "omitted_fact_count": 0,
        "omitted_packet_count": 0,
        "capacity_abstention": {"reason": reason},
        "capacity_abstention_reason": reason,
    }
    if len(_encode(minimal)) <= max_bytes:
        return minimal
    # Preserve the native question whenever it fits, even under an unusually
    # small bound that cannot fit the full diagnostic envelope.
    question_only = {
        "projection_schema": PROJECTION_SCHEMA,
        "original_question": minimal["original_question"],
        "capacity_abstention": {"reason": reason},
    }
    if len(_encode(question_only)) <= max_bytes:
        return question_only
    return {
        "projection_schema": PROJECTION_SCHEMA,
        "capacity_abstention": {"reason": reason},
    }


def project_final_evidence(
    *,
    facts: Sequence[Any],
    accepted_facts: Sequence[Any],
    packets: Sequence[Any],
    requirement_ledger: Sequence[Any],
    candidate_registry: Sequence[Any] | None = None,
    base_payload: Mapping[str, Any] | None = None,
    target_requirement_id: str = "answer-target",
    max_bytes: int | None = DEFAULT_MAX_BYTES,
) -> dict[str, Any]:
    """Build a final evidence view without mutating authoritative data.

    ``max_bytes`` is an explicit diagnostic/replay bound.  With the default
    ``None`` every available fact, judgment, and uncertainty annotation is
    retained and provider context validation remains the provider's job.
    """

    if max_bytes is not None and (type(max_bytes) is not int or max_bytes <= 0):
        raise ValueError("max_bytes must be None or a positive integer")
    base = dict(_jsonable(base_payload or {}))
    fact_map, original_ids = _fact_map(facts, accepted_facts)
    ledger = _ledger_rows(requirement_ledger)
    eligibility_by_requirement, all_eligibility = _active_eligibility(
        fact_map, ledger
    )
    labels = sorted(
        {
            disposition["candidate_handle"]
            for row in ledger
            for disposition in row["candidate_dispositions"]
        }
    )
    registry = _registry_rows(candidate_registry, labels)
    bundles = _candidate_bundles(
        ledger, eligibility_by_requirement, set(fact_map), fact_map
    )
    valid_labels = {
        label
        for label, bundle in bundles.items()
        if bundle["eligible_fact_ids"] and not bundle["missing_fact_ids"]
    }
    candidate_labels = {
        label
        for label, bundle in bundles.items()
        if bundle["eligible_fact_ids"] or bundle["missing_fact_ids"]
    }
    target_labels = {
        label
        for label, bundle in bundles.items()
        if label in valid_labels
        if target_requirement_id in bundle["requirements"]
    }
    has_target_requirement = any(
        row["requirement_id"] == target_requirement_id for row in ledger
    )
    # Older single-requirement callers predate the explicit answer-target
    # binding. Keep their candidate projection replayable; once the target
    # requirement exists, only its bindings are answer candidates.
    advertised_labels = target_labels if has_target_requirement else valid_labels
    candidate_order = sorted(
        valid_labels,
        key=lambda label: (
            0 if label in target_labels else 1,
            -len(bundles[label]["requirements"]),
            -len(bundles[label]["eligible_fact_ids"]),
            label,
        ),
    )

    def build(
        selected: set[str],
        visible: set[str],
        omission_rows: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        selected_fact_rows = [
            _public_fact_row(fact_map[fact_id]) for fact_id in visible
        ]
        target_ids = {
            fact_id
            for label in selected
            for fact_id in bundles[label]["eligible_fact_ids"]
            if label in target_labels
        }
        selected_fact_rows.sort(
            key=lambda row: (
                0 if row["fact_id"] in target_ids else 1,
                row["fact_id"],
            )
        )
        original_rows = [
            row for row in selected_fact_rows if row["fact_id"] in original_ids
        ]
        accepted_rows = [
            row for row in selected_fact_rows if row["fact_id"] not in original_ids
        ]
        selected_bundle_fact_ids = {
            fact_id
            for label in selected
            for fact_id in bundles[label]["fact_ids"]
            if fact_id in visible
        }
        known_source_subjects = {
            fact_map[fact_id].get("candidate_handle")
            for fact_id in selected_bundle_fact_ids
            if isinstance(fact_map[fact_id].get("candidate_handle"), str)
            and fact_map[fact_id].get("candidate_handle").strip()
        }
        related_candidates = {
            disposition["candidate_handle"]
            for row in ledger
            for disposition in row["candidate_dispositions"]
            if set(disposition["fact_ids"]) & selected_bundle_fact_ids
        }
        related_candidates.update(known_source_subjects)
        compact_ledger = _compact_ledger(
            ledger,
            visible,
            selected,
            eligibility_by_requirement,
            related_candidates=related_candidates,
        )
        compact_packets = [
            row
            for row in _packet_rows(packets, visible, ledger)
            if row["remaining_gap"] or row["contradictions"]
        ]
        projected_registry = [
            row
            for row in registry
            if row["label"] in selected | related_candidates
        ]
        proposals = _compile_proposal_objects(
            ledger=ledger,
            eligibility=eligibility_by_requirement,
            target_labels=target_labels & selected,
            visible_fact_ids=visible,
            facts=fact_map,
            target_requirement_id=target_requirement_id,
        )
        proposal_admissible = {
            fact_id
            for proposal in proposals
            for fact_id in proposal.admissible_fact_ids
        }
        contextual_facts: list[dict[str, Any]] = []
        for fact_id in sorted(visible):
            fact = _public_fact_row(fact_map[fact_id])
            citable = fact_id in proposal_admissible
            if citable:
                exclusion_reason = None
            elif fact.get("candidate_handle") in target_labels:
                exclusion_reason = (
                    "fact is not an eligible answer-target witness or premise"
                )
            else:
                exclusion_reason = (
                    "candidate is bound to an ancillary requirement, not answer-target"
                )
            fact.update(
                {
                    "citable": citable,
                    "exclusion_reason": exclusion_reason,
                }
            )
            contextual_facts.append(fact)
        eligible_candidates: list[dict[str, Any]] = []
        registry_by_label = {row["label"]: row for row in registry}
        for label in candidate_order:
            if label not in selected or label not in advertised_labels:
                continue
            candidate_eligibility = (
                eligibility_by_requirement.get(target_requirement_id, {})
                if has_target_requirement
                else all_eligibility
            )
            ids = sorted(
                fact_id
                for fact_id, candidates in candidate_eligibility.items()
                if label in candidates and fact_id in visible
            )
            if ids:
                registry_row = registry_by_label[label]
                eligible_candidates.append(
                    {
                        "candidate_id": registry_row["candidate_id"],
                        "label": label,
                        "fact_ids": ids,
                    }
                )
        output = dict(base)
        output.update(
            {
                "projection_schema": PROJECTION_SCHEMA,
                "validated_original_facts": original_rows,
                "accepted_new_fact_details": accepted_rows,
                "evidence_packets": compact_packets,
                "requirement_evidence_ledger": compact_ledger,
                "candidate_registry": projected_registry,
                "eligible_answer_candidates": eligible_candidates,
                "answer_proposals": [
                    _jsonable(dataclasses.asdict(proposal)) for proposal in proposals
                ],
                "answer_proposal_ids": [proposal.proposal_id for proposal in proposals],
                "contextual_facts": contextual_facts,
                "omitted_fact_count": len(fact_map) - len(visible),
                "omitted_packet_count": max(0, len(packets) - len(compact_packets)),
                "candidate_omissions": [dict(row) for row in omission_rows],
                "capacity_abstention": None,
                "capacity_abstention_reason": None,
            }
        )
        return output

    # Add complete candidate bundles in priority order. Every support premise
    # of one selected candidate is added together.
    selected: set[str] = set()
    visible: set[str] = set()
    omissions: list[dict[str, Any]] = []
    for label in sorted(candidate_labels - valid_labels):
        bundle = bundles[label]
        omissions.append(
            {
                "candidate_handle": label,
                "omitted_fact_count": len(bundle["fact_ids"]),
                "omitted_premise_count": len(bundle["premise_ids"]),
                "reason": "candidate proof bundle has an unavailable premise",
            }
        )

    # The uncapped path deliberately skips all byte-driven candidate and fact
    # selection.  Keep the full authoritative view available to the model;
    # the provider can reject a request that exceeds its genuine context
    # window, while this layer must not invent a smaller approximation.
    if max_bytes is None:
        return build(set(labels), set(fact_map), omissions)

    for label in candidate_order:
        bundle = bundles[label]
        proposed_selected = selected | {label}
        proposed_visible = visible | set(bundle["fact_ids"])
        trial = build(proposed_selected, proposed_visible, omissions)
        if len(_encode(trial)) <= max_bytes:
            selected = proposed_selected
            visible = proposed_visible
            continue
        omission = {
            "candidate_handle": label,
            "omitted_fact_count": len(bundle["fact_ids"]),
            "omitted_premise_count": len(bundle["premise_ids"]),
            "reason": "candidate proof bundle did not fit bounded final evidence",
        }
        if label in target_labels:
            omission.update(
                {
                    "omitted_fact_ids": sorted(bundle["fact_ids"]),
                    "omitted_premise_ids": sorted(bundle["premise_ids"]),
                    "omitted_assumptions": sorted(bundle["assumptions"]),
                }
            )
        omissions.append(omission)

    # Unbound/rejection observations are optional. They never create an
    # eligible candidate and may be dropped independently.
    optional = sorted(
        set(fact_map) - visible,
        key=lambda fact_id: (
            0
            if fact_map[fact_id].get("candidate_disposition")
            in {"reject", "uncertain"}
            or fact_map[fact_id].get("deterministic_rejection")
            else 1,
            fact_id,
        ),
    )
    for fact_id in optional:
        trial = build(selected, visible | {fact_id}, omissions)
        if len(_encode(trial)) <= max_bytes:
            visible.add(fact_id)

    output = build(selected, visible, omissions)
    if candidate_labels and not (candidate_labels & selected):
        reason = (
            "no complete answer candidate proof bundle fit the bounded final evidence"
        )
        output["capacity_abstention"] = {"reason": reason}
        output["capacity_abstention_reason"] = reason
        output["eligible_answer_candidates"] = []

    # Omission diagnostics are part of the bound. If they made a previously
    # viable view too large, reselect optional observations and lower-ranked
    # candidates before falling back to typed capacity abstention.
    if len(_encode(output)) > max_bytes:
        required_visible = {
            fact_id
            for label in selected
            for fact_id in bundles[label]["fact_ids"]
            if fact_id in fact_map
        }
        visible = set(required_visible)
        output = build(selected, visible, omissions)
    if len(_encode(output)) > max_bytes:
        for label in reversed(
            [candidate for candidate in candidate_order if candidate in selected]
        ):
            if label in target_labels:
                continue
            selected.remove(label)
            bundle = bundles[label]
            omissions.append(
                {
                    "candidate_handle": label,
                    "omitted_fact_count": len(bundle["fact_ids"]),
                    "omitted_premise_count": len(bundle["premise_ids"]),
                    "reason": (
                        "candidate proof bundle omitted to preserve bounded capacity"
                    ),
                }
            )
            visible = {
                fact_id
                for candidate in selected
                for fact_id in bundles[candidate]["fact_ids"]
                if fact_id in fact_map
            }
            output = build(selected, visible, omissions)
            if len(_encode(output)) <= max_bytes:
                break

    if candidate_labels and not selected:
        reason = (
            "no complete answer candidate proof bundle fit the bounded final evidence"
        )
        output["capacity_abstention"] = {"reason": reason}
        output["capacity_abstention_reason"] = reason
        output["eligible_answer_candidates"] = []

    if len(_encode(output)) <= max_bytes:
        return output

    reason = "native question and required final evidence exceed bounded capacity"
    return _base_capacity_fallback(base, max_bytes, reason)


__all__ = [
    "AnswerProposal",
    "DEFAULT_MAX_BYTES",
    "PROJECTION_SCHEMA",
    "ProposalEvidenceStatus",
    "compile_answer_proposals",
    "project_final_evidence",
]
