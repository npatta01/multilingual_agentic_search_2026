"""Host-owned candidate references and shared, evidence-scoped support rules.

Labels are never fuzzy matched. An observation's subject is not necessarily the
candidate established by a grounded inference over that observation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CandidateRegistry:
    pairs: tuple[tuple[str, str], ...]

    @classmethod
    def build(cls, scope: str, values: Any) -> CandidateRegistry:
        labels: set[str] = set()

        def visit(value: Any) -> None:
            if isinstance(value, Mapping):
                for key, item in value.items():
                    if key in {"candidate_handle", "answer_candidate_handle"}:
                        if isinstance(item, str) and item:
                            labels.add(item)
                    elif key == "candidate_handles":
                        labels.update(x for x in item if isinstance(x, str) and x)
                    else:
                        visit(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    visit(item)

        visit(values)
        pairs = tuple(
            (
                "cand_"
                + hashlib.sha256(json.dumps([scope, label]).encode()).hexdigest()[:24],
                label,
            )
            for label in sorted(labels)
        )
        if len({key for key, _ in pairs}) != len(pairs):
            raise ValueError("candidate registry collision")
        return cls(pairs)

    def rows(self) -> list[dict[str, str]]:
        return [{"candidate_id": key, "label": label} for key, label in self.pairs]

    def decode(self, reference: str, *, allow_new: bool = False) -> str:
        known = dict(self.pairs)
        if reference in known:
            return known[reference]
        if reference in known.values():
            return (
                reference  # Exact legacy labels remain replayable; no alias guessing.
            )
        if reference.startswith("cand_") or not allow_new:
            raise ValueError("unknown candidate registry reference")
        return reference

    def decode_payload(self, value: Any, *, allow_new: bool = False) -> Any:
        if isinstance(value, Mapping):
            return {
                key: (
                    self.decode(item, allow_new=allow_new)
                    if key in {"candidate_handle", "answer_candidate_handle"}
                    and isinstance(item, str)
                    else [self.decode(x, allow_new=allow_new) for x in item]
                    if key == "candidate_handles"
                    else self.decode_payload(item, allow_new=allow_new)
                )
                for key, item in value.items()
            }
        if isinstance(value, (tuple, list)):
            return [self.decode_payload(x, allow_new=allow_new) for x in value]
        return value


def eligible_bindings(
    facts: Mapping[str, Mapping[str, Any]],
    assessments: Sequence[Mapping[str, Any]],
) -> dict[str, set[str]]:
    """Shared eligibility for active judgments within one requirement scope.

    Assessment merging/revision precedes this function. Rejections block the
    same target/premise pair, not every unrelated use of the source observation.
    This is structural eligibility; semantic entailment still requires auditing.
    """
    rejected = {
        (d["candidate_handle"], fid)
        for d in assessments
        if d["disposition"] == "reject"
        for fid in d["fact_ids"]
    }
    revised_subjects = {
        (d["candidate_handle"], fid)
        for d in assessments
        if d["disposition"] == "support" and d.get("revises_prior")
        for fid in d["fact_ids"]
        if (d["candidate_handle"], fid) not in rejected
    }
    result: dict[str, set[str]] = {}
    for d in assessments:
        if d["disposition"] != "support":
            continue
        target = d["candidate_handle"]
        for fid in d["fact_ids"]:
            fact = facts.get(fid)
            if fact is None or (target, fid) in rejected:
                continue
            if fact.get("deterministic_rejection"):
                continue
            if (
                fact.get("candidate_disposition") in {"reject", "other", "uncertain"}
                and (fact.get("candidate_handle"), fid) not in revised_subjects
            ):
                continue
            subject = fact.get("candidate_handle")
            if subject and subject != target:
                if (
                    d.get("basis") != "inferred"
                    or not str(d.get("rationale", "")).strip()
                ):
                    continue
            result.setdefault(fid, set()).add(target)
    return result
