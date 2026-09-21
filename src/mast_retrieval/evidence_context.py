"""Typed boundaries between inherited premises and new worker observations."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


def _fact_id_set(values: Iterable[str], field: str) -> frozenset[str]:
    result = frozenset(values)
    if any(not isinstance(value, str) or not value.strip() for value in result):
        raise ValueError(f"{field} must contain non-empty fact IDs")
    return result


@dataclass(frozen=True, slots=True)
class EvidenceContext:
    """The facts a worker may cite, split by provenance.

    ``known_fact_ids`` includes inherited premises and facts recovered by the
    current worker. ``new_fact_ids`` is the subset recovered by this worker;
    packet acceptance and candidate fields use this narrower set so inherited
    premises cannot be counted as newly recovered evidence.
    """

    known_fact_ids: frozenset[str]
    new_fact_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        known = _fact_id_set(self.known_fact_ids, "known_fact_ids")
        new = _fact_id_set(self.new_fact_ids, "new_fact_ids")
        if not new <= known:
            raise ValueError("new_fact_ids must be a subset of known_fact_ids")
        object.__setattr__(self, "known_fact_ids", known)
        object.__setattr__(self, "new_fact_ids", new)

    @classmethod
    def from_ids(
        cls,
        known_fact_ids: Iterable[str],
        new_fact_ids: Iterable[str] | None = None,
    ) -> EvidenceContext:
        known = _fact_id_set(known_fact_ids, "known_fact_ids")
        new = (
            known
            if new_fact_ids is None
            else _fact_id_set(new_fact_ids, "new_fact_ids")
        )
        return cls(known, new)

    @classmethod
    def from_scopes(
        cls,
        allowed_fact_ids: Iterable[str],
        *,
        known_fact_ids: Iterable[str] | None = None,
        new_fact_ids: Iterable[str] | None = None,
    ) -> EvidenceContext:
        """Adapt the legacy allowlist to explicit known/new scopes."""

        allowed = _fact_id_set(allowed_fact_ids, "allowed_fact_ids")
        known = allowed
        if known_fact_ids is not None:
            known = known | _fact_id_set(known_fact_ids, "known_fact_ids")
        new = (
            allowed
            if new_fact_ids is None
            else _fact_id_set(new_fact_ids, "new_fact_ids")
        )
        return cls(known, new)

    def require_known(self, values: Iterable[str], field: str = "fact IDs") -> None:
        unknown = set(values).difference(self.known_fact_ids)
        if unknown:
            raise ValueError(f"{field} cite unknown fact IDs")

    def require_new(self, values: Iterable[str], field: str = "fact IDs") -> None:
        inherited = set(values).difference(self.new_fact_ids)
        if inherited:
            raise ValueError(f"{field} must cite newly recovered fact IDs")


__all__ = ["EvidenceContext"]
