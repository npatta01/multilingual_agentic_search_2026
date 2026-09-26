"""Small public contracts for the isolated document reader."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

DocumentReadStatus = Literal[
    "no_relevant_evidence",
    "complete",
    "partial",
    "failed",
]


@dataclass(frozen=True, slots=True)
class ReaderExcerpt:
    """One exact excerpt resolved against the private source document."""

    text: str
    start_char: int
    end_char: int

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("reader excerpt text must be non-empty")
        if self.start_char < 0 or self.end_char <= self.start_char:
            raise ValueError("reader excerpt character range is invalid")
        if self.end_char - self.start_char != len(self.text):
            raise ValueError("reader excerpt range does not match its text")


@dataclass(frozen=True, slots=True)
class ReaderFinding:
    """A source-close statement and every exact excerpt supporting it."""

    statement: str
    excerpts: tuple[ReaderExcerpt, ...]
    uncertainty: str | None = None

    def __post_init__(self) -> None:
        if not self.statement.strip():
            raise ValueError("reader finding statement must be non-empty")
        if not self.excerpts:
            raise ValueError("reader finding must have exact supporting excerpts")


@dataclass(frozen=True, slots=True)
class ReadCoverage:
    """Which source ranges the selector actually inspected."""

    is_partial: bool = False
    covered_ranges: tuple[tuple[int, int], ...] = ()
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.is_partial and not self.covered_ranges:
            raise ValueError("partial reader coverage must include ranges")
        if not self.is_partial and self.reason is not None:
            raise ValueError("complete reader coverage cannot have a reason")


@dataclass(frozen=True, slots=True)
class DocumentReadResult:
    """Validated output visible to a focused researcher."""

    document_id: str
    status: DocumentReadStatus
    findings: tuple[ReaderFinding, ...] = ()
    coverage: ReadCoverage = field(default_factory=ReadCoverage)
    rejected_excerpt_count: int = 0
    failure_category: str | None = None
    failure_message: str | None = None
    cache_hit: bool = False
    provider_calls: int = 0

    def __post_init__(self) -> None:
        if not self.document_id.strip():
            raise ValueError("document ID must be non-empty")
        if self.rejected_excerpt_count < 0:
            raise ValueError("rejected excerpt count cannot be negative")
        if self.provider_calls < 0:
            raise ValueError("provider call count cannot be negative")
        if self.status == "failed" and not self.failure_category:
            raise ValueError("failed document read must include a category")
        if self.status != "failed" and self.failure_category is not None:
            raise ValueError("successful document read cannot include a failure")

    def model_visible_payload(self) -> dict[str, object]:
        """Return only compact findings; never include the source document."""

        return {
            "document_id": self.document_id,
            "status": self.status,
            "findings": [
                {
                    "statement": finding.statement,
                    "uncertainty": finding.uncertainty,
                    "excerpts": [
                        {
                            "text": excerpt.text,
                            "start_char": excerpt.start_char,
                            "end_char": excerpt.end_char,
                        }
                        for excerpt in finding.excerpts
                    ],
                }
                for finding in self.findings
            ],
            "coverage": {
                "is_partial": self.coverage.is_partial,
                "covered_ranges": self.coverage.covered_ranges,
                "reason": self.coverage.reason,
            },
            "rejected_excerpt_count": self.rejected_excerpt_count,
            "failure_category": self.failure_category,
        }


__all__ = [
    "DocumentReadResult",
    "DocumentReadStatus",
    "ReadCoverage",
    "ReaderExcerpt",
    "ReaderFinding",
]
