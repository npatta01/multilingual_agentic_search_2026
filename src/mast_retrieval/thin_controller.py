"""Pure contracts for the thin multi-agent research controller.

The controller's round-zero boundary keeps the native query immutable and
passes source passages only to the reader.  Everything retained after that
boundary is a compact, quote-backed report.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class CaseIdentity:
    qid: str
    language: str
    question: str
    question_sha256: str

    def __post_init__(self) -> None:
        expected = hashlib.sha256(self.question.encode("utf-8")).hexdigest()
        if self.question_sha256 != expected:
            raise ValueError("question_sha256 does not match question")

    @classmethod
    def from_text(cls, *, qid: str, language: str, question: str) -> CaseIdentity:
        return cls(
            qid=qid.strip(),
            language=language.strip(),
            question=question,
            question_sha256=hashlib.sha256(question.encode("utf-8")).hexdigest(),
        )


@dataclass(frozen=True, slots=True)
class ControllerLimits:
    max_total_searches: int = 40
    max_workers_per_wave: int = 3


@dataclass(frozen=True, slots=True)
class SourcePassage:
    document_id: str
    passage_id: str
    text: str


@dataclass(frozen=True, slots=True)
class SearchEvent:
    qid: str
    case_question_sha256: str
    search_query_sha256: str
    query: str
    worker_id: str
    wave_index: int
    original_query: bool


@dataclass(frozen=True, slots=True)
class SearchResult:
    event: SearchEvent
    passages: tuple[SourcePassage, ...]


@dataclass(frozen=True, slots=True)
class QuoteRecord:
    quote_id: str
    document_id: str
    passage_id: str
    exact_quote: str
    observation: str
    uncertainty: str = ""


@dataclass(frozen=True, slots=True)
class InitialReport:
    qid: str
    case_question_sha256: str
    quotes: tuple[QuoteRecord, ...]
    summary: str


class SearchBackend(Protocol):
    def search(self, case: CaseIdentity, event: SearchEvent) -> SearchResult: ...


class ReaderBackend(Protocol):
    def read_initial(
        self, case: CaseIdentity, result: SearchResult
    ) -> InitialReport: ...

    def read_document(
        self,
        case_identity: tuple[str, str],
        result: SearchResult,
        focused_question: str,
    ) -> tuple[QuoteRecord, ...]: ...


class ThinResearchController:
    """Execute and validate the immutable native round-zero boundary."""

    def __init__(self, *, search: SearchBackend, reader: ReaderBackend) -> None:
        self.search = search
        self.reader = reader

    def run_initial(self, case: CaseIdentity) -> InitialReport:
        event = SearchEvent(
            qid=case.qid,
            case_question_sha256=case.question_sha256,
            search_query_sha256=_sha256(case.question),
            query=case.question,
            worker_id="round-zero",
            wave_index=0,
            original_query=True,
        )
        result = self.search.search(case, event)
        _validate_search_result(case, event, result)

        report = self.reader.read_initial(case, result)
        _validate_initial_report(case, result, report)
        return report


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _validate_search_result(
    case: CaseIdentity, expected_event: SearchEvent, result: SearchResult
) -> None:
    if not isinstance(result, SearchResult):
        raise ValueError("search backend returned an invalid result")
    if result.event != expected_event:
        raise ValueError("search result identity does not match case and query")

    seen_passages: set[tuple[str, str]] = set()
    for passage in result.passages:
        if not isinstance(passage, SourcePassage):
            raise ValueError("search result contains an invalid source passage")
        if not _valid_identifier(passage.document_id) or not _valid_identifier(
            passage.passage_id
        ):
            raise ValueError("search result contains an invalid source passage ID")
        key = (passage.document_id, passage.passage_id)
        if key in seen_passages:
            raise ValueError("search result contains duplicate source passages")
        seen_passages.add(key)


def _validate_initial_report(
    case: CaseIdentity, result: SearchResult, report: InitialReport
) -> None:
    if not isinstance(report, InitialReport):
        raise ValueError("reader returned an invalid initial report")
    if report.qid != case.qid or report.case_question_sha256 != case.question_sha256:
        raise ValueError("initial report case identity does not match case")

    passages = {
        (passage.document_id, passage.passage_id): passage
        for passage in result.passages
    }
    seen_quote_ids: set[str] = set()
    for quote in report.quotes:
        if not isinstance(quote, QuoteRecord):
            raise ValueError("initial report contains an invalid quote")
        if not _valid_identifier(quote.quote_id):
            raise ValueError("initial report contains an invalid quote ID")
        if quote.quote_id in seen_quote_ids:
            raise ValueError("initial report contains duplicate quote IDs")
        seen_quote_ids.add(quote.quote_id)
        passage = passages.get((quote.document_id, quote.passage_id))
        if passage is None:
            raise ValueError("quote refers to an unknown source passage")
        if not quote.exact_quote or quote.exact_quote not in passage.text:
            raise ValueError("quote is not contained in its source passage")


def _valid_identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


__all__ = [
    "CaseIdentity",
    "ControllerLimits",
    "InitialReport",
    "QuoteRecord",
    "ReaderBackend",
    "SearchBackend",
    "SearchEvent",
    "SearchResult",
    "SourcePassage",
    "ThinResearchController",
]
