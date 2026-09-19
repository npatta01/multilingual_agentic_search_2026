"""Pure contracts for the thin multi-agent research controller.

The controller's round-zero boundary keeps the native query immutable and
passes source passages only to the reader.  Everything retained after that
boundary is a compact, quote-backed report.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Literal, Protocol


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
    max_searches_per_assignment: int = 3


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


@dataclass(frozen=True, slots=True)
class ResearchAssignment:
    assignment_id: str
    wave_index: int
    objective: str
    context_quotes: tuple[QuoteRecord, ...]


@dataclass(frozen=True, slots=True)
class ResearchReport:
    qid: str
    case_question_sha256: str
    assignment_id: str
    wave_index: int
    quotes: tuple[QuoteRecord, ...]
    candidates: tuple[str, ...]
    contradictions: tuple[str, ...]
    assumptions: tuple[str, ...]
    uncertainty: tuple[str, ...]
    queries_tried: tuple[str, ...]
    document_ids: tuple[str, ...]
    remaining_gap: str
    searches_used: int


@dataclass(frozen=True, slots=True)
class LeadDecision:
    action: Literal["research", "finalize"]
    assignments: tuple[ResearchAssignment, ...]
    unresolved_gaps: tuple[str, ...]

    @classmethod
    def research(
        cls,
        *,
        assignments: tuple[ResearchAssignment, ...],
        unresolved_gaps: tuple[str, ...],
    ) -> LeadDecision:
        return cls("research", tuple(assignments), tuple(unresolved_gaps))

    @classmethod
    def finalize(cls, *, unresolved_gaps: tuple[str, ...]) -> LeadDecision:
        return cls("finalize", (), tuple(unresolved_gaps))


@dataclass(frozen=True, slots=True)
class FinalAnswer:
    answer: str
    citation_ids: tuple[str, ...]
    uncertainty: str


@dataclass(frozen=True, slots=True)
class ThinRun:
    qid: str
    question_sha256: str
    initial_report: InitialReport
    reports: tuple[ResearchReport, ...]
    answer: FinalAnswer
    stop_reason: str
    searches: int
    waves: int


def sanitized_run_record(run: ThinRun) -> dict[str, object]:
    """Project a completed run into metadata safe for committed experiment logs.

    The projection deliberately retains only stable identities, counts, and
    stop metadata.  Source text, report prose, queries, and final answer text
    stay in the private run artifacts.
    """

    initial_quote_ids = [quote.quote_id for quote in run.initial_report.quotes]
    initial_document_ids = {
        quote.document_id for quote in run.initial_report.quotes
    }
    report_quote_ids = [
        quote.quote_id for report in run.reports for quote in report.quotes
    ]
    report_document_ids = {
        document_id for report in run.reports for document_id in report.document_ids
    }
    return {
        "schema": "mast-thin-controller-run-v1",
        "qid": run.qid,
        "question_sha256": run.question_sha256,
        "assignment_ids": [report.assignment_id for report in run.reports],
        "quote_ids": initial_quote_ids + report_quote_ids,
        "document_ids": sorted(initial_document_ids | report_document_ids),
        "searches": run.searches,
        "waves": run.waves,
        "stop_reason": run.stop_reason,
        "answer_citation_ids": list(run.answer.citation_ids),
    }


class ExpectedResearchInterruption(RuntimeError):
    """A typed provider interruption that permits best-effort finalization."""


class _SearchAllowanceExhausted(RuntimeError):
    """A worker used its host-reserved local search allowance."""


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


class ResearcherBackend(Protocol):
    def research(
        self,
        case_identity: tuple[str, str],
        assignment: ResearchAssignment,
        tools: WorkerTools,
    ) -> ResearchReport: ...


class LeadBackend(Protocol):
    def decide(
        self,
        case: CaseIdentity,
        initial: InitialReport,
        reports: tuple[ResearchReport, ...],
        remaining_searches: int,
    ) -> LeadDecision: ...


class FinalizerBackend(Protocol):
    def finalize(
        self,
        case: CaseIdentity,
        initial: InitialReport,
        reports: tuple[ResearchReport, ...],
        stop_reason: str,
    ) -> FinalAnswer: ...


class WorkerTools:
    """Host-owned search and read tools for one isolated assignment."""

    def __init__(
        self,
        *,
        search: SearchBackend,
        reader: ReaderBackend,
        case: CaseIdentity,
        assignment: ResearchAssignment,
        max_searches: int,
        source_registry: dict[tuple[str, str], SourcePassage],
        seen_query_keys: set[str],
    ) -> None:
        self._search_backend = search
        self._reader_backend = reader
        self._case = case
        self._assignment = assignment
        self._max_searches = max_searches
        self._source_registry = source_registry
        self._seen_query_keys = seen_query_keys
        self._results: list[SearchResult] = []
        self._queries: list[str] = []
        self._document_ids: list[str] = []
        self._quotes: list[QuoteRecord] = []

    @property
    def queries_tried(self) -> tuple[str, ...]:
        return tuple(self._queries)

    @property
    def document_ids(self) -> tuple[str, ...]:
        return tuple(self._document_ids)

    @property
    def quotes(self) -> tuple[QuoteRecord, ...]:
        return tuple(self._quotes)

    @property
    def searches_used(self) -> int:
        return len(self._queries)

    def search(self, query: str, purpose: str) -> SearchResult:
        del purpose
        if self.searches_used >= self._max_searches:
            raise _SearchAllowanceExhausted("assignment search allowance exhausted")
        query_key = _normalized_query_key(query)
        if query_key in self._seen_query_keys:
            raise ValueError("repeated search query")
        # Record every backend attempt before calling out.  A failed attempt
        # consumes the local/global allowance, but commits no dedup key,
        # result, or source-registry state so a researcher may retry it.
        self._queries.append(query)
        event = SearchEvent(
            qid=self._case.qid,
            case_question_sha256=self._case.question_sha256,
            search_query_sha256=_sha256(query),
            query=query,
            worker_id=self._assignment.assignment_id,
            wave_index=self._assignment.wave_index,
            original_query=False,
        )
        result = self._search_backend.search(self._case, event)
        _validate_search_result(self._case, event, result)
        staged_sources: dict[tuple[str, str], SourcePassage] = {}
        staged_document_ids: list[str] = []
        for passage in result.passages:
            source_key = (passage.document_id, passage.passage_id)
            staged_sources[source_key] = passage
            existing = self._source_registry.get(source_key)
            if existing is not None and existing != passage:
                raise ValueError("conflicting source passage for source ID")
            if (
                passage.document_id not in self._document_ids
                and passage.document_id not in staged_document_ids
            ):
                staged_document_ids.append(passage.document_id)
        self._source_registry.update(staged_sources)
        self._seen_query_keys.add(query_key)
        self._document_ids.extend(staged_document_ids)
        self._results.append(result)
        return result

    def read(
        self, result: SearchResult, focused_question: str
    ) -> tuple[QuoteRecord, ...]:
        if result not in self._results:
            raise ValueError("worker read requested an unknown search result")
        quotes = self._reader_backend.read_document(
            (self._case.qid, self._case.question_sha256),
            result,
            focused_question,
        )
        _validate_quotes_against_passages(result.passages, quotes)
        self._quotes.extend(quotes)
        return quotes


class ThinResearchController:
    """Execute the native search, delegated waves, and terminal finalization."""

    def __init__(
        self,
        *,
        search: SearchBackend,
        reader: ReaderBackend,
        lead: LeadBackend | None = None,
        researcher: ResearcherBackend | None = None,
        finalizer: FinalizerBackend | None = None,
        limits: ControllerLimits | None = None,
        researchers_per_wave: int = 3,
    ) -> None:
        self.search = search
        self.reader = reader
        self.lead = lead
        self.researcher = researcher
        self.finalizer = finalizer
        self.limits = limits or ControllerLimits()
        self.researchers_per_wave = researchers_per_wave
        self._source_registry: dict[tuple[str, str], SourcePassage] = {}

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
        self._source_registry = {
            (passage.document_id, passage.passage_id): passage
            for passage in result.passages
        }
        return report

    def run(self, case: CaseIdentity) -> ThinRun:
        if self.lead is None or self.researcher is None or self.finalizer is None:
            raise ValueError("run requires lead, researcher, and finalizer backends")
        if self.limits.max_total_searches < 1:
            raise ValueError("max_total_searches must be at least one")
        if self.researchers_per_wave <= 0:
            raise ValueError("researchers_per_wave must be positive")
        if self.limits.max_workers_per_wave <= 0:
            raise ValueError("max_workers_per_wave must be positive")
        if self.limits.max_searches_per_assignment <= 0:
            raise ValueError("max_searches_per_assignment must be positive")

        initial = self.run_initial(case)
        reports: list[ResearchReport] = []
        searches = 1
        waves = 0
        stop_reason: str | None = None
        seen_assignment_ids: set[str] = set()
        seen_quote_ids = {quote.quote_id for quote in initial.quotes}
        seen_report_quote_ids = set(seen_quote_ids)
        seen_query_keys = {_normalized_query_key(case.question)}

        while stop_reason is None:
            if searches >= self.limits.max_total_searches:
                stop_reason = "max_total_searches"
                break

            decision = self.lead.decide(
                case,
                initial,
                tuple(reports),
                self.limits.max_total_searches - searches,
            )
            if not isinstance(decision, LeadDecision):
                raise ValueError("lead returned an invalid decision")
            if decision.action == "finalize":
                stop_reason = "lead_finalized"
                break
            if decision.action != "research":
                raise ValueError("lead returned an invalid action")
            if not decision.assignments:
                raise ValueError("research decision must include an assignment")

            wave_index = waves + 1
            assignments: list[ResearchAssignment] = []
            for assignment in decision.assignments:
                if not isinstance(assignment, ResearchAssignment):
                    raise ValueError("lead returned an invalid assignment")
                if not _valid_identifier(assignment.assignment_id):
                    raise ValueError("assignment ID must be nonblank")
                if not _valid_identifier(assignment.objective):
                    raise ValueError("assignment objective must be nonblank")
                assignment_id = assignment.assignment_id.strip()
                objective = assignment.objective.strip()
                if assignment_id in seen_assignment_ids:
                    raise ValueError("assignment ID must be globally unique")
                seen_assignment_ids.add(assignment_id)
                assignments.append(
                    replace(
                        assignment,
                        assignment_id=assignment_id,
                        objective=objective,
                        wave_index=wave_index,
                    )
                )

            wave_started = False
            for assignment in tuple(assignments)[
                : min(self.researchers_per_wave, self.limits.max_workers_per_wave)
            ]:
                remaining = self.limits.max_total_searches - searches
                if remaining <= 0:
                    stop_reason = "max_total_searches"
                    break
                wave_started = True
                tools = WorkerTools(
                    search=self.search,
                    reader=self.reader,
                    case=case,
                    assignment=assignment,
                    max_searches=min(
                        self.limits.max_searches_per_assignment, remaining
                    ),
                    source_registry=self._source_registry,
                    seen_query_keys=seen_query_keys,
                )
                try:
                    report = self.researcher.research(
                        (case.qid, case.question_sha256), assignment, tools
                    )
                except _SearchAllowanceExhausted:
                    searches += tools.searches_used
                    stop_reason = "research_exhausted"
                    break
                except ExpectedResearchInterruption:
                    searches += tools.searches_used
                    stop_reason = "research_interrupted"
                    break

                searches += tools.searches_used
                if not isinstance(report, ResearchReport):
                    raise ValueError("researcher returned an invalid report")
                _validate_case_binding(
                    case,
                    report.qid,
                    report.case_question_sha256,
                    "research report",
                )
                _validate_report_quotes(
                    report.quotes,
                    self._source_registry,
                    seen_report_quote_ids,
                    "research report",
                )
                report = replace(
                    report,
                    quotes=tools.quotes,
                    queries_tried=tools.queries_tried,
                    document_ids=tools.document_ids,
                    searches_used=tools.searches_used,
                )
                _validate_research_report(
                    case,
                    assignment,
                    report,
                    self._source_registry,
                    seen_quote_ids,
                )
                reports.append(report)
                if tools.searches_used == 0:
                    stop_reason = "research_exhausted"
                    break

            if wave_started:
                waves += 1
            if stop_reason is not None:
                break
            if searches >= self.limits.max_total_searches:
                stop_reason = "max_total_searches"

        answer = self.finalizer.finalize(
            case, initial, tuple(reports), stop_reason or "lead_finalized"
        )
        if not isinstance(answer, FinalAnswer):
            raise ValueError("finalizer returned an invalid answer")
        return ThinRun(
            qid=case.qid,
            question_sha256=case.question_sha256,
            initial_report=initial,
            reports=tuple(reports),
            answer=answer,
            stop_reason=stop_reason or "lead_finalized",
            searches=searches,
            waves=waves,
        )


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalized_query_key(value: str) -> str:
    """Return a Unicode-preserving key for run-scoped query deduplication."""

    return " ".join(value.split()).casefold()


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
    _validate_case_binding(
        case, report.qid, report.case_question_sha256, "initial report"
    )

    passages = {
        (passage.document_id, passage.passage_id): passage
        for passage in result.passages
    }
    _validate_report_quotes(
        report.quotes,
        passages,
        set(),
        "initial report",
    )


def _validate_case_binding(
    case: CaseIdentity,
    qid: str,
    question_sha256: str,
    report_label: str,
) -> None:
    if qid != case.qid or question_sha256 != case.question_sha256:
        raise ValueError(f"{report_label} case identity does not match case")


def _validate_report_quotes(
    quotes: tuple[QuoteRecord, ...],
    source_registry: dict[tuple[str, str], SourcePassage],
    seen_quote_ids: set[str],
    report_label: str,
) -> None:
    local_quote_ids: set[str] = set()
    for quote in quotes:
        if not isinstance(quote, QuoteRecord):
            raise ValueError(f"{report_label} contains an invalid quote")
        if not _valid_identifier(quote.quote_id):
            raise ValueError(f"{report_label} contains an invalid quote ID")
        if quote.quote_id in seen_quote_ids or quote.quote_id in local_quote_ids:
            raise ValueError(f"{report_label} contains duplicate quote ID")
        local_quote_ids.add(quote.quote_id)
        passage = source_registry.get((quote.document_id, quote.passage_id))
        if passage is None:
            raise ValueError("quote refers to an unknown source passage")
        if not quote.exact_quote or quote.exact_quote not in passage.text:
            raise ValueError("quote is not contained in its source passage")
    seen_quote_ids.update(local_quote_ids)


def _validate_quotes_against_passages(
    passages: tuple[SourcePassage, ...], quotes: tuple[QuoteRecord, ...]
) -> None:
    source_by_id = {
        (passage.document_id, passage.passage_id): passage for passage in passages
    }
    for quote in quotes:
        if not isinstance(quote, QuoteRecord):
            raise ValueError("reader returned an invalid quote")
        passage = source_by_id.get((quote.document_id, quote.passage_id))
        if passage is None:
            raise ValueError("quote refers to an unknown source passage")
        if not quote.exact_quote or quote.exact_quote not in passage.text:
            raise ValueError("quote is not contained in its source passage")


def _validate_research_report(
    case: CaseIdentity,
    assignment: ResearchAssignment,
    report: ResearchReport,
    source_registry: dict[tuple[str, str], SourcePassage],
    seen_quote_ids: set[str],
) -> None:
    _validate_case_binding(
        case, report.qid, report.case_question_sha256, "research report"
    )
    if report.assignment_id != assignment.assignment_id:
        raise ValueError("research report assignment does not match assignment")
    if report.wave_index != assignment.wave_index:
        raise ValueError("research report wave does not match assignment")
    if report.searches_used < 0:
        raise ValueError("research report has an invalid search count")
    _validate_report_quotes(
        report.quotes,
        source_registry,
        seen_quote_ids,
        "research report",
    )


def _valid_identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


__all__ = [
    "CaseIdentity",
    "ControllerLimits",
    "ExpectedResearchInterruption",
    "FinalAnswer",
    "InitialReport",
    "LeadBackend",
    "LeadDecision",
    "QuoteRecord",
    "ResearchAssignment",
    "ResearchReport",
    "ResearcherBackend",
    "ReaderBackend",
    "SearchBackend",
    "SearchEvent",
    "SearchResult",
    "SourcePassage",
    "FinalizerBackend",
    "ThinResearchController",
    "ThinRun",
    "WorkerTools",
    "sanitized_run_record",
]
