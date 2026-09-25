"""Pure contracts for the thin multi-agent research controller.

The controller's round-zero boundary keeps the native query immutable and
passes source passages only to the reader.  Everything retained after that
boundary is a compact, quote-backed report.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from time import monotonic
from typing import Literal, Protocol

_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}\Z")
_MAX_PURPOSE_LENGTH = 256
_MAX_FINAL_ANSWER_LENGTH = 16_384
_MAX_FINAL_UNCERTAINTY_LENGTH = 2_048
_CONTINUE_AFTER_RESEARCH_INTERRUPTION_CODES = frozenset(
    {"reader_output_invalid"}
)


@dataclass(frozen=True, slots=True)
class CaseIdentity:
    qid: str
    language: str
    question: str
    question_sha256: str

    def __post_init__(self) -> None:
        if not _valid_identifier(self.qid):
            raise ValueError("qid must be a bounded identifier")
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
    max_total_searches: int = 100
    max_research_waves: int = 10
    max_workers_per_wave: int = 3
    max_searches_per_assignment: int = 3
    max_total_reads: int = 160
    max_reads_per_assignment: int = 5
    max_research_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class SourcePassage:
    document_id: str
    passage_id: str
    text: str
    corpus_release: str | None = None
    document_hash: str | None = None
    start_char: int | None = None
    end_char: int | None = None


@dataclass(frozen=True, slots=True)
class SearchEvent:
    qid: str
    case_question_sha256: str
    search_query_sha256: str
    query: str
    worker_id: str
    wave_index: int
    original_query: bool
    purpose: str = ""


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
    fact_id: str = ""
    section_context: str = ""
    start_char: int | None = None
    end_char: int | None = None


@dataclass(frozen=True, slots=True)
class DocumentReadOutcome:
    document_id: str
    status: Literal["read", "partial", "failed"]
    reason_code: str = ""
    retryable: bool = False
    http_status: int | None = None


@dataclass(frozen=True, slots=True)
class ReadEvidence:
    """Canonical source windows and the quotations extracted from them."""

    passages: tuple[SourcePassage, ...]
    quotes: tuple[QuoteRecord, ...]
    complete: bool = True
    outcomes: tuple[DocumentReadOutcome, ...] = ()


@dataclass(frozen=True, slots=True)
class InitialReport:
    qid: str
    case_question_sha256: str
    quotes: tuple[QuoteRecord, ...]
    summary: str
    unresolved_needs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ResearchAssignment:
    assignment_id: str
    wave_index: int
    objective: str
    context_quotes: tuple[QuoteRecord, ...]


@dataclass(frozen=True, slots=True)
class CandidateAssessment:
    """One candidate compared against explicitly referenced evidence."""

    candidate: str
    support_quote_ids: tuple[str, ...] = ()
    conflict_quote_ids: tuple[str, ...] = ()
    missing_links: tuple[str, ...] = ()
    rationale: str = ""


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
    reads_used: int = 0
    quote_refs: tuple[str, ...] = ()
    lead_quote_ids: tuple[str, ...] | None = None
    candidate_assessments: tuple[CandidateAssessment, ...] = ()
    read_outcomes: tuple[DocumentReadOutcome, ...] = ()


@dataclass(frozen=True, slots=True)
class LeadDecision:
    action: Literal["research", "finalize"]
    assignments: tuple[ResearchAssignment, ...]
    unresolved_gaps: tuple[str, ...]
    stop_basis: (
        Literal[
            "supported", "best_effort_no_promising_search", "budget_or_interruption"
        ]
        | None
    ) = None
    selected_candidate: str = ""
    support_quote_ids: tuple[str, ...] = ()
    conflict_quote_ids: tuple[str, ...] = ()
    comparison_rationale: str = ""

    @classmethod
    def research(
        cls,
        *,
        assignments: tuple[ResearchAssignment, ...],
        unresolved_gaps: tuple[str, ...],
    ) -> LeadDecision:
        return cls("research", tuple(assignments), tuple(unresolved_gaps))

    @classmethod
    def finalize(
        cls,
        *,
        unresolved_gaps: tuple[str, ...],
        stop_basis: Literal[
            "supported",
            "best_effort_no_promising_search",
            "budget_or_interruption",
        ]
        | None = None,
        selected_candidate: str = "",
        support_quote_ids: tuple[str, ...] = (),
        conflict_quote_ids: tuple[str, ...] = (),
        comparison_rationale: str = "",
    ) -> LeadDecision:
        return cls(
            "finalize",
            (),
            tuple(unresolved_gaps),
            stop_basis,
            selected_candidate,
            tuple(support_quote_ids),
            tuple(conflict_quote_ids),
            comparison_rationale,
        )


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
    reads: int = 0
    reader_backend_calls: int = 0
    worker_read_invocations: int = 0
    read_cache_hits: int = 0
    lead_stop_basis: str | None = None
    unresolved_gaps: tuple[str, ...] = ()
    interruption_codes: tuple[str, ...] = ()
    wave_new_candidate_evidence: tuple[int, ...] = ()
    wave_new_source_evidence: tuple[int, ...] = ()


def sanitized_run_record(run: ThinRun) -> dict[str, object]:
    """Project a completed run into metadata safe for committed experiment logs.

    The projection deliberately retains only stable identities, counts, and
    stop metadata.  Source text, report prose, queries, and final answer text
    stay in the private run artifacts.
    """

    initial_quote_ids = [quote.quote_id for quote in run.initial_report.quotes]
    initial_document_ids = {quote.document_id for quote in run.initial_report.quotes}
    report_quote_ids = [
        quote.quote_id for report in run.reports for quote in report.quotes
    ]
    report_quote_refs = [
        quote_id for report in run.reports for quote_id in report.quote_refs
    ]
    report_document_ids = {
        document_id for report in run.reports for document_id in report.document_ids
    }
    return {
        "schema": "mast-thin-controller-run-v1",
        "qid": _opaque_id(run.qid),
        "question_sha256": run.question_sha256,
        "assignment_ids": [_opaque_id(report.assignment_id) for report in run.reports],
        "quote_ids": [
            _opaque_id(value)
            for value in initial_quote_ids + report_quote_ids + report_quote_refs
        ],
        "document_ids": [
            _opaque_id(value)
            for value in sorted(initial_document_ids | report_document_ids)
        ],
        "searches": run.searches,
        "reads": run.reads,
        "reader_backend_calls": run.reader_backend_calls,
        "worker_read_invocations": run.worker_read_invocations,
        "read_cache_hits": run.read_cache_hits,
        "waves": run.waves,
        "lead_quote_counts": [
            len(report.lead_quote_ids or ()) for report in run.reports
        ],
        "stop_reason": run.stop_reason,
        "interruption_codes": list(run.interruption_codes),
        "wave_new_candidate_evidence": list(run.wave_new_candidate_evidence),
        "wave_new_source_evidence": list(run.wave_new_source_evidence),
        "answer_citation_ids": [_opaque_id(value) for value in run.answer.citation_ids],
    }


class ExpectedResearchInterruption(RuntimeError):
    """A typed provider interruption that permits best-effort finalization."""

    def __init__(
        self, message: str = "research interrupted", *, reason_code: str = "unknown"
    ) -> None:
        if not _valid_identifier(reason_code):
            raise ValueError("interruption reason code must be a bounded identifier")
        super().__init__(message)
        self.reason_code = reason_code


def _append_interruption_codes(target: list[str], values: object) -> None:
    """Append unique, sanitized backend interruption codes in observation order."""

    if not isinstance(values, (tuple, list)):
        return
    for code in values:
        if (
            isinstance(code, str)
            and re.fullmatch(r"[a-z0-9_]{1,64}", code)
            and code not in target
        ):
            target.append(code)


class _InitialSearchInterrupted(ExpectedResearchInterruption):
    """Round-zero retrieval failed before the initial reader was invoked."""


class _InitialReaderInterrupted(ExpectedResearchInterruption):
    """Round-zero retrieval succeeded but initial evidence extraction failed."""


class ResearchActionRejected(ValueError):
    """A recoverable worker action was rejected before backend dispatch."""


class _SearchAllowanceExhausted(RuntimeError):
    """A worker used its host-reserved local search allowance."""


class _ReadAllowanceExhausted(RuntimeError):
    """A worker used its host-reserved document-read allowance."""


class _ResearchTimeExhausted(RuntimeError):
    """A worker reached the host's research deadline."""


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
    ) -> tuple[QuoteRecord, ...] | ReadEvidence: ...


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
        lead_decision: LeadDecision | None = None,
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
        max_reads: int,
        source_registry: dict[tuple[str, str], SourcePassage],
        seen_query_keys: set[str],
        read_usage: dict[str, int],
        read_cache: dict[tuple[object, ...], ReadEvidence],
        max_total_reads: int,
        research_deadline: float | None = None,
        prior_read_outcomes: Sequence[DocumentReadOutcome] = (),
    ) -> None:
        self._search_backend = search
        self._reader_backend = reader
        self._case = case
        self._assignment = assignment
        self._max_searches = max_searches
        self._max_reads = max_reads
        self._source_registry = source_registry
        self._seen_query_keys = seen_query_keys
        self._read_usage = read_usage
        self._read_cache = read_cache
        self._max_total_reads = max_total_reads
        self._research_deadline = research_deadline
        self._results: list[SearchResult] = []
        self._queries: list[str] = []
        self._document_ids: list[str] = []
        self._quotes: list[QuoteRecord] = []
        self._read_attempts = 0
        self._read_backend_calls = 0
        self._read_cache_hits = 0
        self._quote_refs: list[str] = []
        self._read_outcomes: list[DocumentReadOutcome] = []
        self._prior_read_outcomes = tuple(prior_read_outcomes)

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

    @property
    def searches_remaining(self) -> int:
        return max(0, self._max_searches - self.searches_used)

    @property
    def reads_used(self) -> int:
        return self._read_attempts

    @property
    def backend_reads_used(self) -> int:
        return self._read_backend_calls

    @property
    def cache_hits(self) -> int:
        return self._read_cache_hits

    @property
    def quote_refs(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self._quote_refs))

    @property
    def read_outcomes(self) -> tuple[DocumentReadOutcome, ...]:
        return tuple(self._read_outcomes)

    @property
    def known_read_outcomes(self) -> tuple[DocumentReadOutcome, ...]:
        latest = {
            item.document_id: item
            for item in (*self._prior_read_outcomes, *self._read_outcomes)
        }
        return tuple(latest.values())

    def search(self, query: str, purpose: str) -> SearchResult:
        if (
            self._research_deadline is not None
            and monotonic() >= self._research_deadline
        ):
            raise _ResearchTimeExhausted("research time allowance exhausted")
        if self.searches_used >= self._max_searches:
            raise _SearchAllowanceExhausted("assignment search allowance exhausted")
        purpose = _bounded_purpose(purpose)
        if _contains_original_question(purpose, self._case.question):
            raise ValueError("search purpose must not copy the original question")
        query_key = _normalized_query_key(query)
        if query_key in self._seen_query_keys:
            raise ResearchActionRejected("repeated search query")
        # Record every backend attempt before calling out.  A failed attempt
        # consumes the local/global allowance, but commits no dedup key,
        # result, or source-registry state so a researcher may retry it.
        self._queries.append(query)
        event = SearchEvent(
            qid=self._case.qid,
            case_question_sha256=self._case.question_sha256,
            search_query_sha256=_sha256(query),
            query=query,
            purpose=purpose,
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
        self,
        result: SearchResult,
        focused_question: str,
        *,
        document_ids: Sequence[str] | None = None,
    ) -> tuple[QuoteRecord, ...]:
        if (
            self._research_deadline is not None
            and monotonic() >= self._research_deadline
        ):
            raise _ResearchTimeExhausted("research time allowance exhausted")
        if result not in self._results:
            raise ValueError("worker read requested an unknown search result")
        if document_ids is not None:
            selected = tuple(document_ids)
            available = {passage.document_id for passage in result.passages}
            if (
                not selected
                or len(selected) != len(set(selected))
                or any(document_id not in available for document_id in selected)
            ):
                raise ResearchActionRejected("invalid document selection")
            result = SearchResult(
                result.event,
                tuple(
                    passage
                    for document_id in selected
                    for passage in result.passages
                    if passage.document_id == document_id
                ),
            )
        if not isinstance(focused_question, str) or not focused_question.strip():
            raise ValueError("focused question must be nonblank")
        if _contains_original_question(focused_question, self._case.question):
            raise ValueError("focused question must not copy the original question")
        read_key = _read_identity(self._case, result, focused_question)
        if self._read_attempts >= self._max_reads:
            raise _ReadAllowanceExhausted("assignment read allowance exhausted")
        if self._read_usage["total_reads"] >= self._max_total_reads:
            raise _ReadAllowanceExhausted("global read allowance exhausted")
        # Every worker tool invocation consumes the local/global operation
        # budget, including a cache hit.  Backend calls are tracked separately.
        self._read_usage["total_reads"] += 1
        self._read_usage["worker_invocations"] += 1
        self._read_attempts += 1
        cached = self._read_cache.get(read_key)
        if cached is not None:
            self._read_cache_hits += 1
            self._read_usage["cache_hits"] += 1
            self._register_read_evidence(result, cached)
            self._read_outcomes.extend(cached.outcomes)
            self._accept_quotes(cached.quotes)
            self._quote_refs.extend(quote.quote_id for quote in cached.quotes)
            return cached.quotes
        # Count every reader backend attempt before calling out.  A failed
        # attempt consumes the allowance but does not populate the cache.
        self._read_usage["backend_calls"] += 1
        self._read_backend_calls += 1
        raw_evidence = self._reader_backend.read_document(
            (self._case.qid, self._case.question_sha256),
            result,
            focused_question,
        )
        evidence = (
            raw_evidence
            if isinstance(raw_evidence, ReadEvidence)
            else ReadEvidence((), tuple(raw_evidence))
        )
        self._register_read_evidence(result, evidence)
        self._read_outcomes.extend(evidence.outcomes)
        if evidence.complete:
            self._read_cache[read_key] = evidence
        quotes = evidence.quotes
        self._accept_quotes(quotes)
        return quotes

    def _accept_quotes(self, quotes: tuple[QuoteRecord, ...]) -> None:
        accepted = {quote.quote_id: quote for quote in self._quotes}
        for quote in quotes:
            existing = accepted.get(quote.quote_id)
            if existing is None:
                self._quotes.append(quote)
                accepted[quote.quote_id] = quote
            elif not _same_quote_evidence(existing, quote):
                raise ValueError("duplicate quote ID has conflicting evidence")

    def _register_read_evidence(
        self, result: SearchResult, evidence: ReadEvidence
    ) -> None:
        result_document_ids = {passage.document_id for passage in result.passages}
        for outcome in evidence.outcomes:
            if (
                not isinstance(outcome, DocumentReadOutcome)
                or outcome.document_id not in result_document_ids
                or outcome.status not in {"read", "partial", "failed"}
                or type(outcome.retryable) is not bool
                or (
                    outcome.http_status is not None
                    and (type(outcome.http_status) is not int
                         or not 100 <= outcome.http_status <= 599)
                )
            ):
                raise ValueError("reader returned an invalid document outcome")
        staged: dict[tuple[str, str], SourcePassage] = {}
        for passage in evidence.passages:
            if not isinstance(passage, SourcePassage):
                raise ValueError("reader returned an invalid source passage")
            if passage.document_id not in result_document_ids:
                raise ValueError("reader returned a window for an unknown document")
            if not _valid_identifier(passage.document_id) or not _valid_identifier(
                passage.passage_id
            ):
                raise ValueError("reader returned an invalid source passage ID")
            key = (passage.document_id, passage.passage_id)
            existing = self._source_registry.get(key)
            if existing is not None and existing != passage:
                raise ValueError("reader returned a conflicting source passage")
            if key in staged and staged[key] != passage:
                raise ValueError("reader returned duplicate conflicting passages")
            staged[key] = passage
        accepted_passages = tuple(result.passages) + tuple(staged.values())
        _validate_quotes_against_passages(accepted_passages, evidence.quotes)
        self._source_registry.update(staged)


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
        report_sink: Callable[[ResearchReport], None] | None = None,
    ) -> None:
        self.search = search
        self.reader = reader
        self.lead = lead
        self.researcher = researcher
        self.finalizer = finalizer
        self.limits = limits or ControllerLimits()
        self.researchers_per_wave = researchers_per_wave
        self.report_sink = report_sink
        self._source_registry: dict[tuple[str, str], SourcePassage] = {}

    def run_initial(
        self, case: CaseIdentity, *, read_usage: dict[str, int] | None = None
    ) -> InitialReport:
        event = SearchEvent(
            qid=case.qid,
            case_question_sha256=case.question_sha256,
            search_query_sha256=_sha256(case.question),
            query=case.question,
            purpose="round-zero-native-query",
            worker_id="round-zero",
            wave_index=0,
            original_query=True,
        )
        try:
            result = self.search.search(case, event)
        except ExpectedResearchInterruption as exc:
            raise _InitialSearchInterrupted(
                "initial search interrupted", reason_code=exc.reason_code
            ) from exc
        _validate_search_result(case, event, result)

        if read_usage is not None:
            read_usage["total_reads"] += 1
            read_usage["backend_calls"] += 1
        try:
            report = self.reader.read_initial(case, result)
        except ExpectedResearchInterruption as exc:
            raise _InitialReaderInterrupted(
                "initial reader interrupted", reason_code=exc.reason_code
            ) from exc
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
        if self.limits.max_research_waves < 1:
            raise ValueError("max_research_waves must be at least one")
        if self.researchers_per_wave <= 0:
            raise ValueError("researchers_per_wave must be positive")
        if self.limits.max_workers_per_wave <= 0:
            raise ValueError("max_workers_per_wave must be positive")
        if self.limits.max_searches_per_assignment <= 0:
            raise ValueError("max_searches_per_assignment must be positive")
        if self.limits.max_total_reads <= 0:
            raise ValueError("max_total_reads must accommodate initial reader call")
        if self.limits.max_reads_per_assignment <= 0:
            raise ValueError("max_reads_per_assignment must be positive")
        if (
            self.limits.max_research_seconds is not None
            and self.limits.max_research_seconds <= 0
        ):
            raise ValueError("max_research_seconds must be positive")

        research_deadline = (
            monotonic() + self.limits.max_research_seconds
            if self.limits.max_research_seconds is not None
            else None
        )

        read_usage = {
            "total_reads": 0,
            "backend_calls": 0,
            "worker_invocations": 0,
            "cache_hits": 0,
        }
        try:
            initial = self.run_initial(case, read_usage=read_usage)
        except (_InitialSearchInterrupted, _InitialReaderInterrupted) as exc:
            initial = InitialReport(case.qid, case.question_sha256, (), "")
            initial_interruption_codes = [exc.reason_code]
            stop_reason = (
                "initial_search_interrupted"
                if isinstance(exc, _InitialSearchInterrupted)
                else "initial_reader_interrupted"
            )
            try:
                answer = self.finalizer.finalize(case, initial, (), stop_reason, None)
            except ExpectedResearchInterruption as final_exc:
                if final_exc.reason_code not in initial_interruption_codes:
                    initial_interruption_codes.append(final_exc.reason_code)
                answer = _minimal_final_answer(initial, [])
            except (TypeError, ValueError):
                answer = _minimal_final_answer(initial, [])
            _append_interruption_codes(
                initial_interruption_codes,
                getattr(self.reader, "interruption_codes", ()),
            )
            _append_interruption_codes(
                initial_interruption_codes,
                getattr(self.finalizer, "interruption_codes", ()),
            )
            if not isinstance(answer, FinalAnswer) or not _well_formed_final_answer(
                answer
            ):
                answer = _minimal_final_answer(initial, [])
            answer = _scrub_final_answer(answer, set())
            return ThinRun(
                qid=case.qid,
                question_sha256=case.question_sha256,
                initial_report=initial,
                reports=(),
                answer=answer,
                stop_reason=stop_reason,
                searches=1,
                waves=0,
                reads=read_usage["total_reads"],
                reader_backend_calls=read_usage["backend_calls"],
                worker_read_invocations=read_usage["worker_invocations"],
                read_cache_hits=read_usage["cache_hits"],
                interruption_codes=tuple(initial_interruption_codes),
            )
        reports: list[ResearchReport] = []
        searches = 1
        waves = 0
        stagnant_evidence_waves = 0
        wave_new_candidate_evidence: list[int] = []
        wave_new_source_evidence: list[int] = []
        stop_reason: str | None = None
        seen_assignment_ids: set[str] = set()
        seen_quote_ids = {quote.quote_id for quote in initial.quotes}
        accepted_quotes = {quote.quote_id: quote for quote in initial.quotes}
        seen_query_keys = {_normalized_query_key(case.question)}
        read_cache: dict[tuple[object, ...], ReadEvidence] = {}
        terminal_decision: LeadDecision | None = None
        interruption_codes: list[str] = []

        while stop_reason is None:
            if research_deadline is not None and monotonic() >= research_deadline:
                stop_reason = "research_time_exhausted"
                break
            if searches >= self.limits.max_total_searches:
                stop_reason = "max_total_searches"
                break
            if waves >= self.limits.max_research_waves:
                stop_reason = "max_research_waves"
                break

            try:
                decision = self.lead.decide(
                    case,
                    initial,
                    tuple(reports),
                    self.limits.max_total_searches - searches,
                )
            except ExpectedResearchInterruption as exc:
                interruption_codes.append(exc.reason_code)
                stop_reason = "lead_interrupted"
                break
            if not isinstance(decision, LeadDecision):
                raise ValueError("lead returned an invalid decision")
            if decision.action == "finalize":
                terminal_decision = decision
                stop_reason = "lead_finalized"
                break
            if decision.action != "research":
                raise ValueError("lead returned an invalid action")
            if not decision.assignments:
                raise ValueError("research decision must include an assignment")

            wave_index = waves + 1
            reports_before_wave = len(reports)
            evidence_before_wave = {
                _source_evidence_fingerprint(quote)
                for quote in accepted_quotes.values()
            }
            assignments: list[ResearchAssignment] = []
            for assignment in decision.assignments:
                if not isinstance(assignment, ResearchAssignment):
                    raise ValueError("lead returned an invalid assignment")
                if not _valid_identifier(assignment.assignment_id):
                    raise ValueError("assignment ID must be a bounded identifier")
                if not _valid_bounded_text(
                    assignment.objective, "assignment objective"
                ):
                    raise ValueError("assignment objective must be bounded text")
                assignment_id = assignment.assignment_id.strip()
                objective = assignment.objective.strip()
                _validate_assignment_context(
                    case, assignment.context_quotes, initial, reports
                )
                if _contains_original_question(objective, case.question):
                    raise ValueError(
                        "assignment objective must not copy the original question"
                    )
                assignments.append(
                    replace(
                        assignment,
                        assignment_id=assignment_id,
                        objective=objective,
                        context_quotes=tuple(assignment.context_quotes),
                        wave_index=wave_index,
                    )
                )

            wave_started = False
            dispatch_limit = min(
                self.researchers_per_wave, self.limits.max_workers_per_wave
            )
            for assignment in tuple(assignments)[:dispatch_limit]:
                if research_deadline is not None and monotonic() >= research_deadline:
                    stop_reason = "research_time_exhausted"
                    break
                if assignment.assignment_id in seen_assignment_ids:
                    raise ValueError("assignment ID must be globally unique")
                # Mark IDs only as they are actually dispatched.  Lead output
                # clipped by the worker limit remains eligible for a later wave.
                seen_assignment_ids.add(assignment.assignment_id)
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
                    max_reads=self.limits.max_reads_per_assignment,
                    source_registry=self._source_registry,
                    seen_query_keys=seen_query_keys,
                    read_usage=read_usage,
                    read_cache=read_cache,
                    max_total_reads=self.limits.max_total_reads,
                    research_deadline=research_deadline,
                    prior_read_outcomes=tuple(
                        outcome
                        for prior_report in reports
                        for outcome in prior_report.read_outcomes
                    ),
                )
                try:
                    report = self.researcher.research(
                        (case.qid, case.question_sha256), assignment, tools
                    )
                except (
                    _SearchAllowanceExhausted,
                    _ReadAllowanceExhausted,
                    _ResearchTimeExhausted,
                    ExpectedResearchInterruption,
                    ResearchActionRejected,
                ) as exc:
                    if isinstance(exc, _SearchAllowanceExhausted):
                        stop_reason = "research_exhausted"
                    elif isinstance(exc, _ReadAllowanceExhausted):
                        stop_reason = "document_reads_exhausted"
                    elif isinstance(exc, _ResearchTimeExhausted):
                        stop_reason = "research_time_exhausted"
                    elif isinstance(exc, ExpectedResearchInterruption):
                        interruption_codes.append(exc.reason_code)
                        # A malformed reader response is local to this
                        # assignment.  WorkerTools has already committed any
                        # validated evidence from earlier reads, so preserve
                        # it and let the other independent assignments in the
                        # wave continue.  The bounded interruption code is
                        # retained in the run record; this does not retry or
                        # weaken quote validation.
                        if (
                            exc.reason_code
                            not in _CONTINUE_AFTER_RESEARCH_INTERRUPTION_CODES
                        ):
                            stop_reason = "research_interrupted"
                    else:
                        stop_reason = "research_action_rejected"
                    # Preserve validated evidence already committed before the
                    # interruption so finalization remains genuinely best effort.
                    report = ResearchReport(
                        qid=case.qid,
                        case_question_sha256=case.question_sha256,
                        assignment_id=assignment.assignment_id,
                        wave_index=assignment.wave_index,
                        quotes=(),
                        candidates=(),
                        contradictions=(),
                        assumptions=(),
                        uncertainty=(
                            "Research ended before this assignment was synthesized: "
                            f"{exc}",
                        ),
                        queries_tried=(),
                        document_ids=(),
                        remaining_gap=assignment.objective,
                        searches_used=0,
                    )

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
                    set(),
                    "research report",
                )
                new_quotes: list[QuoteRecord] = []
                reused_quote_ids: list[str] = []
                for quote in tools.quotes:
                    accepted = accepted_quotes.get(quote.quote_id)
                    if accepted is None:
                        new_quotes.append(quote)
                    elif _same_quote_evidence(accepted, quote):
                        reused_quote_ids.append(quote.quote_id)
                    else:
                        raise ValueError("duplicate quote ID has conflicting evidence")
                report = replace(
                    report,
                    quotes=tuple(new_quotes),
                    queries_tried=tools.queries_tried,
                    document_ids=tools.document_ids,
                    searches_used=tools.searches_used,
                    reads_used=tools.reads_used,
                    read_outcomes=tools.read_outcomes,
                    quote_refs=tuple(
                        dict.fromkeys((*tools.quote_refs, *reused_quote_ids))
                    ),
                )
                _validate_research_report(
                    case,
                    assignment,
                    report,
                    self._source_registry,
                    seen_quote_ids,
                )
                reports.append(report)
                accepted_quotes.update(
                    (quote.quote_id, quote) for quote in report.quotes
                )
                if self.report_sink is not None:
                    self.report_sink(report)
                if stop_reason is not None:
                    break
            if wave_started:
                waves += 1
            if stop_reason is not None:
                break

            wave_reports = reports[reports_before_wave:]
            candidate_linked_ids = {
                quote_id
                for report in wave_reports
                for assessment in report.candidate_assessments
                for quote_id in (
                    *assessment.support_quote_ids,
                    *assessment.conflict_quote_ids,
                )
            }
            new_candidate_evidence = {
                _source_evidence_fingerprint(accepted_quotes[quote_id])
                for quote_id in candidate_linked_ids
                if quote_id in accepted_quotes
                and _source_evidence_fingerprint(accepted_quotes[quote_id])
                not in evidence_before_wave
            }
            wave_new_candidate_evidence.append(len(new_candidate_evidence))
            new_source_evidence = {
                _source_evidence_fingerprint(quote)
                for report in wave_reports
                for quote in report.quotes
                if _source_evidence_fingerprint(quote) not in evidence_before_wave
            }
            wave_new_source_evidence.append(len(new_source_evidence))
            if searches >= self.limits.max_total_searches:
                stop_reason = "max_total_searches"
                break
            if waves >= self.limits.max_research_waves:
                stop_reason = "max_research_waves"
                break
            if new_source_evidence:
                stagnant_evidence_waves = 0
            else:
                stagnant_evidence_waves += 1
                if stagnant_evidence_waves >= 2:
                    stop_reason = "evidence_stagnation"
                    break
        if terminal_decision is None and stop_reason in {
            "max_total_searches",
            "max_research_waves",
            "evidence_stagnation",
            "document_reads_exhausted",
            "research_exhausted",
        }:
            try:
                last_decision = self.lead.decide(case, initial, tuple(reports), 0)
            except ExpectedResearchInterruption as exc:
                interruption_codes.append(exc.reason_code)
            else:
                if isinstance(last_decision, LeadDecision) and (
                    last_decision.action == "finalize"
                ):
                    terminal_decision = last_decision
        final_stop_reason = stop_reason or "lead_finalized"
        _append_interruption_codes(
            interruption_codes,
            getattr(self.reader, "interruption_codes", ()),
        )
        try:
            answer = self.finalizer.finalize(
                case,
                initial,
                tuple(reports),
                final_stop_reason,
                terminal_decision,
            )
        except ExpectedResearchInterruption as exc:
            if exc.reason_code not in interruption_codes:
                interruption_codes.append(exc.reason_code)
            answer = _minimal_final_answer(initial, reports)
        except (TypeError, ValueError):
            answer = _minimal_final_answer(initial, reports)
        _append_interruption_codes(
            interruption_codes,
            getattr(self.finalizer, "interruption_codes", ()),
        )
        if not isinstance(answer, FinalAnswer) or not _well_formed_final_answer(answer):
            answer = _minimal_final_answer(initial, reports)
        known_quote_ids = {quote.quote_id for quote in initial.quotes}
        known_quote_ids.update(
            quote.quote_id for report in reports for quote in report.quotes
        )
        answer = _scrub_final_answer(answer, known_quote_ids)
        return ThinRun(
            qid=case.qid,
            question_sha256=case.question_sha256,
            initial_report=initial,
            reports=tuple(reports),
            answer=answer,
            stop_reason=final_stop_reason,
            searches=searches,
            waves=waves,
            reads=read_usage["total_reads"],
            reader_backend_calls=read_usage["backend_calls"],
            worker_read_invocations=read_usage["worker_invocations"],
            read_cache_hits=read_usage["cache_hits"],
            lead_stop_basis=(
                terminal_decision.stop_basis if terminal_decision is not None else None
            ),
            unresolved_gaps=(
                terminal_decision.unresolved_gaps
                if terminal_decision is not None
                else ()
            ),
            interruption_codes=tuple(interruption_codes),
            wave_new_candidate_evidence=tuple(wave_new_candidate_evidence),
            wave_new_source_evidence=tuple(wave_new_source_evidence),
        )


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _opaque_id(value: str) -> str:
    """Return a stable committed representation for an opaque runtime ID."""

    return _sha256(value)


def _bounded_purpose(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("search purpose must be nonblank")
    purpose = value.strip()
    if any(ord(char) < 32 for char in purpose):
        raise ValueError("search purpose contains control characters")
    if len(purpose) > _MAX_PURPOSE_LENGTH:
        return "purpose-hash:" + _sha256(purpose)
    return purpose


def _valid_bounded_text(value: object, label: str) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    if len(value) > 1024:
        return False
    if any(ord(char) < 32 for char in value):
        return False
    return True


def _normalized_query_key(value: str) -> str:
    """Return a Unicode-preserving key for run-scoped query deduplication."""

    return " ".join(value.split()).casefold()


def _source_evidence_fingerprint(quote: QuoteRecord) -> tuple[str, str]:
    """Identify source evidence without model-written observations or IDs."""

    position = (
        str(quote.start_char) if quote.start_char is not None else quote.passage_id
    )
    return quote.document_id, f"{position}\0{' '.join(quote.exact_quote.split())}"


def _contains_original_question(value: str, question: str) -> bool:
    normalized_value = _normalized_boundary_text(value)
    normalized_question = _normalized_boundary_text(question)
    return bool(normalized_question) and normalized_question in normalized_value


def _normalized_boundary_text(value: str) -> str:
    """Normalize only context-boundary comparisons, never native queries."""

    return " ".join(value.split()).casefold()


def _read_identity(
    case: CaseIdentity, result: SearchResult, focused_question: str
) -> tuple[object, ...]:
    # Result order is material: document readers select from the ranked prefix.
    # Include source identity and content provenance so reordered or revised
    # passages cannot accidentally reuse evidence from a different read.
    source_window = tuple(
        (
            passage.document_id,
            passage.passage_id,
            passage.corpus_release,
            passage.document_hash,
            passage.start_char,
            passage.end_char,
            _sha256(passage.text),
        )
        for passage in result.passages
    )
    return (
        case.qid,
        case.question_sha256,
        source_window,
        _sha256(focused_question.strip()),
    )


def _validate_search_result(
    case: CaseIdentity, expected_event: SearchEvent, result: SearchResult
) -> None:
    if not isinstance(result, SearchResult):
        raise ValueError("search backend returned an invalid result")
    if result.event != expected_event:
        raise ValueError("search result identity does not match case and query")
    if not _valid_bounded_text(result.event.purpose, "search purpose"):
        raise ValueError("search result has an invalid search purpose")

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


def _same_quote_evidence(left: QuoteRecord, right: QuoteRecord) -> bool:
    """Compare the source-backed fields encoded by a deterministic quote ID."""

    return (
        left.quote_id,
        left.document_id,
        left.passage_id,
        left.exact_quote,
        left.observation,
        left.uncertainty,
        left.fact_id,
        left.start_char,
        left.end_char,
    ) == (
        right.quote_id,
        right.document_id,
        right.passage_id,
        right.exact_quote,
        right.observation,
        right.uncertainty,
        right.fact_id,
        right.start_char,
        right.end_char,
    )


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
        if not _valid_identifier(quote.document_id) or not _valid_identifier(
            quote.passage_id
        ):
            raise ValueError(f"{report_label} contains an invalid source ID")
        passage = source_registry.get((quote.document_id, quote.passage_id))
        if passage is None:
            raise ValueError("quote refers to an unknown source passage")
        if not quote.exact_quote or quote.exact_quote not in passage.text:
            raise ValueError("quote is not contained in its source passage")
        if quote.start_char is not None or quote.end_char is not None:
            if (
                type(quote.start_char) is not int
                or type(quote.end_char) is not int
                or quote.start_char < 0
                or quote.end_char > len(passage.text)
                or passage.text[quote.start_char : quote.end_char] != quote.exact_quote
            ):
                raise ValueError("quote offset does not match its source passage")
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
        if not _valid_identifier(quote.quote_id):
            raise ValueError("reader returned an invalid quote ID")
        if not _valid_identifier(quote.document_id) or not _valid_identifier(
            quote.passage_id
        ):
            raise ValueError("reader returned an invalid source ID")
        passage = source_by_id.get((quote.document_id, quote.passage_id))
        if passage is None:
            raise ValueError("quote refers to an unknown source passage")
        if not quote.exact_quote or quote.exact_quote not in passage.text:
            raise ValueError("quote is not contained in its source passage")
        if quote.start_char is not None or quote.end_char is not None:
            if (
                type(quote.start_char) is not int
                or type(quote.end_char) is not int
                or quote.start_char < 0
                or quote.end_char > len(passage.text)
                or passage.text[quote.start_char : quote.end_char] != quote.exact_quote
            ):
                raise ValueError("quote offset does not match its source passage")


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
    for quote_ref in report.quote_refs:
        if not _valid_identifier(quote_ref):
            raise ValueError("research report contains an invalid quote reference")
        if quote_ref not in seen_quote_ids:
            raise ValueError("research report quote reference is not accepted evidence")
    accepted_quote_ids = set(seen_quote_ids)
    accepted_quote_ids.update(report.quote_refs)
    if any(
        quote_id not in accepted_quote_ids for quote_id in (report.lead_quote_ids or ())
    ):
        raise ValueError("lead evidence selection refers to unknown evidence")
    for assessment in report.candidate_assessments:
        if not isinstance(assessment, CandidateAssessment):
            raise ValueError("research report contains an invalid candidate assessment")
        if not assessment.candidate.strip() or not assessment.rationale.strip():
            raise ValueError("candidate assessment requires candidate and rationale")
        referenced = (*assessment.support_quote_ids, *assessment.conflict_quote_ids)
        if any(quote_id not in accepted_quote_ids for quote_id in referenced):
            raise ValueError("candidate assessment refers to unknown evidence")


def _valid_identifier(value: object) -> bool:
    return isinstance(value, str) and bool(_IDENTIFIER_RE.fullmatch(value.strip()))


def _validate_assignment_context(
    case: CaseIdentity,
    context_quotes: tuple[QuoteRecord, ...],
    initial: InitialReport,
    reports: list[ResearchReport],
) -> None:
    accepted: dict[str, QuoteRecord] = {
        quote.quote_id: quote for quote in initial.quotes
    }
    accepted.update(
        {quote.quote_id: quote for report in reports for quote in report.quotes}
    )
    for quote in context_quotes:
        if not isinstance(quote, QuoteRecord):
            raise ValueError("assignment context contains an invalid quote")
        accepted_quote = accepted.get(quote.quote_id)
        if accepted_quote is None or accepted_quote != quote:
            raise ValueError("assignment context quote is not accepted evidence")
        if any(
            _contains_original_question(value, case.question)
            for value in (
                quote.exact_quote,
                quote.observation,
                quote.uncertainty,
            )
        ):
            raise ValueError("assignment context must not copy the original question")


def _minimal_final_answer(
    initial: InitialReport, reports: list[ResearchReport]
) -> FinalAnswer:
    retained_evidence = bool(initial.quotes) or any(
        report.quotes or report.quote_refs or report.candidates for report in reports
    )
    if retained_evidence:
        answer = "Best-effort answer unavailable; retained source evidence exists."
    else:
        answer = "Best-effort answer unavailable; no validated evidence was retained."
    uncertainty = (
        "Final English synthesis was unavailable; the answer remains unresolved."
    )
    # Keep the controller-generated fallback valid even if a future change
    # alters one of the fixed limits or the retained fields above.
    answer = answer.strip()[:_MAX_FINAL_ANSWER_LENGTH].strip()
    uncertainty = uncertainty.strip()[:_MAX_FINAL_UNCERTAINTY_LENGTH].strip()
    if not answer:
        answer = "Best-effort answer unavailable."
    if not uncertainty:
        uncertainty = "Best-effort answer has unresolved uncertainty."
    return FinalAnswer(answer, (), uncertainty)


def _deduplicated_strings(values: object) -> list[str]:
    if not isinstance(values, (tuple, list)):
        return []
    result: list[str] = []
    for value in values:
        if isinstance(value, str):
            value = value.strip()
            if value and value not in result:
                result.append(value)
    return result


def _bounded_summary(prefix: str, values: list[str], maximum: int) -> str:
    summary = prefix
    for index, value in enumerate(values):
        separator = "" if index == 0 else "; "
        remaining = maximum - len(summary)
        if remaining <= 0:
            break
        addition = separator + value
        summary += addition[:remaining]
        if len(addition) > remaining:
            break
    return summary


def _well_formed_final_answer(answer: FinalAnswer) -> bool:
    return (
        _bounded_final_text(answer.answer, _MAX_FINAL_ANSWER_LENGTH)
        and _bounded_final_text(answer.uncertainty, _MAX_FINAL_UNCERTAINTY_LENGTH)
        and isinstance(answer.citation_ids, tuple)
        and all(isinstance(citation_id, str) for citation_id in answer.citation_ids)
    )


def _bounded_final_text(value: object, maximum: int) -> bool:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= maximum


def _scrub_final_answer(answer: FinalAnswer, known_quote_ids: set[str]) -> FinalAnswer:
    if not _well_formed_final_answer(answer):
        raise ValueError("final answer is malformed")
    valid: list[str] = []
    seen: set[str] = set()
    removed = False
    for citation_id in answer.citation_ids:
        if (
            not _valid_identifier(citation_id)
            or citation_id not in known_quote_ids
            or citation_id in seen
        ):
            removed = removed or citation_id not in seen
            continue
        seen.add(citation_id)
        valid.append(citation_id)
    uncertainty = answer.uncertainty
    if removed:
        warning = (
            "One or more final citations were removed because they lacked "
            "validated evidence."
        )
        separator = " " if uncertainty else ""
        available = _MAX_FINAL_UNCERTAINTY_LENGTH - len(separator) - len(warning)
        uncertainty = uncertainty[: max(0, available)].rstrip()
        uncertainty = f"{uncertainty}{separator if uncertainty else ''}{warning}"
    scrubbed = FinalAnswer(answer.answer, tuple(valid), uncertainty)
    if not _well_formed_final_answer(scrubbed):
        return _minimal_final_answer(InitialReport("", "", (), ""), [])
    return scrubbed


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
    "ReadEvidence",
    "ResearchActionRejected",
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
