import hashlib
import json
from dataclasses import dataclass, replace

import pytest

import mast_retrieval.thin_controller as thin_controller
from mast_retrieval.thin_controller import (
    CandidateAssessment,
    CaseIdentity,
    ControllerLimits,
    ExpectedResearchInterruption,
    FinalAnswer,
    InitialReport,
    LeadBackend,
    LeadDecision,
    QuoteRecord,
    ResearchAssignment,
    ResearchReport,
    SearchEvent,
    SearchResult,
    SourcePassage,
    ThinResearchController,
    ThinRun,
    WorkerTools,
    sanitized_run_record,
)


class RecordingSearchBackend:
    def __init__(self, *, passage_text: str = "relevant evidence") -> None:
        self.passage_text = passage_text
        self.events: list[SearchEvent] = []

    def search(self, case: CaseIdentity, event: SearchEvent) -> SearchResult:
        self.events.append(event)
        return SearchResult(
            event=event,
            passages=(SourcePassage("d1", "p1", self.passage_text),),
        )


class ConflictingSearchBackend(RecordingSearchBackend):
    def search(self, case: CaseIdentity, event: SearchEvent) -> SearchResult:
        if event.original_query:
            return super().search(case, event)
        self.events.append(event)
        return SearchResult(
            event=event,
            passages=(
                SourcePassage(
                    "d1", "p1", "birthplace is Mbem plus conflicting source text"
                ),
            ),
        )


class InvalidIdentifierSearchBackend(RecordingSearchBackend):
    def search(self, case: CaseIdentity, event: SearchEvent) -> SearchResult:
        return SearchResult(
            event=event,
            passages=(SourcePassage("doc?secret=raw", "p1", self.passage_text),),
        )


class FailOnceSearchBackend(RecordingSearchBackend):
    def __init__(self) -> None:
        super().__init__(passage_text="birthplace is Mbem")
        self.worker_attempts = 0

    def search(self, case: CaseIdentity, event: SearchEvent) -> SearchResult:
        if not event.original_query:
            self.worker_attempts += 1
            if self.worker_attempts == 1:
                self.events.append(event)
                return SearchResult(
                    event=event,
                    passages=(
                        SourcePassage("phantom", "p1", "phantom source"),
                        SourcePassage("d1", "p1", "conflicting source"),
                    ),
                )
        return super().search(case, event)


class RecordingReaderBackend:
    def __init__(self, report: InitialReport) -> None:
        self.report = report
        self.seen_source_text = ""
        self.read_calls = 0
        self.document_read_calls = 0
        self.initial_inputs: list[tuple[CaseIdentity, SearchResult]] = []

    def read_initial(self, case: CaseIdentity, result: SearchResult) -> InitialReport:
        self.read_calls += 1
        self.initial_inputs.append((case, result))
        self.seen_source_text = "\n".join(item.text for item in result.passages)
        return self.report

    def read_document(
        self,
        case_identity: tuple[str, str],
        result: SearchResult,
        focused_question: str,
    ) -> tuple[QuoteRecord, ...]:
        self.document_read_calls += 1
        del case_identity, focused_question
        return tuple(
            QuoteRecord(
                f"worker-{result.event.search_query_sha256[:8]}",
                passage.document_id,
                passage.passage_id,
                "birthplace is Mbem",
                "worker observation",
            )
            for passage in result.passages
        )


class InvalidDocumentReadReaderBackend(RecordingReaderBackend):
    def __init__(self, report: InitialReport, *, failing_objective: str) -> None:
        super().__init__(report)
        self.failing_objective = failing_objective

    def read_document(
        self,
        case_identity: tuple[str, str],
        result: SearchResult,
        focused_question: str,
    ) -> tuple[QuoteRecord, ...]:
        if focused_question == self.failing_objective:
            self.document_read_calls += 1
            raise ExpectedResearchInterruption(
                "reader returned invalid evidence",
                reason_code="reader_output_invalid",
            )
        return super().read_document(case_identity, result, focused_question)


class ScriptedLead:
    def __init__(self, decisions: tuple[LeadDecision, ...]) -> None:
        self.decisions = list(decisions)
        self.received_initial: InitialReport | None = None
        self.received_reports: list[tuple[ResearchReport, ...]] = []
        self.remaining_searches: list[int] = []

    def decide(
        self,
        case: CaseIdentity,
        initial: InitialReport,
        reports: tuple[ResearchReport, ...],
        remaining_searches: int,
    ) -> LeadDecision:
        del case
        self.received_initial = initial
        self.received_reports.append(reports)
        self.remaining_searches.append(remaining_searches)
        if not self.decisions:
            raise AssertionError("scripted lead ran out of decisions")
        return self.decisions.pop(0)


class ScriptedResearcher:
    def __init__(
        self,
        *,
        worker_queries: dict[str, tuple[str, ...]],
        worker_searches: int,
        fabricated_quote: str | None = None,
        duplicate_quote_id: str | None = None,
    ) -> None:
        self.worker_queries = worker_queries
        self.worker_searches = worker_searches
        self.fabricated_quote = fabricated_quote
        self.duplicate_quote_id = duplicate_quote_id
        self.mutate_report_identity: str | None = None
        self.omit_report_quotes = False
        self.assignment_ids: list[str] = []
        self.received_assignments: list[ResearchAssignment] = []
        self.raise_on_assignment: str | None = None
        self.retry_failed_search = False
        self.repeat_reads = 0

    def research(
        self,
        case_identity: tuple[str, str],
        assignment: ResearchAssignment,
        tools: WorkerTools,
    ) -> ResearchReport:
        if assignment.assignment_id == self.raise_on_assignment:
            raise ExpectedResearchInterruption(
                "expected provider interruption", reason_code="provider_timeout"
            )
        self.assignment_ids.append(assignment.assignment_id)
        self.received_assignments.append(assignment)
        queries = self.worker_queries.get(assignment.assignment_id, ())
        quotes: list[QuoteRecord] = []
        for query in queries[: self.worker_searches]:
            try:
                result = tools.search(query, purpose=assignment.objective)
            except ValueError:
                if not self.retry_failed_search:
                    raise
                result = tools.search(query, purpose=assignment.objective)
            quotes.extend(tools.read(result, focused_question=assignment.objective))
            for _ in range(self.repeat_reads):
                tools.read(result, focused_question=assignment.objective)
        if self.fabricated_quote is not None:
            quotes.append(
                QuoteRecord(
                    "fabricated",
                    "d1",
                    "p1",
                    self.fabricated_quote,
                    "fabricated",
                )
            )
        if self.duplicate_quote_id is not None:
            duplicate = QuoteRecord(
                self.duplicate_quote_id,
                "d1",
                "p1",
                "birthplace is Mbem",
                "duplicate",
            )
            quotes.extend((duplicate, duplicate))
        qid, question_sha256 = case_identity
        if self.mutate_report_identity == "qid":
            qid = "different-case"
        elif self.mutate_report_identity == "question_sha256":
            question_sha256 = "0" * 64
        return ResearchReport(
            qid=qid,
            case_question_sha256=question_sha256,
            assignment_id=assignment.assignment_id,
            wave_index=assignment.wave_index,
            quotes=() if self.omit_report_quotes else tuple(quotes),
            candidates=("candidate",),
            contradictions=(),
            assumptions=(),
            uncertainty=(),
            queries_tried=(),
            document_ids=(),
            remaining_gap="",
            searches_used=0,
        )


class CandidateLinkedResearcher(ScriptedResearcher):
    def __init__(self, *args, conflict: bool = False, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        self.conflict = conflict

    def research(self, case_identity, assignment, tools):  # type: ignore[no-untyped-def]
        report = super().research(case_identity, assignment, tools)
        quote_ids = tuple(quote.quote_id for quote in report.quotes)
        assessment = CandidateAssessment(
            candidate="candidate",
            support_quote_ids=() if self.conflict else quote_ids,
            conflict_quote_ids=quote_ids if self.conflict else (),
            rationale="The source evidence is linked to this candidate.",
        )
        return replace(report, candidate_assessments=(assessment,))


class DistinctEvidenceSearchBackend(RecordingSearchBackend):
    def search(self, case: CaseIdentity, event: SearchEvent) -> SearchResult:
        if event.original_query:
            return super().search(case, event)
        self.events.append(event)
        suffix = event.search_query_sha256[:8]
        return SearchResult(
            event=event,
            passages=(SourcePassage(f"d-{suffix}", f"p-{suffix}", self.passage_text),),
        )


class RecordingFinalizer:
    def __init__(self) -> None:
        self.calls = 0
        self.received_reports: tuple[ResearchReport, ...] = ()
        self.stop_reasons: list[str] = []
        self.lead_decisions: list[LeadDecision | None] = []
        self.raise_expected = False
        self.return_invalid = False
        self.return_empty = False
        self.citation_ids: tuple[str, ...] = ()
        self.uncertainty = "uncertain"
        self.interruption_codes: list[str] = []

    def finalize(
        self,
        case: CaseIdentity,
        initial: InitialReport,
        reports: tuple[ResearchReport, ...],
        stop_reason: str,
        lead_decision: LeadDecision | None = None,
    ) -> FinalAnswer:
        del case, initial
        self.calls += 1
        self.received_reports = reports
        self.stop_reasons.append(stop_reason)
        self.lead_decisions.append(lead_decision)
        if self.raise_expected:
            raise ExpectedResearchInterruption(
                "expected finalizer interruption", reason_code="finalizer_timeout"
            )
        if self.return_invalid:
            return object()  # type: ignore[return-value]
        if self.return_empty:
            return FinalAnswer("  ", self.citation_ids, "\t")
        return FinalAnswer("best available answer", self.citation_ids, self.uncertainty)


class CitationFinalizer(RecordingFinalizer):
    def finalize(
        self,
        case: CaseIdentity,
        initial: InitialReport,
        reports: tuple[ResearchReport, ...],
        stop_reason: str,
        lead_decision: LeadDecision | None = None,
    ) -> FinalAnswer:
        del case
        self.calls += 1
        self.received_reports = reports
        self.stop_reasons.append(stop_reason)
        self.lead_decisions.append(lead_decision)
        worker_quote = reports[0].quotes[0].quote_id if reports else "missing"
        return FinalAnswer(
            "answer",
            (
                initial.quotes[0].quote_id,
                worker_quote,
                "made-up",
                initial.quotes[0].quote_id,
            ),
            self.uncertainty,
        )


class InterruptingLead:
    def decide(
        self,
        case: CaseIdentity,
        initial: InitialReport,
        reports: tuple[ResearchReport, ...],
        remaining_searches: int,
    ) -> LeadDecision:
        del case, initial, reports, remaining_searches
        raise ExpectedResearchInterruption("expected lead interruption")


class ReadTwiceResearcher:
    def __init__(self) -> None:
        self.calls = 0

    def research(
        self,
        case_identity: tuple[str, str],
        assignment: ResearchAssignment,
        tools: WorkerTools,
    ) -> ResearchReport:
        self.calls += 1
        result = tools.search("read-budget-search", purpose=assignment.objective)
        tools.read(result, focused_question="first focused read")
        tools.read(result, focused_question="second focused read")
        qid, question_sha256 = case_identity
        return ResearchReport(
            qid=qid,
            case_question_sha256=question_sha256,
            assignment_id=assignment.assignment_id,
            wave_index=assignment.wave_index,
            quotes=(),
            candidates=(),
            contradictions=(),
            assumptions=(),
            uncertainty=(),
            queries_tried=(),
            document_ids=(),
            remaining_gap="",
            searches_used=0,
        )


class LongTextResearcher(ScriptedResearcher):
    def research(
        self,
        case_identity: tuple[str, str],
        assignment: ResearchAssignment,
        tools: WorkerTools,
    ) -> ResearchReport:
        report = super().research(case_identity, assignment, tools)
        return replace(
            report,
            candidates=("candidate-one " * 2_000, "candidate-two " * 2_000, 7),  # type: ignore[arg-type]
            uncertainty=("uncertainty-one " * 300, "uncertainty-two " * 300, None),  # type: ignore[arg-type]
        )


@dataclass
class Harness:
    case: CaseIdentity
    controller: ThinResearchController
    search: RecordingSearchBackend
    reader: RecordingReaderBackend
    lead: LeadBackend | None
    researcher: ScriptedResearcher
    finalizer: RecordingFinalizer


def make_harness(
    *,
    lead_decisions: tuple[LeadDecision, ...] | None = None,
    lead: LeadBackend | None = None,
    worker_queries: dict[str, tuple[str, ...]] | None = None,
    worker_searches: int = 1,
    limits: ControllerLimits | None = None,
    search: RecordingSearchBackend | None = None,
    reader: RecordingReaderBackend | None = None,
    researchers_per_wave: int = 3,
    fabricated_quote: str | None = None,
    duplicate_quote_id: str | None = None,
    raw_sentinel: str | None = None,
    question: str = "где родился музыкант?",
) -> Harness:
    case = CaseIdentity.from_text(
        qid="ru-10",
        language="russian",
        question=question,
    )
    if search is None:
        passage_text = "birthplace is Mbem"
        if raw_sentinel is not None:
            passage_text = f"{raw_sentinel} {passage_text}"
        search = RecordingSearchBackend(passage_text=passage_text)
    if reader is None:
        reader = RecordingReaderBackend(
            initial_report(case, quote="birthplace is Mbem")
        )
    if worker_queries is None:
        worker_queries = {"a": ("worker query",)}
    if lead is None:
        lead = ScriptedLead(
            lead_decisions
            or (
                LeadDecision.research(
                    assignments=(ResearchAssignment("a", 1, "Find evidence", ()),),
                    unresolved_gaps=("evidence",),
                ),
                LeadDecision.finalize(unresolved_gaps=()),
            )
        )
    researcher = ScriptedResearcher(
        worker_queries=worker_queries,
        worker_searches=worker_searches,
        fabricated_quote=fabricated_quote,
        duplicate_quote_id=duplicate_quote_id,
    )
    finalizer = RecordingFinalizer()
    controller = ThinResearchController(
        search=search,
        reader=reader,
        lead=lead,
        researcher=researcher,
        finalizer=finalizer,
        limits=limits or ControllerLimits(),
        researchers_per_wave=researchers_per_wave,
    )
    return Harness(case, controller, search, reader, lead, researcher, finalizer)


def research_decision(assignment_id: str, *, wave: int, objective: str) -> LeadDecision:
    return LeadDecision.research(
        assignments=(ResearchAssignment(assignment_id, wave, objective, ()),),
        unresolved_gaps=(objective,),
    )


class AlwaysResearchLead:
    def __init__(self) -> None:
        self.wave = 0

    def decide(
        self,
        case: CaseIdentity,
        initial: InitialReport,
        reports: tuple[ResearchReport, ...],
        remaining_searches: int,
    ) -> LeadDecision:
        del case, initial, reports, remaining_searches
        self.wave += 1
        return research_decision(
            f"wave-{self.wave}",
            wave=self.wave,
            objective="Keep researching",
        )


def initial_report(
    case: CaseIdentity, *, quote: str = "relevant evidence"
) -> InitialReport:
    return InitialReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        quotes=(QuoteRecord("q1", "d1", "p1", quote, "relevant observation"),),
        summary="Compact initial evidence.",
    )


def test_round_zero_uses_exact_original_source_language_query() -> None:
    question = "  संगीतकार का जन्म कहाँ हुआ था?  "
    case = CaseIdentity.from_text(qid="hi-1", language="hindi", question=question)
    search = RecordingSearchBackend()
    reader = RecordingReaderBackend(initial_report(case))
    controller = ThinResearchController(search=search, reader=reader)

    report = controller.run_initial(case)

    assert [event.query for event in search.events] == [question]
    assert search.events[0].original_query is True
    assert search.events[0].wave_index == 0
    assert report.case_question_sha256 == case.question_sha256


def test_stale_question_hash_fails_before_reader_is_called() -> None:
    search = RecordingSearchBackend()
    reader = RecordingReaderBackend(
        InitialReport(
            qid="en-1",
            case_question_sha256="0" * 64,
            quotes=(QuoteRecord("q1", "d1", "p1", "relevant evidence", "evidence"),),
            summary="Compact initial evidence.",
        )
    )

    with pytest.raises(ValueError, match="question_sha256"):
        case = CaseIdentity(
            qid="en-1",
            language="english",
            question="Who?",
            question_sha256="0" * 64,
        )
        ThinResearchController(search=search, reader=reader).run_initial(case)

    assert search.events == []
    assert reader.read_calls == 0


def test_report_sink_receives_controller_accepted_enriched_report() -> None:
    harness = make_harness()
    accepted: list[ResearchReport] = []
    harness.controller.report_sink = accepted.append

    run = harness.controller.run(harness.case)

    assert accepted == list(run.reports)
    assert accepted[0].quotes
    assert accepted[0].searches_used == 1


def test_reader_sees_source_text_but_controller_retains_only_compact_report() -> None:
    sentinel = "RAW_DOCUMENT_SENTINEL decisive birthplace is Mbem"
    case = CaseIdentity.from_text(qid="ru-10", language="russian", question="где?")
    search = RecordingSearchBackend(passage_text=sentinel)
    reader = RecordingReaderBackend(
        InitialReport(
            qid=case.qid,
            case_question_sha256=case.question_sha256,
            quotes=(QuoteRecord("q1", "d1", "p1", "birthplace is Mbem", "birthplace"),),
            summary="The quoted birthplace is Mbem.",
        )
    )
    controller = ThinResearchController(search=search, reader=reader)

    report = controller.run_initial(case)

    assert sentinel in reader.seen_source_text
    assert sentinel not in repr(report)
    assert "birthplace is Mbem" in repr(report)


def test_lead_dispatches_multiple_generic_assignments() -> None:
    harness = make_harness(
        lead_decisions=(
            LeadDecision.research(
                assignments=(
                    ResearchAssignment("a", 1, "Find identity evidence", ()),
                    ResearchAssignment("b", 1, "Find date and location evidence", ()),
                ),
                unresolved_gaps=("identity", "date/location"),
            ),
            LeadDecision.finalize(unresolved_gaps=()),
        ),
        worker_queries={"a": ("identity",), "b": ("date/location",)},
    )

    result = harness.controller.run(harness.case)

    assert harness.researcher.assignment_ids == ["a", "b"]
    assert result.waves == 1
    assert {report.assignment_id for report in result.reports} == {"a", "b"}
    assert [report.queries_tried for report in result.reports] == [
        ("identity",),
        ("date/location",),
    ]
    assert all(report.document_ids == ("d1",) for report in result.reports)
    assert all(report.searches_used == 1 for report in result.reports)
    assert harness.case.question not in repr(harness.researcher.received_assignments)


def test_lead_can_open_another_wave_for_a_named_gap() -> None:
    search = DistinctEvidenceSearchBackend(passage_text="birthplace is Mbem")
    harness = make_harness(
        lead_decisions=(
            research_decision("a", wave=1, objective="Find the candidate"),
            research_decision("b", wave=2, objective="Verify the candidate's date"),
            LeadDecision.finalize(unresolved_gaps=()),
        ),
        worker_queries={"a": ("candidate search",), "b": ("candidate date",)},
        search=search,
    )
    researcher = CandidateLinkedResearcher(
        worker_queries=harness.researcher.worker_queries,
        worker_searches=1,
    )
    harness.researcher = researcher
    harness.controller.researcher = researcher

    result = harness.controller.run(harness.case)

    assert [report.wave_index for report in result.reports] == [1, 2]
    assert result.waves == 2
    assert result.stop_reason == "lead_finalized"


def test_search_ceiling_still_calls_finalizer_with_best_effort_reports() -> None:
    harness = make_harness(
        limits=ControllerLimits(max_total_searches=3, max_workers_per_wave=1),
        lead=AlwaysResearchLead(),
        worker_searches=1,
        worker_queries={"wave-1": ("one",), "wave-2": ("two",)},
    )

    result = harness.controller.run(harness.case)

    assert result.searches == 3
    assert result.stop_reason == "max_total_searches"
    assert harness.finalizer.calls == 1
    assert harness.finalizer.received_reports == result.reports
    assert result.answer.answer


def test_research_deadline_finalizes_initial_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    monkeypatch.setattr(thin_controller, "monotonic", lambda: clock[0])

    class SlowInitialReader(RecordingReaderBackend):
        def read_initial(
            self, case: CaseIdentity, result: SearchResult
        ) -> InitialReport:
            report = super().read_initial(case, result)
            clock[0] = 2.0
            return report

    case = CaseIdentity.from_text(
        qid="ru-10", language="russian", question="где родился музыкант?"
    )
    reader = SlowInitialReader(initial_report(case, quote="birthplace is Mbem"))
    harness = make_harness(
        limits=ControllerLimits(max_research_seconds=1.0),
        lead=AlwaysResearchLead(),
        reader=reader,
    )

    result = harness.controller.run(harness.case)

    assert result.stop_reason == "research_time_exhausted"
    assert result.searches == 1
    assert result.waves == 0
    assert len(result.initial_report.quotes) == 1
    assert harness.finalizer.stop_reasons == ["research_time_exhausted"]
    assert result.answer.answer


def test_research_deadline_retains_partial_worker_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    monkeypatch.setattr(thin_controller, "monotonic", lambda: clock[0])

    class SlowDocumentReader(RecordingReaderBackend):
        def read_document(
            self,
            case_identity: tuple[str, str],
            result: SearchResult,
            focused_question: str,
        ) -> tuple[QuoteRecord, ...]:
            quotes = super().read_document(case_identity, result, focused_question)
            clock[0] = 2.0
            return quotes

    case = CaseIdentity.from_text(
        qid="ru-10", language="russian", question="где родился музыкант?"
    )
    reader = SlowDocumentReader(initial_report(case, quote="birthplace is Mbem"))
    harness = make_harness(
        limits=ControllerLimits(max_research_seconds=1.0),
        lead=AlwaysResearchLead(),
        worker_queries={"wave-1": ("first query", "second query")},
        worker_searches=2,
        reader=reader,
    )

    result = harness.controller.run(harness.case)

    assert result.stop_reason == "research_time_exhausted"
    assert result.searches == 2
    assert result.waves == 1
    assert len(result.reports) == 1
    assert len(result.reports[0].quotes) == 1
    assert result.reports[0].queries_tried == ("first query",)
    assert harness.finalizer.received_reports == result.reports
    assert result.answer.answer


def test_expected_research_interruption_finalizes_completed_reports() -> None:
    harness = make_harness(
        lead_decisions=(
            LeadDecision.research(
                assignments=(
                    ResearchAssignment("a", 1, "Find evidence", ()),
                    ResearchAssignment("b", 1, "Find more evidence", ()),
                ),
                unresolved_gaps=("evidence",),
            ),
        ),
        worker_queries={"a": ("one",), "b": ("two",)},
    )
    harness.researcher.raise_on_assignment = "b"

    result = harness.controller.run(harness.case)

    assert [report.assignment_id for report in result.reports] == ["a", "b"]
    assert result.reports[-1].remaining_gap == "Find more evidence"
    assert result.reports[-1].uncertainty == (
        "Research ended before this assignment was synthesized: "
        "expected provider interruption",
    )
    assert result.interruption_codes == ("provider_timeout",)
    assert sanitized_run_record(result)["interruption_codes"] == ["provider_timeout"]
    assert result.stop_reason == "research_interrupted"
    assert harness.finalizer.calls == 1
    assert harness.finalizer.received_reports == result.reports


def test_invalid_reader_output_is_contained_to_one_assignment() -> None:
    objectives = {
        "a": "Find evidence",
        "b": "Read invalid document",
        "c": "Find independent evidence",
    }
    case = CaseIdentity.from_text(
        qid="en-10",
        language="english",
        question="Where was the artist born?",
    )
    reader = InvalidDocumentReadReaderBackend(
        initial_report(case, quote="birthplace is Mbem"),
        failing_objective=objectives["b"],
    )
    lead = ScriptedLead(
        (
            LeadDecision.research(
                assignments=tuple(
                    ResearchAssignment(assignment_id, 1, objective, ())
                    for assignment_id, objective in objectives.items()
                ),
                unresolved_gaps=("independent evidence",),
            ),
            LeadDecision.finalize(unresolved_gaps=()),
        )
    )
    search = RecordingSearchBackend(passage_text="birthplace is Mbem")
    researcher = ScriptedResearcher(
        worker_queries={
            "a": ("first independent query",),
            "b": ("invalid reader query",),
            "c": ("second independent query",),
        },
        worker_searches=1,
    )
    finalizer = RecordingFinalizer()
    controller = ThinResearchController(
        search=search,
        reader=reader,
        lead=lead,
        researcher=researcher,
        finalizer=finalizer,
    )

    result = controller.run(case)

    assert [report.assignment_id for report in result.reports] == ["a", "b", "c"]
    assert result.reports[0].quotes
    assert result.reports[1].quotes == ()
    assert result.reports[1].uncertainty == (
        "Research ended before this assignment was synthesized: "
        "reader returned invalid evidence",
    )
    assert result.reports[2].quotes
    assert result.interruption_codes == ("reader_output_invalid",)
    assert result.stop_reason == "lead_finalized"
    assert reader.document_read_calls == 3
    assert finalizer.received_reports == result.reports


def test_expected_lead_interruption_finalizes_retained_reports() -> None:
    harness = make_harness(lead=InterruptingLead())

    result = harness.controller.run(harness.case)

    assert result.reports == ()
    assert result.stop_reason == "lead_interrupted"
    assert result.answer.answer
    assert harness.finalizer.stop_reasons == ["lead_interrupted"]


def test_expected_finalizer_interruption_returns_minimal_answer() -> None:
    harness = make_harness()
    harness.finalizer.raise_expected = True

    result = harness.controller.run(harness.case)

    assert result.answer.answer.startswith("Best-effort")
    assert "Final English synthesis was unavailable" in result.answer.uncertainty
    assert result.interruption_codes == ("finalizer_timeout",)


def test_finalizer_backend_interruption_codes_are_persisted() -> None:
    harness = make_harness()
    harness.finalizer.interruption_codes.append("provider_timeout")

    result = harness.controller.run(harness.case)

    assert result.interruption_codes == ("provider_timeout",)
    assert sanitized_run_record(result)["interruption_codes"] == ["provider_timeout"]


def test_empty_finalizer_fields_return_minimal_answer() -> None:
    harness = make_harness()
    harness.finalizer.return_empty = True

    result = harness.controller.run(harness.case)

    assert result.answer.answer.startswith("Best-effort")
    assert result.answer.uncertainty.startswith(
        "Final English synthesis was unavailable"
    )


@pytest.mark.parametrize("failure", ["empty", "interrupted"])
def test_oversized_retained_text_cannot_break_minimal_final_answer(
    failure: str,
) -> None:
    harness = make_harness()
    researcher = LongTextResearcher(
        worker_queries={"a": ("worker query",)},
        worker_searches=1,
    )
    harness.researcher = researcher
    harness.controller.researcher = researcher
    if failure == "empty":
        harness.finalizer.return_empty = True
    else:
        harness.finalizer.raise_expected = True

    result = harness.controller.run(harness.case)

    assert result.answer.answer.startswith("Best-effort")
    assert result.answer.answer.strip()
    assert result.answer.uncertainty.strip()
    assert len(result.answer.answer) <= 16_384
    assert len(result.answer.uncertainty) <= 2_048


def test_invalid_finalizer_returns_minimal_answer() -> None:
    harness = make_harness()
    harness.finalizer.return_invalid = True

    result = harness.controller.run(harness.case)

    assert result.answer.answer.startswith("Best-effort")
    assert result.answer.citation_ids == ()


def test_final_citations_are_deduplicated_and_scrubbed_to_valid_evidence() -> None:
    harness = make_harness()
    finalizer = CitationFinalizer()
    harness.finalizer = finalizer
    harness.controller.finalizer = finalizer

    result = harness.controller.run(harness.case)

    assert result.answer.citation_ids == (
        "q1",
        result.reports[0].quotes[0].quote_id,
    )
    assert "removed" in result.answer.uncertainty


def test_citation_warning_preserves_uncertainty_limit_at_exact_boundary() -> None:
    harness = make_harness()
    finalizer = CitationFinalizer()
    finalizer.uncertainty = "u" * 2_048
    finalizer.citation_ids = ("unknown-citation",)
    harness.finalizer = finalizer
    harness.controller.finalizer = finalizer

    result = harness.controller.run(harness.case)

    warning = (
        "One or more final citations were removed because they lacked "
        "validated evidence."
    )
    assert len(result.answer.uncertainty) <= 2_048
    assert result.answer.uncertainty.endswith(warning)
    assert result.answer.uncertainty.strip()


def test_repeated_document_read_is_deduplicated_stably() -> None:
    harness = make_harness()
    harness.researcher.repeat_reads = 1

    result = harness.controller.run(harness.case)

    assert result.reports[0].reads_used == 2
    assert harness.reader.document_read_calls == 1


def test_cached_read_tool_invocations_still_hit_local_ceiling() -> None:
    harness = make_harness(limits=ControllerLimits(max_reads_per_assignment=2))
    harness.researcher.repeat_reads = 5

    result = harness.controller.run(harness.case)

    assert result.stop_reason == "document_reads_exhausted"
    assert harness.reader.document_read_calls == 1
    assert result.reads == 3
    assert result.reader_backend_calls == 2
    assert result.read_cache_hits == 1


def test_mandatory_initial_reader_call_consumes_total_read_budget() -> None:
    harness = make_harness(
        limits=ControllerLimits(max_total_reads=1),
    )

    result = harness.controller.run(harness.case)

    assert result.reads == 1
    assert result.stop_reason == "document_reads_exhausted"
    assert harness.reader.read_calls == 1
    assert harness.reader.document_read_calls == 0


def test_cross_worker_cache_hit_is_retained_as_a_quote_reference() -> None:
    harness = make_harness(
        researchers_per_wave=2,
        lead_decisions=(
            LeadDecision.research(
                assignments=(
                    ResearchAssignment("a", 1, "same focused gap", ()),
                    ResearchAssignment("b", 1, "same focused gap", ()),
                ),
                unresolved_gaps=("gap",),
            ),
            LeadDecision.finalize(unresolved_gaps=()),
        ),
        worker_queries={"a": ("one",), "b": ("two",)},
    )

    result = harness.controller.run(harness.case)

    assert harness.reader.document_read_calls == 1
    assert result.reports[0].quotes
    assert result.reports[1].quotes == ()
    assert result.reports[1].quote_refs == (result.reports[0].quotes[0].quote_id,)
    assert result.reports[1].reads_used == 1


def test_repeated_evidence_from_distinct_reads_becomes_quote_reference() -> None:
    harness = make_harness(
        researchers_per_wave=2,
        lead_decisions=(
            LeadDecision.research(
                assignments=(
                    ResearchAssignment("a", 1, "first focused gap", ()),
                    ResearchAssignment("b", 1, "second focused gap", ()),
                ),
                unresolved_gaps=("gap",),
            ),
            LeadDecision.finalize(unresolved_gaps=()),
        ),
        worker_queries={"a": ("one",), "b": ("two",)},
    )
    repeated = harness.reader.report.quotes
    harness.reader.read_document = lambda *_args, **_kwargs: repeated  # type: ignore[method-assign]

    result = harness.controller.run(harness.case)

    assert all(report.quotes == () for report in result.reports)
    assert all(report.quote_refs == ("q1",) for report in result.reports)


def test_metadata_only_quote_variant_becomes_reference() -> None:
    harness = make_harness()
    original = harness.reader.report.quotes[0]
    metadata_variant = replace(
        original,
        section_context="a different bounded context rendering",
    )
    harness.reader.read_document = lambda *_args, **_kwargs: (metadata_variant,)  # type: ignore[method-assign]

    result = harness.controller.run(harness.case)

    assert result.reports[0].quotes == ()
    assert result.reports[0].quote_refs == (original.quote_id,)


def test_duplicate_quote_id_rejects_changed_fact_or_uncertainty() -> None:
    for change in ({"uncertainty": "different"}, {"fact_id": "different"}):
        harness = make_harness()
        original = harness.reader.report.quotes[0]
        variant = replace(original, **change)
        harness.reader.read_document = (  # type: ignore[method-assign]
            lambda *_args, _variant=variant, **_kwargs: (_variant,)
        )

        with pytest.raises(ValueError, match="duplicate quote ID"):
            harness.controller.run(harness.case)


def test_context_boundary_normalizes_whitespace_but_round_zero_stays_exact() -> None:
    question = "  Who?\u2003"
    harness = make_harness(
        question=question,
        lead_decisions=(
            LeadDecision.research(
                assignments=(ResearchAssignment("a", 1, "Who?", ()),),
                unresolved_gaps=("evidence",),
            ),
        ),
    )

    with pytest.raises(ValueError, match="original question"):
        harness.controller.run(harness.case)

    assert harness.search.events[0].query == question
    assert harness.researcher.assignment_ids == []


def test_document_read_allowance_exhaustion_finalizes_best_effort() -> None:
    harness = make_harness(limits=ControllerLimits(max_reads_per_assignment=1))
    harness.researcher = ReadTwiceResearcher()  # type: ignore[assignment]
    harness.controller.researcher = harness.researcher

    result = harness.controller.run(harness.case)

    assert result.stop_reason == "document_reads_exhausted"
    assert harness.reader.document_read_calls == 1
    assert harness.finalizer.calls == 1


def test_search_event_retains_bounded_worker_purpose() -> None:
    harness = make_harness()

    harness.controller.run(harness.case)

    assert harness.search.events[1].purpose == "Find evidence"
    assert harness.case.question not in harness.search.events[1].purpose


def test_controller_limits_have_a_bounded_per_assignment_search_default() -> None:
    assert ControllerLimits().max_total_searches == 100
    assert ControllerLimits().max_searches_per_assignment == 3
    assert ControllerLimits().max_research_waves == 10
    assert ControllerLimits().max_total_reads == 160


def test_later_waves_keep_full_focused_researcher_capacity() -> None:
    class ThreeAssignmentLead:
        wave = 0

        def decide(self, _case, _initial, _reports, remaining_searches):
            if remaining_searches == 0:
                return LeadDecision.finalize(unresolved_gaps=())
            self.wave += 1
            return LeadDecision.research(
                assignments=tuple(
                    ResearchAssignment(
                        f"wave-{self.wave}-{index}",
                        self.wave,
                        "Find evidence",
                        (),
                    )
                    for index in range(1, 4)
                ),
                unresolved_gaps=("Find evidence",),
            )

    queries = {
        f"wave-{wave}-{index}": (f"query-{wave}-{index}",)
        for wave in range(1, 11)
        for index in range(1, 4)
    }
    harness = make_harness(
        limits=ControllerLimits(
            max_research_waves=10,
            max_workers_per_wave=3,
        ),
        lead=ThreeAssignmentLead(),
        worker_searches=1,
        worker_queries=queries,
        search=DistinctEvidenceSearchBackend(passage_text="birthplace is Mbem"),
    )

    result = harness.controller.run(harness.case)

    assert result.waves == 10
    assert result.searches == 31  # round zero + three searches in each wave
    assert harness.researcher.assignment_ids == [
        f"wave-{wave}-{index}"
        for wave in range(1, 11)
        for index in range(1, 4)
    ]


def test_wave_ceiling_finalizes_best_effort_before_more_research() -> None:
    harness = make_harness(
        limits=ControllerLimits(
            max_total_searches=40,
            max_research_waves=2,
            max_workers_per_wave=1,
        ),
        lead=AlwaysResearchLead(),
        worker_searches=1,
        worker_queries={"wave-1": ("one",), "wave-2": ("two",)},
    )

    result = harness.controller.run(harness.case)

    assert result.searches == 3
    assert result.waves == 2
    assert result.stop_reason == "max_research_waves"
    assert harness.finalizer.calls == 1
    assert harness.finalizer.received_reports == result.reports


def test_wave_ceiling_gives_lead_final_review_of_last_wave() -> None:
    decisions = (
        research_decision("wave-1", wave=1, objective="First gap"),
        research_decision("wave-2", wave=2, objective="Second gap"),
        research_decision("wave-3", wave=3, objective="Third gap"),
        LeadDecision.finalize(
            unresolved_gaps=(),
            stop_basis="supported",
            selected_candidate="candidate",
            support_quote_ids=("q1",),
            comparison_rationale="Evidence identifies the target.",
        ),
    )
    harness = make_harness(
        lead_decisions=decisions,
        limits=ControllerLimits(max_research_waves=3, max_workers_per_wave=1),
        worker_queries={
            "wave-1": ("one",),
            "wave-2": ("two",),
            "wave-3": ("three",),
        },
        search=DistinctEvidenceSearchBackend(passage_text="birthplace is Mbem"),
    )

    result = harness.controller.run(harness.case)

    assert result.stop_reason == "max_research_waves"
    assert len(harness.lead.received_reports) == 4
    assert len(harness.lead.received_reports[-1]) == 3
    assert harness.lead.remaining_searches[-1] == 0
    assert harness.finalizer.lead_decisions[-1] == decisions[-1]


def test_two_waves_without_candidate_linked_evidence_stop_research() -> None:
    harness = make_harness(
        limits=ControllerLimits(
            max_total_searches=40,
            max_research_waves=3,
            max_workers_per_wave=1,
        ),
        lead=AlwaysResearchLead(),
        worker_searches=1,
        worker_queries={"wave-1": ("one",), "wave-2": ("two",)},
    )

    result = harness.controller.run(harness.case)

    assert result.stop_reason == "evidence_stagnation"
    assert result.waves == 2
    assert result.wave_new_candidate_evidence == (0, 0)
    assert harness.finalizer.calls == 1


@pytest.mark.parametrize("conflict", (False, True))
def test_new_candidate_linked_source_evidence_resets_stagnation(
    conflict: bool,
) -> None:
    search = DistinctEvidenceSearchBackend(passage_text="birthplace is Mbem")
    harness = make_harness(
        limits=ControllerLimits(
            max_total_searches=40,
            max_research_waves=3,
            max_workers_per_wave=1,
        ),
        lead=AlwaysResearchLead(),
        worker_searches=1,
        worker_queries={
            "wave-1": ("one",),
            "wave-2": ("two",),
            "wave-3": ("three",),
        },
        search=search,
    )
    researcher = CandidateLinkedResearcher(
        worker_queries=harness.researcher.worker_queries,
        worker_searches=1,
        conflict=conflict,
    )
    harness.researcher = researcher
    harness.controller.researcher = researcher

    result = harness.controller.run(harness.case)

    assert result.stop_reason == "max_research_waves"
    assert result.waves == 3
    assert result.wave_new_candidate_evidence == (1, 1, 1)


def test_new_validated_quotes_without_candidate_links_keep_research_open() -> None:
    harness = make_harness(
        limits=ControllerLimits(
            max_total_searches=40,
            max_research_waves=3,
            max_workers_per_wave=1,
        ),
        lead=AlwaysResearchLead(),
        worker_searches=1,
        worker_queries={
            "wave-1": ("one",),
            "wave-2": ("two",),
            "wave-3": ("three",),
        },
        search=DistinctEvidenceSearchBackend(passage_text="birthplace is Mbem"),
    )

    result = harness.controller.run(harness.case)

    assert result.stop_reason == "max_research_waves"
    assert result.waves == 3
    assert result.wave_new_candidate_evidence == (0, 0, 0)
    assert result.wave_new_source_evidence == (1, 1, 1)


def test_rephrased_observation_of_same_source_does_not_count_as_progress() -> None:
    harness = make_harness(
        limits=ControllerLimits(
            max_total_searches=40,
            max_research_waves=3,
            max_workers_per_wave=1,
        ),
        lead=AlwaysResearchLead(),
        worker_searches=1,
        worker_queries={"wave-1": ("one",), "wave-2": ("two",)},
    )
    researcher = CandidateLinkedResearcher(
        worker_queries=harness.researcher.worker_queries,
        worker_searches=1,
    )
    harness.researcher = researcher
    harness.controller.researcher = researcher

    result = harness.controller.run(harness.case)

    assert result.stop_reason == "evidence_stagnation"
    assert result.wave_new_candidate_evidence == (0, 0)


def test_invalid_total_search_limit_fails_before_round_zero() -> None:
    harness = make_harness(limits=ControllerLimits(max_total_searches=0))

    with pytest.raises(ValueError, match="max_total_searches"):
        harness.controller.run(harness.case)

    assert harness.search.events == []


def test_runtime_rejects_unbounded_or_unsafe_source_identifiers() -> None:
    harness = make_harness(search=InvalidIdentifierSearchBackend())

    with pytest.raises(ValueError, match="invalid source passage ID"):
        harness.controller.run(harness.case)


def test_assignment_search_exhaustion_finalizes_without_throwing() -> None:
    harness = make_harness(
        limits=ControllerLimits(
            max_total_searches=10,
            max_workers_per_wave=1,
            max_searches_per_assignment=2,
        ),
        worker_queries={"a": ("one", "two", "three")},
        worker_searches=3,
    )

    result = harness.controller.run(harness.case)

    assert result.searches == 3
    assert result.stop_reason == "research_exhausted"
    assert harness.finalizer.calls == 1


def test_zero_progress_research_finalizes_normally() -> None:
    harness = make_harness(
        lead_decisions=(
            research_decision("a", wave=1, objective="Find evidence"),
            LeadDecision.finalize(unresolved_gaps=("evidence",)),
        ),
        worker_queries={},
        worker_searches=1,
    )

    result = harness.controller.run(harness.case)

    assert result.searches == 1
    assert result.stop_reason == "lead_finalized"
    assert harness.finalizer.calls == 1


def test_lead_stop_basis_and_gaps_reach_finalizer_and_run_record() -> None:
    decision = LeadDecision.finalize(
        unresolved_gaps=("The distance clue remains unresolved.",),
        stop_basis="best_effort_no_promising_search",
        selected_candidate="The Aspen Institute",
        comparison_rationale="No focused search has clear expected value.",
    )
    harness = make_harness(lead_decisions=(decision,))

    result = harness.controller.run(harness.case)

    assert harness.finalizer.lead_decisions == [decision]
    assert result.lead_stop_basis == "best_effort_no_promising_search"
    assert result.unresolved_gaps == ("The distance clue remains unresolved.",)


def test_zero_query_assignment_does_not_cancel_independent_assignment() -> None:
    harness = make_harness(
        researchers_per_wave=2,
        lead_decisions=(
            LeadDecision.research(
                assignments=(
                    ResearchAssignment("a", 1, "Already resolved", ()),
                    ResearchAssignment("b", 1, "Find independent evidence", ()),
                ),
                unresolved_gaps=("independent evidence",),
            ),
            LeadDecision.finalize(unresolved_gaps=()),
        ),
        worker_queries={"b": ("independent query",)},
        worker_searches=1,
    )

    result = harness.controller.run(harness.case)

    assert harness.researcher.assignment_ids == ["a", "b"]
    assert result.searches == 2
    assert result.stop_reason == "lead_finalized"


def test_initial_reader_interruption_returns_terminal_best_effort_result() -> None:
    harness = make_harness()

    def interrupt_initial(*_args: object, **_kwargs: object) -> InitialReport:
        raise ExpectedResearchInterruption(
            "reader unavailable", reason_code="reader_timeout"
        )

    harness.reader.read_initial = interrupt_initial  # type: ignore[method-assign]
    harness.finalizer.interruption_codes.append("provider_timeout")

    result = harness.controller.run(harness.case)

    assert result.stop_reason == "initial_reader_interrupted"
    assert result.searches == 1
    assert result.reports == ()
    assert harness.finalizer.calls == 1
    assert result.interruption_codes == ("reader_timeout", "provider_timeout")


def test_initial_reader_failure_retains_diagnostic_categories() -> None:
    harness = make_harness()
    harness.reader.interruption_codes = [  # type: ignore[attr-defined]
        "reader_output_invalid",
        "reader_invalid_schema_validation_failed",
    ]

    def interrupt_initial(*_args: object, **_kwargs: object) -> InitialReport:
        raise ExpectedResearchInterruption(
            "reader returned invalid evidence", reason_code="reader_output_invalid"
        )

    harness.reader.read_initial = interrupt_initial  # type: ignore[method-assign]

    result = harness.controller.run(harness.case)

    assert result.stop_reason == "initial_reader_interrupted"
    assert result.interruption_codes == (
        "reader_output_invalid",
        "reader_invalid_schema_validation_failed",
    )


def test_initial_search_interruption_is_not_mislabeled_as_reader_failure() -> None:
    harness = make_harness()

    def interrupt_search(*_args: object, **_kwargs: object) -> SearchResult:
        raise ExpectedResearchInterruption("retrieval unavailable")

    harness.search.search = interrupt_search  # type: ignore[method-assign]

    result = harness.controller.run(harness.case)

    assert result.stop_reason == "initial_search_interrupted"
    assert result.searches == 1
    assert result.reads == 0
    assert result.reader_backend_calls == 0
    assert result.reports == ()
    assert harness.finalizer.calls == 1


def test_sanitized_run_record_contains_identity_and_usage_but_no_raw_text() -> None:
    harness = make_harness(raw_sentinel="PRIVATE_RAW_SENTINEL")
    run = harness.controller.run(harness.case)

    record = sanitized_run_record(run)
    encoded = json.dumps(record, ensure_ascii=False, sort_keys=True)

    assert record["qid"] == hashlib.sha256(harness.case.qid.encode()).hexdigest()
    assert record["question_sha256"] == harness.case.question_sha256
    assert record["schema"] == "mast-thin-controller-run-v1"
    assert record["assignment_ids"] == [hashlib.sha256(b"a").hexdigest()]
    assert record["quote_ids"] == [
        hashlib.sha256(b"q1").hexdigest(),
        hashlib.sha256(run.reports[0].quotes[0].quote_id.encode()).hexdigest(),
    ]
    assert record["document_ids"] == [hashlib.sha256(b"d1").hexdigest()]
    assert record["searches"] == run.searches
    assert record["stop_reason"] == run.stop_reason
    assert "PRIVATE_RAW_SENTINEL" not in encoded
    assert harness.case.question not in encoded


def test_sanitized_run_record_hashes_every_opaque_identifier() -> None:
    sentinel = "PRIVATE_RAW_SENTINEL"
    initial = InitialReport(
        qid=sentinel,
        case_question_sha256="0" * 64,
        quotes=(QuoteRecord(sentinel, sentinel, sentinel, "evidence", "observation"),),
        summary="summary",
    )
    report = ResearchReport(
        qid=sentinel,
        case_question_sha256="0" * 64,
        assignment_id=sentinel,
        wave_index=1,
        quotes=initial.quotes,
        candidates=(),
        contradictions=(),
        assumptions=(),
        uncertainty=(),
        queries_tried=(),
        document_ids=(sentinel,),
        remaining_gap="",
        searches_used=0,
    )
    run = ThinRun(
        qid=sentinel,
        question_sha256="0" * 64,
        initial_report=initial,
        reports=(report,),
        answer=FinalAnswer("answer", (sentinel,), "uncertain"),
        stop_reason="done",
        searches=1,
        waves=1,
    )

    encoded = json.dumps(sanitized_run_record(run), sort_keys=True)

    assert sentinel not in encoded


def test_host_replaces_report_quotes_with_worker_reader_quotes() -> None:
    harness = make_harness()
    harness.researcher.omit_report_quotes = True

    result = harness.controller.run(harness.case)

    assert len(result.reports) == 1
    assert result.reports[0].quotes
    assert result.reports[0].quotes[0].exact_quote == "birthplace is Mbem"
    assert result.reports[0].quotes[0].quote_id.startswith("worker-")


def test_conflicting_source_content_for_same_ids_fails_closed() -> None:
    harness = make_harness(
        search=ConflictingSearchBackend(passage_text="birthplace is Mbem")
    )

    with pytest.raises(ValueError, match="conflicting source passage"):
        harness.controller.run(harness.case)


def test_controller_rejects_duplicate_assignment_ids_across_waves() -> None:
    harness = make_harness(
        lead_decisions=(
            research_decision("a", wave=99, objective="Find evidence"),
            research_decision("a", wave=-5, objective="Verify evidence"),
        ),
        worker_queries={"a": ("one",)},
    )

    with pytest.raises(ValueError, match="assignment ID"):
        harness.controller.run(harness.case)


def test_controller_owns_sequential_wave_numbers() -> None:
    harness = make_harness(
        lead_decisions=(
            research_decision("a", wave=99, objective="Find evidence"),
            research_decision("b", wave=-5, objective="Verify evidence"),
            LeadDecision.finalize(unresolved_gaps=()),
        ),
        worker_queries={"a": ("one",), "b": ("two",)},
    )

    result = harness.controller.run(harness.case)

    assert [report.wave_index for report in result.reports] == [1, 2]
    assert [event.wave_index for event in harness.search.events[1:]] == [1, 2]


@pytest.mark.parametrize(
    "assignment",
    (
        ResearchAssignment("", 1, "Find evidence", ()),
        ResearchAssignment("a", 1, "", ()),
    ),
)
def test_controller_rejects_blank_assignment_identity_or_objective(
    assignment: ResearchAssignment,
) -> None:
    harness = make_harness(
        lead_decisions=(
            LeadDecision.research(assignments=(assignment,), unresolved_gaps=()),
        )
    )

    with pytest.raises(ValueError, match="assignment"):
        harness.controller.run(harness.case)


def test_assignment_context_must_be_accepted_evidence_before_research() -> None:
    fabricated = QuoteRecord(
        "fabricated-context",
        "d1",
        "p1",
        "birthplace is Mbem",
        "fabricated context",
    )
    harness = make_harness(
        lead_decisions=(
            LeadDecision.research(
                assignments=(
                    ResearchAssignment("a", 1, "Find evidence", (fabricated,)),
                ),
                unresolved_gaps=("evidence",),
            ),
        )
    )

    with pytest.raises(ValueError, match="accepted evidence"):
        harness.controller.run(harness.case)

    assert harness.researcher.assignment_ids == []


def test_lead_evidence_selection_must_reference_validated_quotes() -> None:
    harness = make_harness()
    original_research = harness.researcher.research

    def research_with_invalid_selection(
        case_identity: tuple[str, str],
        assignment: ResearchAssignment,
        tools: WorkerTools,
    ) -> ResearchReport:
        report = original_research(case_identity, assignment, tools)
        return replace(report, lead_quote_ids=("unvalidated-quote",))

    harness.researcher.research = research_with_invalid_selection  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="lead evidence selection"):
        harness.controller.run(harness.case)


def test_assignment_objective_cannot_copy_original_question() -> None:
    harness = make_harness()
    assignment = ResearchAssignment("a", 1, harness.case.question, ())
    harness.lead = ScriptedLead(
        (
            LeadDecision.research(
                assignments=(assignment,), unresolved_gaps=("evidence",)
            ),
        )
    )
    harness.controller.lead = harness.lead

    with pytest.raises(ValueError, match="original question"):
        harness.controller.run(harness.case)

    assert harness.researcher.assignment_ids == []


def test_clipped_assignment_can_be_dispatched_in_a_later_wave() -> None:
    harness = make_harness(
        researchers_per_wave=1,
        lead_decisions=(
            LeadDecision.research(
                assignments=(
                    ResearchAssignment("a", 1, "Find identity", ()),
                    ResearchAssignment("b", 1, "Find date", ()),
                ),
                unresolved_gaps=("identity", "date"),
            ),
            research_decision("b", wave=2, objective="Find date"),
            LeadDecision.finalize(unresolved_gaps=()),
        ),
        worker_queries={"a": ("identity",), "b": ("date",)},
    )

    result = harness.controller.run(harness.case)

    assert harness.researcher.assignment_ids == ["a", "b"]
    assert [report.assignment_id for report in result.reports] == ["a", "b"]


@pytest.mark.parametrize("mutation", ["qid", "question_sha256"])
def test_mismatched_case_identity_fails_closed(mutation: str) -> None:
    harness = make_harness()
    harness.researcher.mutate_report_identity = mutation

    with pytest.raises(ValueError, match="case identity"):
        harness.controller.run(harness.case)


def test_quote_not_contained_in_source_fails_closed() -> None:
    harness = make_harness(fabricated_quote="text absent from every passage")

    with pytest.raises(ValueError, match="quote.*source"):
        harness.controller.run(harness.case)


def test_repeated_normalized_query_finalizes_with_retained_evidence() -> None:
    harness = make_harness(
        lead_decisions=(
            LeadDecision.research(
                assignments=(
                    ResearchAssignment("a", 1, "Find evidence", ()),
                    ResearchAssignment("b", 1, "Find more evidence", ()),
                ),
                unresolved_gaps=("evidence",),
            ),
        ),
        worker_queries={"a": ("  Same   Query ",), "b": ("same query",)},
    )

    result = harness.controller.run(harness.case)

    assert result.stop_reason == "research_action_rejected"
    assert [report.assignment_id for report in result.reports] == ["a", "b"]
    assert harness.finalizer.calls == 1


def test_repeated_query_dedup_is_recoverable_after_unicode_normalization() -> None:
    harness = make_harness(
        lead_decisions=(
            LeadDecision.research(
                assignments=(
                    ResearchAssignment("a", 1, "Find evidence", ()),
                    ResearchAssignment("b", 1, "Find more evidence", ()),
                ),
                unresolved_gaps=("evidence",),
            ),
        ),
        worker_queries={
            "a": ("\u2003Straße\u00a0Query\u202f",),
            "b": (" STRASSE Query ",),
        },
    )

    result = harness.controller.run(harness.case)

    assert result.stop_reason == "research_action_rejected"
    assert harness.finalizer.calls == 1


def test_duplicate_quote_id_is_rejected() -> None:
    harness = make_harness(duplicate_quote_id="quote-1")

    with pytest.raises(ValueError, match="duplicate quote ID"):
        harness.controller.run(harness.case)


def test_failed_search_attempt_can_retry_without_phantom_state() -> None:
    search = FailOnceSearchBackend()
    harness = make_harness(
        search=search,
        worker_queries={"a": ("retry query",)},
    )
    harness.researcher.retry_failed_search = True

    result = harness.controller.run(harness.case)

    assert result.searches == 3
    assert result.reports[0].queries_tried == ("retry query", "retry query")
    assert result.reports[0].searches_used == 2
    assert search.worker_attempts == 2
    assert ("phantom", "p1") not in harness.controller._source_registry
    assert harness.controller._source_registry[("d1", "p1")].text == (
        "birthplace is Mbem"
    )


def test_single_and_multi_modes_share_identical_backends_and_initial_path() -> None:
    case = CaseIdentity.from_text(
        qid="ru-10",
        language="russian",
        question="где родился музыкант?",
    )
    search = RecordingSearchBackend(passage_text="birthplace is Mbem")
    reader = RecordingReaderBackend(initial_report(case, quote="birthplace is Mbem"))
    decisions = (
        LeadDecision.research(
            assignments=(
                ResearchAssignment("a", 1, "Find evidence", ()),
                ResearchAssignment("b", 1, "Find more evidence", ()),
                ResearchAssignment("c", 1, "Verify evidence", ()),
            ),
            unresolved_gaps=("evidence",),
        ),
        LeadDecision.finalize(unresolved_gaps=()),
    )
    single = make_harness(
        search=search,
        reader=reader,
        lead_decisions=decisions,
        worker_queries={"a": ("a",), "b": ("b",), "c": ("c",)},
        researchers_per_wave=1,
    )
    multi = make_harness(
        search=search,
        reader=reader,
        lead_decisions=decisions,
        worker_queries={"a": ("a",), "b": ("b",), "c": ("c",)},
        researchers_per_wave=3,
    )

    single_result = single.controller.run(single.case)
    multi_result = multi.controller.run(multi.case)

    assert single.controller.search is multi.controller.search is search
    assert single.controller.reader is multi.controller.reader is reader
    assert search.events[0] == search.events[single_result.searches]
    assert single_result.initial_report == multi_result.initial_report
    assert reader.initial_inputs[0] == reader.initial_inputs[1]
    assert [report.assignment_id for report in single_result.reports] == ["a"]
    assert [report.assignment_id for report in multi_result.reports] == ["a", "b", "c"]
