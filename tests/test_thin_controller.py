import pytest

from mast_retrieval.thin_controller import (
    CaseIdentity,
    InitialReport,
    QuoteRecord,
    SearchEvent,
    SearchResult,
    SourcePassage,
    ThinResearchController,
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


class RecordingReaderBackend:
    def __init__(self, report: InitialReport) -> None:
        self.report = report
        self.seen_source_text = ""
        self.read_calls = 0

    def read_initial(self, case: CaseIdentity, result: SearchResult) -> InitialReport:
        self.read_calls += 1
        self.seen_source_text = "\n".join(item.text for item in result.passages)
        return self.report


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
