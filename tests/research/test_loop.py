from __future__ import annotations

import hashlib

import pytest

from mast_retrieval.research.loop import (
    AgenticResearchLoop,
    EvidenceItem,
    EvidenceSummary,
    FinalAnswer,
    FollowUp,
    LanguageQueryCase,
    ObligationAssessment,
    RankedDocument,
    ReaderAdapter,
    ReadingBatch,
    ResearchLoopPolicy,
    ResearchObligation,
    SearchAdapter,
    SearchBatch,
    SearchTask,
    StopReason,
    SummaryAdapter,
)


def test_case_checksum_is_derived_and_mismatch_is_rejected() -> None:
    case = LanguageQueryCase(qid="q1", language="hi", question="कौन?")
    assert case.question_sha256 == hashlib.sha256("कौन?".encode()).hexdigest()

    with pytest.raises(ValueError, match="question_sha256"):
        LanguageQueryCase(
            qid="q1",
            language="hi",
            question="कौन?",
            question_sha256="0" * 64,
        )


def test_policy_defaults_and_result_depth_range() -> None:
    assert ResearchLoopPolicy().initial_result_limit == 10
    assert ResearchLoopPolicy().followup_result_limit == 10
    ResearchLoopPolicy(initial_result_limit=1, followup_result_limit=100)

    with pytest.raises(ValueError):
        ResearchLoopPolicy(initial_result_limit=0)
    with pytest.raises(ValueError):
        ResearchLoopPolicy(followup_result_limit=101)
    with pytest.raises(ValueError, match="initial_result_limit"):
        ResearchLoopPolicy(initial_result_limit=20, max_total_documents=10)


def test_records_validate_identity_and_links() -> None:
    case = LanguageQueryCase(qid="q1", language="en", question="Who?")
    obligation = ResearchObligation(obligation_id="o1", need="the person")
    task = SearchTask.from_case(
        case,
        task_id="initial",
        query=case.question,
        purpose="native query",
        obligation_ids=(obligation.obligation_id,),
        result_limit=10,
        wave_index=0,
        original_query=True,
    )
    batch = SearchBatch(
        qid=case.qid,
        language=case.language,
        question_sha256=case.question_sha256,
        task_id=task.task_id,
        query_sha256=hashlib.sha256(task.query.encode()).hexdigest(),
        documents=(
            RankedDocument("d1", 1, "doc://1", "The person is Ada."),
        ),
    )
    item = EvidenceItem(
        evidence_id="e1",
        document_id="d1",
        source_locator="doc://1",
        quote="The person is Ada.",
        obligation_ids=(obligation.obligation_id,),
    )
    reading = ReadingBatch.from_search(
        batch,
        evidence=(item,),
    )
    summary = EvidenceSummary(
        qid=case.qid,
        language=case.language,
        question_sha256=case.question_sha256,
        evidence=(item,),
        assessments=(
            ObligationAssessment("o1", "supported", "found", ("e1",)),
        ),
        decision="finalize",
    )
    assert reading.task_id == task.task_id
    assert summary.assessments[0].evidence_ids == ("e1",)

    with pytest.raises(ValueError, match="question_sha256"):
        SearchBatch(
            qid=case.qid,
                language=case.language,
                question_sha256="bad",
                task_id=task.task_id,
                query_sha256="0" * 64,
                documents=(),
        )


class _ImmediateSearch(SearchAdapter):
    def search_many(self, case: LanguageQueryCase, tasks: tuple[SearchTask, ...]):
        return tuple(
            SearchBatch(
                qid=case.qid,
                language=case.language,
                question_sha256=case.question_sha256,
                task_id=task.task_id,
                query_sha256=hashlib.sha256(task.query.encode()).hexdigest(),
                documents=(RankedDocument("d1", 1, "doc://1", "Ada is the person."),),
            )
            for task in tasks
        )


class _ImmediateReader(ReaderAdapter):
    def read_many(self, case: LanguageQueryCase, batches: tuple[SearchBatch, ...]):
        return tuple(
            ReadingBatch.from_search(
                batch,
                evidence=(
                    EvidenceItem(
                        evidence_id="e1",
                        document_id="d1",
                        source_locator="doc://1",
                        quote="Ada is the person.",
                        obligation_ids=("o1",),
                    ),
                ),
            )
            for batch in batches
        )


class _ImmediateSummary(SummaryAdapter):
    def summarize(
        self,
        case: LanguageQueryCase,
        obligations: tuple[ResearchObligation, ...],
        prior: EvidenceSummary,
        readings: tuple[ReadingBatch, ...],
    ) -> EvidenceSummary:
        evidence = tuple(item for reading in readings for item in reading.evidence)
        return EvidenceSummary(
            qid=case.qid,
            language=case.language,
            question_sha256=case.question_sha256,
            evidence=evidence,
            assessments=(ObligationAssessment("o1", "supported", "found", ("e1",)),),
            decision="finalize",
        )


class _ImmediateAnswer:
    def answer(
        self,
        case: LanguageQueryCase,
        summary: EvidenceSummary,
        stop_reason: StopReason,
    ) -> FinalAnswer:
        return FinalAnswer(
            qid=case.qid,
            language=case.language,
            question_sha256=case.question_sha256,
            answer="Ada",
            citations=("doc://1",),
        )


def test_run_issues_one_untouched_native_query_then_answers() -> None:
    case = LanguageQueryCase(qid="q1", language="en", question="Who?")
    loop = AgenticResearchLoop(
        search=_ImmediateSearch(),
        reader=_ImmediateReader(),
        summarizer=_ImmediateSummary(),
        answerer=_ImmediateAnswer(),
    )

    result = loop.run(case, (ResearchObligation("o1", "the person"),))

    assert result.stop_reason == "sufficient"
    assert len(result.searches) == 1
    assert result.searches[0].query == case.question
    assert result.searches[0].original_query is True
    assert result.answer.answer == "Ada"


class _WaveSearch:
    def __init__(
        self,
        *,
        foreign: bool = False,
        foreign_qid: bool = False,
        foreign_hash: bool = False,
        foreign_query_hash: bool = False,
        excess: bool = False,
    ) -> None:
        self.calls: list[tuple[SearchTask, ...]] = []
        self.foreign = foreign
        self.foreign_qid = foreign_qid
        self.foreign_hash = foreign_hash
        self.foreign_query_hash = foreign_query_hash
        self.excess = excess

    def search_many(self, case: LanguageQueryCase, tasks: tuple[SearchTask, ...]):
        self.calls.append(tasks)
        result: list[SearchBatch] = []
        for task in tasks:
            count = task.result_limit + 1 if self.excess else min(task.result_limit, 2)
            result.append(
                SearchBatch(
                    qid="foreign-qid" if self.foreign_qid else case.qid,
                    language="fr" if self.foreign else case.language,
                    question_sha256=(
                        "0" * 64 if self.foreign_hash else case.question_sha256
                    ),
                    task_id=task.task_id,
                    query_sha256=(
                        "0" * 64
                        if self.foreign_query_hash
                        else hashlib.sha256(task.query.encode()).hexdigest()
                    ),
                    documents=tuple(
                        RankedDocument(
                            f"{task.task_id}:d{index}",
                            index,
                            f"doc://{task.task_id}/{index}",
                            f"Evidence from {task.task_id}:d{index}",
                        )
                        for index in range(1, count + 1)
                    ),
                )
            )
        return tuple(result)


class _WaveReader:
    def __init__(self, *, unknown_obligation: bool = False) -> None:
        self.calls: list[tuple[SearchBatch, ...]] = []
        self.unknown_obligation = unknown_obligation

    def read_many(self, case: LanguageQueryCase, batches: tuple[SearchBatch, ...]):
        self.calls.append(batches)
        result: list[ReadingBatch] = []
        for batch in batches:
            evidence = tuple(
                EvidenceItem(
                    evidence_id=f"{batch.task_id}:e{index}",
                    document_id=document.document_id,
                    source_locator=document.source_locator,
                    quote=f"Evidence from {document.document_id}",
                    obligation_ids=("unknown",)
                    if self.unknown_obligation
                    else ("o1",),
                )
                for index, document in enumerate(
                    # Keep one compact fact per search task for the wave tests.
                    next(iter(batch.documents), None) and batch.documents[:1] or ()
                )
            )
            result.append(ReadingBatch.from_search(batch, evidence=evidence))
        return tuple(result)


class _WaveSummary:
    def __init__(
        self,
        plans: list[tuple[FollowUp, ...]],
        *,
        rewrite: bool = False,
        reorder: bool = False,
    ) -> None:
        self.plans = plans
        self.calls = 0
        self.rewrite = rewrite
        self.reorder = reorder

    def summarize(
        self,
        case: LanguageQueryCase,
        obligations: tuple[ResearchObligation, ...],
        prior: EvidenceSummary,
        readings: tuple[ReadingBatch, ...],
    ) -> EvidenceSummary:
        index = self.calls
        self.calls += 1
        evidence = prior.evidence + tuple(
            item for reading in readings for item in reading.evidence
        )
        if self.rewrite and prior.evidence:
            old = prior.evidence[0]
            evidence = (
                EvidenceItem(
                    old.evidence_id,
                    old.document_id,
                    old.source_locator,
                    "rewritten",
                    old.obligation_ids,
                ),
                *evidence[1:],
            )
        if self.reorder and prior.evidence:
            evidence = tuple(reversed(evidence))
        followups = self.plans[min(index, len(self.plans) - 1)]
        return EvidenceSummary(
            qid=case.qid,
            language=case.language,
            question_sha256=case.question_sha256,
            evidence=evidence,
            assessments=(
                ObligationAssessment(
                    "o1",
                    "supported" if not followups else "missing",
                    "wave assessment",
                    tuple(item.evidence_id for item in evidence),
                ),
            ),
            decision="finalize" if not followups else "follow_up",
            followups=followups,
        )


class _RecordingAnswer:
    def __init__(self) -> None:
        self.calls: list[StopReason] = []

    def answer(
        self,
        case: LanguageQueryCase,
        summary: EvidenceSummary,
        stop_reason: StopReason,
    ) -> FinalAnswer:
        self.calls.append(stop_reason)
        return FinalAnswer(
            qid=case.qid,
            language=case.language,
            question_sha256=case.question_sha256,
            answer="answer",
        )


def _followup(task_id: str, query: str) -> FollowUp:
    return FollowUp(task_id, query, "resolve missing detail", ("o1",))


def test_serial_followups_can_continue_across_waves() -> None:
    case = LanguageQueryCase(qid="q1", language="te", question="ఏమిటి?")
    search = _WaveSearch()
    reader = _WaveReader()
    summary = _WaveSummary(
        [
            (_followup("f1", "detail one"),),
            (_followup("f2", "detail two"),),
            (),
        ]
    )
    answer = _RecordingAnswer()
    result = AgenticResearchLoop(
        search=search,
        reader=reader,
        summarizer=summary,
        answerer=answer,
        policy=ResearchLoopPolicy(max_total_searches=3, max_total_documents=30),
    ).run(case, (ResearchObligation("o1", "the detail"),))

    assert [len(call) for call in search.calls] == [1, 1, 1]
    assert search.calls[0][0].query == case.question
    assert search.calls[0][0].result_limit == 10
    assert search.calls[1][0].result_limit == 10
    assert result.stop_reason == "sufficient"
    assert answer.calls == ["sufficient"]

def test_result_depth_is_configurable_for_initial_and_followup_tasks() -> None:
    case = LanguageQueryCase(qid="q1", language="en", question="What?")
    search = _WaveSearch()
    answer = _RecordingAnswer()
    result = AgenticResearchLoop(
        search=search,
        reader=_WaveReader(),
        summarizer=_WaveSummary([(_followup("f1", "more"),), ()]),
        answerer=answer,
        policy=ResearchLoopPolicy(
            initial_result_limit=3,
            followup_result_limit=4,
            max_total_searches=2,
            max_total_documents=10,
        ),
    ).run(case, (ResearchObligation("o1", "the answer"),))

    assert result.searches[0].result_limit == 3
    assert result.searches[1].result_limit == 4


def test_final_answer_runs_when_search_budget_stops_followup() -> None:
    case = LanguageQueryCase(qid="q1", language="en", question="What?")
    answer = _RecordingAnswer()
    result = AgenticResearchLoop(
        search=_WaveSearch(),
        reader=_WaveReader(),
        summarizer=_WaveSummary([(_followup("f1", "more"),)]),
        answerer=answer,
        policy=ResearchLoopPolicy(max_total_searches=1),
    ).run(case, (ResearchObligation("o1", "the answer"),))

    assert result.stop_reason == "max_total_searches"
    assert len(result.searches) == 1
    assert answer.calls == ["max_total_searches"]


def test_final_answer_runs_before_followup_would_exceed_document_budget() -> None:
    case = LanguageQueryCase(qid="q1", language="en", question="What?")
    answer = _RecordingAnswer()
    result = AgenticResearchLoop(
        search=_WaveSearch(),
        reader=_WaveReader(),
        summarizer=_WaveSummary([(_followup("f1", "more"),)]),
        answerer=answer,
        policy=ResearchLoopPolicy(
            initial_result_limit=2,
            followup_result_limit=2,
            max_total_searches=2,
            max_total_documents=3,
        ),
    ).run(case, (ResearchObligation("o1", "the answer"),))

    assert result.stop_reason == "max_total_documents"
    assert len(result.searches) == 1
    assert answer.calls == ["max_total_documents"]


@pytest.mark.parametrize(
    "kind", ["foreign", "foreign_qid", "foreign_hash", "foreign_query_hash"]
)
def test_mismatched_search_identity_fails_before_reader(kind: str) -> None:
    case = LanguageQueryCase(qid="q1", language="en", question="What?")
    reader = _WaveReader()
    with pytest.raises(ValueError, match="identity"):
        AgenticResearchLoop(
            search=_WaveSearch(**{kind: True}),
            reader=reader,
            summarizer=_WaveSummary([()]),
            answerer=_RecordingAnswer(),
        ).run(case, (ResearchObligation("o1", "the answer"),))
    assert reader.calls == []


def test_duplicate_document_ids_fail_at_search_contract() -> None:
    with pytest.raises(ValueError, match="duplicate document"):
        SearchBatch(
            qid="q1",
            language="en",
            question_sha256="0" * 64,
            task_id="t1",
            query_sha256="0" * 64,
            documents=(
                RankedDocument("d1", 1, "doc://1", "first"),
                RankedDocument("d1", 2, "doc://1", "second"),
            ),
        )


def test_search_batch_documents_are_canonicalized_by_rank() -> None:
    batch = SearchBatch(
        qid="q1",
        language="en",
        question_sha256="0" * 64,
        task_id="t1",
        query_sha256="0" * 64,
        documents=(
            RankedDocument("d2", 2, "doc://2", "second"),
            RankedDocument("d1", 1, "doc://1", "first"),
        ),
    )

    assert [document.document_id for document in batch.documents] == ["d1", "d2"]


def test_excess_results_and_unknown_reader_obligation_fail_closed() -> None:
    case = LanguageQueryCase(qid="q1", language="en", question="What?")
    with pytest.raises(ValueError, match="result limit"):
        AgenticResearchLoop(
            search=_WaveSearch(excess=True),
            reader=_WaveReader(),
            summarizer=_WaveSummary([()]),
            answerer=_RecordingAnswer(),
        ).run(case, (ResearchObligation("o1", "the answer"),))
    with pytest.raises(ValueError, match="unknown obligation"):
        AgenticResearchLoop(
            search=_WaveSearch(),
            reader=_WaveReader(unknown_obligation=True),
            summarizer=_WaveSummary([()]),
            answerer=_RecordingAnswer(),
        ).run(case, (ResearchObligation("o1", "the answer"),))


def test_reader_cannot_return_a_quote_absent_from_its_document() -> None:
    case = LanguageQueryCase(qid="q1", language="en", question="What?")

    class FabricatingReader(_WaveReader):
        def read_many(
            self, case: LanguageQueryCase, batches: tuple[SearchBatch, ...]
        ) -> tuple[ReadingBatch, ...]:
            batch = batches[0]
            document = batch.documents[0]
            return (
                ReadingBatch.from_search(
                    batch,
                    evidence=(
                        EvidenceItem(
                            "invented",
                            document.document_id,
                            document.source_locator,
                            "This exact text is not in the document.",
                            ("o1",),
                        ),
                    ),
                ),
            )

    with pytest.raises(ValueError, match="quote"):
        AgenticResearchLoop(
            search=_WaveSearch(),
            reader=FabricatingReader(),
            summarizer=_WaveSummary([()]),
            answerer=_RecordingAnswer(),
        ).run(case, (ResearchObligation("o1", "the answer"),))


def test_repeated_and_multiple_followups_fail_closed() -> None:
    case = LanguageQueryCase(qid="q1", language="en", question="What?")
    with pytest.raises(ValueError, match="repeated"):
        AgenticResearchLoop(
            search=_WaveSearch(),
            reader=_WaveReader(),
            summarizer=_WaveSummary([(_followup("f1", "What?"),)]),
            answerer=_RecordingAnswer(),
        ).run(case, (ResearchObligation("o1", "the answer"),))
    with pytest.raises(ValueError, match="unique"):
        AgenticResearchLoop(
            search=_WaveSearch(),
            reader=_WaveReader(),
            summarizer=_WaveSummary(
                [(_followup("f1", "Detail"), _followup("f2", " detail "))]
            ),
            answerer=_RecordingAnswer(),
            policy=ResearchLoopPolicy(max_total_searches=1),
        ).run(case, (ResearchObligation("o1", "the answer"),))
    with pytest.raises(ValueError, match="serial loop"):
        AgenticResearchLoop(
            search=_WaveSearch(),
            reader=_WaveReader(),
            summarizer=_WaveSummary(
                [
                    (
                        _followup("f1", "one"),
                        _followup("f2", "two"),
                        _followup("f3", "three"),
                    )
                ]
            ),
            answerer=_RecordingAnswer(),
        ).run(case, (ResearchObligation("o1", "the answer"),))


def test_prior_evidence_cannot_be_rewritten_by_later_summary() -> None:
    case = LanguageQueryCase(qid="q1", language="en", question="What?")
    with pytest.raises(ValueError, match="rewrote"):
        AgenticResearchLoop(
            search=_WaveSearch(),
            reader=_WaveReader(),
            summarizer=_WaveSummary([(_followup("f1", "more"),), ()], rewrite=True),
            answerer=_RecordingAnswer(),
            policy=ResearchLoopPolicy(max_total_searches=2),
        ).run(case, (ResearchObligation("o1", "the answer"),))


def test_summary_cannot_reorder_accumulated_evidence() -> None:
    case = LanguageQueryCase(qid="q1", language="en", question="What?")
    with pytest.raises(ValueError, match="order"):
        AgenticResearchLoop(
            search=_WaveSearch(),
            reader=_WaveReader(),
            summarizer=_WaveSummary(
                [(_followup("f1", "more"),), ()], reorder=True
            ),
            answerer=_RecordingAnswer(),
            policy=ResearchLoopPolicy(max_total_searches=2),
        ).run(case, (ResearchObligation("o1", "the answer"),))


def test_assessment_evidence_must_support_its_own_obligation() -> None:
    case = LanguageQueryCase(qid="q1", language="en", question="What?")

    class CrossWiredSummary:
        def summarize(
            self,
            case: LanguageQueryCase,
            obligations: tuple[ResearchObligation, ...],
            prior: EvidenceSummary,
            readings: tuple[ReadingBatch, ...],
        ) -> EvidenceSummary:
            evidence = tuple(item for reading in readings for item in reading.evidence)
            return EvidenceSummary(
                qid=case.qid,
                language=case.language,
                question_sha256=case.question_sha256,
                evidence=evidence,
                assessments=(
                    ObligationAssessment("o1", "missing", "not enough"),
                    ObligationAssessment("o2", "supported", "wrong fact", ("e",)),
                ),
                decision="finalize",
            )

    class OneFactReader(_WaveReader):
        def read_many(
            self, case: LanguageQueryCase, batches: tuple[SearchBatch, ...]
        ) -> tuple[ReadingBatch, ...]:
            batch = batches[0]
            document = batch.documents[0]
            return (
                ReadingBatch.from_search(
                    batch,
                    evidence=(
                        EvidenceItem(
                            "e",
                            document.document_id,
                            document.source_locator,
                            document.content,
                            ("o1",),
                        ),
                    ),
                ),
            )

    with pytest.raises(ValueError, match="own obligation"):
        AgenticResearchLoop(
            search=_WaveSearch(),
            reader=OneFactReader(),
            summarizer=CrossWiredSummary(),
            answerer=_RecordingAnswer(),
        ).run(
            case,
            (
                ResearchObligation("o1", "first fact"),
                ResearchObligation("o2", "second fact"),
            ),
        )
