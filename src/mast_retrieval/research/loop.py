"""Pure orchestration contracts for one multilingual research case.

The adapters in this module own retrieval, model calls, and caching.  The loop
only coordinates their typed results and rejects data that cannot be proven to
belong to the current ``qid`` and language.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from mast_retrieval.research.contracts import ResearchUsage

Decision = Literal["finalize", "follow_up"]
ObligationStatus = Literal["missing", "supported", "contradicted", "unobtainable"]
StopReason = Literal[
    "sufficient",
    "no_followup",
    "max_followup_waves",
    "max_total_searches",
    "max_total_documents",
]


def _text(value: object, field: str, *, preserve: bool = False) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    return value if preserve else value.strip()


def _text_tuple(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)):
        raise ValueError(f"{field} must be a sequence")
    result = tuple(_text(item, field) for item in value)
    if len(result) != len(set(result)):
        raise ValueError(f"{field} must not contain duplicates")
    return result


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _query_key(query: str) -> str:
    return " ".join(query.split()).casefold()


def _digest(value: str, field: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


def _identity(qid: str, language: str, question_sha256: str) -> None:
    _text(qid, "qid")
    _text(language, "language")
    _digest(question_sha256, "question_sha256")


@dataclass(frozen=True, slots=True)
class LanguageQueryCase:
    """Identity of exactly one query in exactly one competition language."""

    qid: str
    language: str
    question: str
    question_sha256: str = ""

    def __post_init__(self) -> None:
        qid = _text(self.qid, "qid")
        language = _text(self.language, "language")
        question = _text(self.question, "question", preserve=True)
        digest = _sha256_text(question)
        supplied = self.question_sha256
        if supplied and supplied != digest:
            raise ValueError("question_sha256 does not match question")
        object.__setattr__(self, "qid", qid)
        object.__setattr__(self, "language", language)
        object.__setattr__(self, "question", question)
        object.__setattr__(self, "question_sha256", digest)


@dataclass(frozen=True, slots=True)
class ResearchObligation:
    """One question-aware information need produced before retrieval."""

    obligation_id: str
    need: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "obligation_id", _text(self.obligation_id, "obligation_id")
        )
        object.__setattr__(self, "need", _text(self.need, "need"))


@dataclass(frozen=True, slots=True)
class ResearchLoopPolicy:
    """Configurable experiment bounds for one case."""

    initial_result_limit: int = 10
    followup_result_limit: int = 10
    max_followup_waves: int = 2
    max_total_searches: int = 5
    max_total_documents: int = 50

    def __post_init__(self) -> None:
        for field in ("initial_result_limit", "followup_result_limit"):
            value = getattr(self, field)
            if type(value) is not int or not 1 <= value <= 100:
                raise ValueError(f"{field} must be an integer from 1 through 100")
        if type(self.max_followup_waves) is not int or self.max_followup_waves < 0:
            raise ValueError("max_followup_waves must be a non-negative integer")
        for field in (
            "max_total_searches",
            "max_total_documents",
        ):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if self.initial_result_limit > self.max_total_documents:
            raise ValueError("initial_result_limit exceeds max_total_documents")


@dataclass(frozen=True, slots=True)
class SearchTask:
    qid: str
    language: str
    question_sha256: str
    task_id: str
    query: str
    purpose: str
    obligation_ids: tuple[str, ...]
    result_limit: int
    wave_index: int
    original_query: bool = False

    @classmethod
    def from_case(
        cls,
        case: LanguageQueryCase,
        *,
        task_id: str,
        query: str,
        purpose: str,
        obligation_ids: tuple[str, ...],
        result_limit: int,
        wave_index: int,
        original_query: bool = False,
    ) -> SearchTask:
        return cls(
            qid=case.qid,
            language=case.language,
            question_sha256=case.question_sha256,
            task_id=task_id,
            query=query,
            purpose=purpose,
            obligation_ids=obligation_ids,
            result_limit=result_limit,
            wave_index=wave_index,
            original_query=original_query,
        )

    def __post_init__(self) -> None:
        _identity(self.qid, self.language, self.question_sha256)
        for field in ("task_id", "purpose"):
            object.__setattr__(self, field, _text(getattr(self, field), field))
        object.__setattr__(self, "query", _text(self.query, "query", preserve=True))
        object.__setattr__(
            self, "obligation_ids", _text_tuple(self.obligation_ids, "obligation_ids")
        )
        if type(self.result_limit) is not int or not 1 <= self.result_limit <= 100:
            raise ValueError("result_limit must be an integer from 1 through 100")
        if type(self.wave_index) is not int or self.wave_index < 0:
            raise ValueError("wave_index must be a non-negative integer")
        if type(self.original_query) is not bool:
            raise ValueError("original_query must be a boolean")


@dataclass(frozen=True, slots=True)
class RankedDocument:
    document_id: str
    rank: int
    source_locator: str
    content: str

    def __post_init__(self) -> None:
        for field in ("document_id", "source_locator"):
            object.__setattr__(self, field, _text(getattr(self, field), field))
        if type(self.rank) is not int or self.rank <= 0:
            raise ValueError("rank must be a positive integer")
        object.__setattr__(
            self, "content", _text(self.content, "content", preserve=True)
        )


@dataclass(frozen=True, slots=True)
class SearchBatch:
    qid: str
    language: str
    question_sha256: str
    task_id: str
    query_sha256: str
    documents: tuple[RankedDocument, ...] = ()
    error: str | None = None

    def __post_init__(self) -> None:
        _identity(self.qid, self.language, self.question_sha256)
        object.__setattr__(self, "task_id", _text(self.task_id, "task_id"))
        _digest(self.query_sha256, "query_sha256")
        if not isinstance(self.documents, tuple) or any(
            not isinstance(document, RankedDocument) for document in self.documents
        ):
            raise ValueError("documents must contain RankedDocument records")
        object.__setattr__(
            self,
            "documents",
            tuple(
                sorted(
                    self.documents,
                    key=lambda item: (item.rank, item.document_id),
                )
            ),
        )
        if len({document.document_id for document in self.documents}) != len(
            self.documents
        ):
            raise ValueError("documents must not contain duplicate document IDs")
        if self.error is not None:
            object.__setattr__(self, "error", _text(self.error, "error"))
            if self.documents:
                raise ValueError("a failed search batch cannot contain documents")


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    evidence_id: str
    document_id: str
    source_locator: str
    quote: str
    obligation_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for field in ("evidence_id", "document_id", "source_locator", "quote"):
            object.__setattr__(self, field, _text(getattr(self, field), field))
        object.__setattr__(
            self, "obligation_ids", _text_tuple(self.obligation_ids, "obligation_ids")
        )


@dataclass(frozen=True, slots=True)
class ReadingBatch:
    qid: str
    language: str
    question_sha256: str
    task_id: str
    query_sha256: str
    document_ids: tuple[str, ...]
    evidence: tuple[EvidenceItem, ...] = ()
    error: str | None = None

    @classmethod
    def from_search(
        cls,
        batch: SearchBatch,
        *,
        evidence: tuple[EvidenceItem, ...] = (),
        error: str | None = None,
    ) -> ReadingBatch:
        return cls(
            qid=batch.qid,
            language=batch.language,
            question_sha256=batch.question_sha256,
            task_id=batch.task_id,
            query_sha256=batch.query_sha256,
            document_ids=tuple(document.document_id for document in batch.documents),
            evidence=evidence,
            error=error,
        )

    def __post_init__(self) -> None:
        _identity(self.qid, self.language, self.question_sha256)
        object.__setattr__(self, "task_id", _text(self.task_id, "task_id"))
        _digest(self.query_sha256, "query_sha256")
        object.__setattr__(
            self, "document_ids", _text_tuple(self.document_ids, "document_ids")
        )
        if not isinstance(self.evidence, tuple) or any(
            not isinstance(item, EvidenceItem) for item in self.evidence
        ):
            raise ValueError("evidence must contain EvidenceItem records")
        if len({item.evidence_id for item in self.evidence}) != len(self.evidence):
            raise ValueError("evidence must not contain duplicate evidence IDs")
        if self.error is not None:
            object.__setattr__(self, "error", _text(self.error, "error"))
            if self.evidence:
                raise ValueError("a failed reading batch cannot contain evidence")


@dataclass(frozen=True, slots=True)
class FollowUp:
    task_id: str
    query: str
    purpose: str
    obligation_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_id", _text(self.task_id, "task_id"))
        object.__setattr__(self, "query", _text(self.query, "query", preserve=True))
        object.__setattr__(self, "purpose", _text(self.purpose, "purpose"))
        object.__setattr__(
            self, "obligation_ids", _text_tuple(self.obligation_ids, "obligation_ids")
        )


@dataclass(frozen=True, slots=True)
class ObligationAssessment:
    obligation_id: str
    status: ObligationStatus
    reason: str
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "obligation_id", _text(self.obligation_id, "obligation_id")
        )
        object.__setattr__(self, "reason", _text(self.reason, "reason"))
        if self.status not in {"missing", "supported", "contradicted", "unobtainable"}:
            raise ValueError("obligation status is invalid")
        object.__setattr__(
            self, "evidence_ids", _text_tuple(self.evidence_ids, "evidence_ids")
        )


@dataclass(frozen=True, slots=True)
class EvidenceSummary:
    qid: str
    language: str
    question_sha256: str
    evidence: tuple[EvidenceItem, ...]
    assessments: tuple[ObligationAssessment, ...]
    decision: Decision
    followups: tuple[FollowUp, ...] = ()

    @classmethod
    def empty(
        cls,
        case: LanguageQueryCase,
        obligations: tuple[ResearchObligation, ...],
    ) -> EvidenceSummary:
        return cls(
            qid=case.qid,
            language=case.language,
            question_sha256=case.question_sha256,
            evidence=(),
            assessments=tuple(
                ObligationAssessment(item.obligation_id, "missing", "not researched")
                for item in obligations
            ),
            decision="follow_up",
        )

    def __post_init__(self) -> None:
        _identity(self.qid, self.language, self.question_sha256)
        if not isinstance(self.evidence, tuple) or any(
            not isinstance(item, EvidenceItem) for item in self.evidence
        ):
            raise ValueError("evidence must contain EvidenceItem records")
        if len({item.evidence_id for item in self.evidence}) != len(self.evidence):
            raise ValueError("evidence must not contain duplicate evidence IDs")
        if not isinstance(self.assessments, tuple) or any(
            not isinstance(item, ObligationAssessment) for item in self.assessments
        ):
            raise ValueError("assessments must contain ObligationAssessment records")
        if len({item.obligation_id for item in self.assessments}) != len(
            self.assessments
        ):
            raise ValueError("assessments must not contain duplicate obligation IDs")
        if self.decision not in {"finalize", "follow_up"}:
            raise ValueError("decision is invalid")
        if not isinstance(self.followups, tuple) or any(
            not isinstance(item, FollowUp) for item in self.followups
        ):
            raise ValueError("followups must contain FollowUp records")


@dataclass(frozen=True, slots=True)
class FinalAnswer:
    qid: str
    language: str
    question_sha256: str
    answer: str
    citations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _identity(self.qid, self.language, self.question_sha256)
        object.__setattr__(self, "answer", _text(self.answer, "answer"))
        object.__setattr__(self, "citations", _text_tuple(self.citations, "citations"))


@dataclass(frozen=True, slots=True)
class ResearchRun:
    case: LanguageQueryCase
    summary: EvidenceSummary
    answer: FinalAnswer
    searches: tuple[SearchTask, ...]
    readings: tuple[ReadingBatch, ...]
    stop_reason: StopReason
    usage: ResearchUsage

    def __post_init__(self) -> None:
        _case_identity_matches(self.case, self.summary)
        _case_identity_matches(self.case, self.answer)
        if self.stop_reason not in {
            "sufficient",
            "no_followup",
            "max_followup_waves",
            "max_total_searches",
            "max_total_documents",
        }:
            raise ValueError("stop_reason is invalid")
        if not isinstance(self.usage, ResearchUsage):
            raise ValueError("usage must be ResearchUsage")
        self.usage.validate()


class SearchAdapter(Protocol):
    def search_many(
        self, case: LanguageQueryCase, tasks: tuple[SearchTask, ...]
    ) -> tuple[SearchBatch, ...]: ...


class ReaderAdapter(Protocol):
    def read_many(
        self, case: LanguageQueryCase, batches: tuple[SearchBatch, ...]
    ) -> tuple[ReadingBatch, ...]: ...


class SummaryAdapter(Protocol):
    def summarize(
        self,
        case: LanguageQueryCase,
        obligations: tuple[ResearchObligation, ...],
        prior: EvidenceSummary,
        readings: tuple[ReadingBatch, ...],
    ) -> EvidenceSummary: ...


class AnswerAdapter(Protocol):
    def answer(
        self,
        case: LanguageQueryCase,
        summary: EvidenceSummary,
        stop_reason: StopReason,
    ) -> FinalAnswer: ...


def _case_identity_matches(case: LanguageQueryCase, record: object) -> None:
    if (
        getattr(record, "qid", None) != case.qid
        or getattr(record, "language", None) != case.language
        or getattr(record, "question_sha256", None) != case.question_sha256
    ):
        raise ValueError("adapter output has mismatched case identity")


def _method(adapter: object, name: str) -> Any:
    method = getattr(adapter, name, None)
    if method is None and callable(adapter):
        return adapter
    if method is None:
        raise TypeError(f"adapter must provide {name}()")
    return method


class AgenticResearchLoop:
    """Coordinate one language-query case through batched research waves."""

    def __init__(
        self,
        *,
        search: SearchAdapter,
        reader: ReaderAdapter,
        summarizer: SummaryAdapter,
        answerer: AnswerAdapter,
        policy: ResearchLoopPolicy | None = None,
    ) -> None:
        self.search = search
        self.reader = reader
        self.summarizer = summarizer
        self.answerer = answerer
        self.policy = policy or ResearchLoopPolicy()

    def run(
        self,
        case: LanguageQueryCase,
        obligations: tuple[ResearchObligation, ...],
    ) -> ResearchRun:
        if not isinstance(obligations, tuple) or not obligations:
            raise ValueError("obligations must be a non-empty tuple")
        if any(not isinstance(item, ResearchObligation) for item in obligations):
            raise ValueError("obligations must contain ResearchObligation records")
        if len({item.obligation_id for item in obligations}) != len(obligations):
            raise ValueError("obligations must not contain duplicate IDs")
        obligation_ids = {item.obligation_id for item in obligations}
        initial = SearchTask.from_case(
            case,
            task_id=f"{case.qid}:wave-0:initial",
            query=case.question,
            purpose="untouched native-language question",
            obligation_ids=tuple(item.obligation_id for item in obligations),
            result_limit=self.policy.initial_result_limit,
            wave_index=0,
            original_query=True,
        )

        searches: list[SearchTask] = []
        readings: list[ReadingBatch] = []
        queried = {_query_key(initial.query)}
        task_ids_seen = {initial.task_id}
        prior = EvidenceSummary.empty(case, obligations)
        current_summary = prior
        total_documents = 0
        wave = 0
        tasks: tuple[SearchTask, ...] = (initial,)

        while True:
            search_batches = self._search_wave(case, tasks)
            searches.extend(tasks)
            total_documents += sum(len(batch.documents) for batch in search_batches)
            if total_documents > self.policy.max_total_documents:
                raise ValueError("max_total_documents exceeded")

            reading_batches = self._read_wave(case, search_batches)
            self._validate_readings(
                case, search_batches, reading_batches, obligation_ids
            )
            readings.extend(reading_batches)
            incoming = tuple(
                item for batch in reading_batches for item in batch.evidence
            )
            candidate_evidence = current_summary.evidence + incoming

            summarize = _method(self.summarizer, "summarize")
            summary = summarize(case, obligations, current_summary, reading_batches)
            self._validate_summary(
                case,
                summary,
                obligations,
                current_summary,
                candidate_evidence,
            )
            current_summary = summary

            if summary.decision == "finalize":
                stop_reason: StopReason = "sufficient"
                break
            if not summary.followups:
                stop_reason = "no_followup"
                break
            if wave >= self.policy.max_followup_waves:
                stop_reason = "max_followup_waves"
                break
            if len(summary.followups) > 1:
                raise ValueError("serial loop accepts one follow-up per wave")
            if len(searches) + len(summary.followups) > self.policy.max_total_searches:
                stop_reason = "max_total_searches"
                break
            projected_documents = total_documents + (
                len(summary.followups) * self.policy.followup_result_limit
            )
            if projected_documents > self.policy.max_total_documents:
                stop_reason = "max_total_documents"
                break

            next_tasks: list[SearchTask] = []
            for followup in summary.followups:
                if _query_key(followup.query) in queried:
                    raise ValueError("repeated search query")
                if followup.task_id in task_ids_seen:
                    raise ValueError("repeated follow-up task ID")
                queried.add(_query_key(followup.query))
                task_ids_seen.add(followup.task_id)
                next_tasks.append(
                    SearchTask.from_case(
                        case,
                        task_id=followup.task_id,
                        query=followup.query,
                        purpose=followup.purpose,
                        obligation_ids=followup.obligation_ids,
                        result_limit=self.policy.followup_result_limit,
                        wave_index=wave + 1,
                    )
                )
            tasks = tuple(next_tasks)
            wave += 1

        answer = _method(self.answerer, "answer")(case, current_summary, stop_reason)
        if not isinstance(answer, FinalAnswer):
            raise ValueError("answer adapter must return FinalAnswer")
        _case_identity_matches(case, answer)
        usage = ResearchUsage(
            searches=len(searches),
            documents=total_documents,
        )
        usage.validate()
        return ResearchRun(
            case=case,
            summary=current_summary,
            answer=answer,
            searches=tuple(searches),
            readings=tuple(readings),
            stop_reason=stop_reason,
            usage=usage,
        )

    def _search_wave(
        self, case: LanguageQueryCase, tasks: tuple[SearchTask, ...]
    ) -> tuple[SearchBatch, ...]:
        if not tasks:
            raise ValueError("search wave must contain a task")
        search_many = _method(self.search, "search_many")
        raw_batches = search_many(case, tasks)
        if not isinstance(raw_batches, (tuple, list)):
            raise ValueError("search adapter must return a sequence")
        batches = tuple(raw_batches)
        if len(batches) != len(tasks):
            raise ValueError("search adapter must return one batch per task")
        expected = {task.task_id: task for task in tasks}
        if len(expected) != len(tasks):
            raise ValueError("search task IDs must be unique")
        for batch in batches:
            if not isinstance(batch, SearchBatch):
                raise ValueError("search adapter returned an invalid batch")
            _case_identity_matches(case, batch)
            task = expected.get(batch.task_id)
            if task is None:
                raise ValueError("search batch has an unexpected task ID")
            if batch.query_sha256 != _sha256_text(task.query):
                raise ValueError("search batch has mismatched query identity")
            if len(batch.documents) > task.result_limit:
                raise ValueError("search batch exceeds requested result limit")
        batches_by_task = {batch.task_id: batch for batch in batches}
        if set(batches_by_task) != set(expected):
            raise ValueError("search adapter returned duplicate or missing task IDs")
        return tuple(batches_by_task[task.task_id] for task in tasks)

    def _read_wave(
        self, case: LanguageQueryCase, batches: tuple[SearchBatch, ...]
    ) -> tuple[ReadingBatch, ...]:
        read_many = _method(self.reader, "read_many")
        raw_readings = read_many(case, batches)
        if not isinstance(raw_readings, (tuple, list)):
            raise ValueError("reader adapter must return a sequence")
        result = tuple(raw_readings)
        if len(result) != len(batches):
            raise ValueError("reader adapter must return one batch per search batch")
        readings_by_task = {
            reading.task_id: reading
            for reading in result
            if isinstance(reading, ReadingBatch)
        }
        if len(readings_by_task) != len(result) or {
            batch.task_id for batch in batches
        } != set(readings_by_task):
            raise ValueError("reader adapter returned duplicate or missing task IDs")
        return tuple(readings_by_task[batch.task_id] for batch in batches)

    def _validate_readings(
        self,
        case: LanguageQueryCase,
        batches: tuple[SearchBatch, ...],
        readings: tuple[ReadingBatch, ...],
        obligation_ids: set[str],
    ) -> None:
        documents_by_task = {
            batch.task_id: {
                document.document_id: document for document in batch.documents
            }
            for batch in batches
        }
        seen_evidence: set[str] = set()
        for reading in readings:
            if not isinstance(reading, ReadingBatch):
                raise ValueError("reader adapter returned an invalid batch")
            _case_identity_matches(case, reading)
            known_documents = documents_by_task.get(reading.task_id)
            if known_documents is None:
                raise ValueError("reading batch has an unexpected task ID")
            search_batch = next(
                batch for batch in batches if batch.task_id == reading.task_id
            )
            if reading.query_sha256 != search_batch.query_sha256:
                raise ValueError("reading batch has mismatched query identity")
            if reading.error is not None:
                continue
            if set(reading.document_ids) != set(known_documents):
                raise ValueError(
                    "reading batch document provenance does not match search"
                )
            for item in reading.evidence:
                if item.evidence_id in seen_evidence:
                    raise ValueError("duplicate evidence ID across reading batches")
                seen_evidence.add(item.evidence_id)
                document = known_documents.get(item.document_id)
                if document is None or document.source_locator != item.source_locator:
                    raise ValueError("evidence has invalid document provenance")
                if item.quote not in document.content:
                    raise ValueError(
                        "evidence quote is absent from its source document"
                    )
                if not set(item.obligation_ids) <= obligation_ids:
                    raise ValueError("evidence references an unknown obligation")

    def _validate_summary(
        self,
        case: LanguageQueryCase,
        summary: EvidenceSummary,
        obligations: tuple[ResearchObligation, ...],
        prior: EvidenceSummary,
        candidate_evidence: tuple[EvidenceItem, ...],
    ) -> None:
        if not isinstance(summary, EvidenceSummary):
            raise ValueError("summary adapter must return EvidenceSummary")
        _case_identity_matches(case, summary)
        obligation_ids = {item.obligation_id for item in obligations}
        if {item.obligation_id for item in summary.assessments} != obligation_ids:
            raise ValueError("summary must assess every obligation exactly once")
        candidate_by_id = {item.evidence_id: item for item in candidate_evidence}
        if len(candidate_by_id) != len(candidate_evidence):
            raise ValueError("evidence IDs must remain unique across research waves")
        if summary.evidence != candidate_evidence:
            raise ValueError("summary rewrote or reordered accumulated evidence")
        summary_by_id = {item.evidence_id: item for item in summary.evidence}
        if set(summary_by_id) != set(candidate_by_id):
            raise ValueError(
                "summary evidence must contain all and only current evidence"
            )
        for evidence_id, item in candidate_by_id.items():
            if summary_by_id[evidence_id] != item:
                raise ValueError("summary rewrote or dropped prior evidence")
            if not set(item.obligation_ids) <= obligation_ids:
                raise ValueError("summary evidence references an unknown obligation")
        assessment_ids: set[str] = set()
        for assessment in summary.assessments:
            if not set(assessment.evidence_ids) <= set(summary_by_id):
                raise ValueError("assessment references unknown evidence")
            if assessment.status in {"supported", "contradicted"} and not (
                assessment.evidence_ids
            ):
                raise ValueError(
                    "supported or contradicted assessment requires evidence"
                )
            for evidence_id in assessment.evidence_ids:
                if assessment.obligation_id not in summary_by_id[
                    evidence_id
                ].obligation_ids:
                    raise ValueError(
                        "assessment evidence must link to its own obligation"
                    )
            if assessment.obligation_id in assessment_ids:
                raise ValueError("summary contains duplicate obligation assessments")
            assessment_ids.add(assessment.obligation_id)
        if summary.decision == "finalize" and summary.followups:
            raise ValueError("finalized summary cannot contain followups")
        task_ids = [item.task_id for item in summary.followups]
        query_keys = [_query_key(item.query) for item in summary.followups]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("follow-up task IDs must be unique")
        if len(query_keys) != len(set(query_keys)):
            raise ValueError("follow-up queries must be unique")
        for followup in summary.followups:
            if not set(followup.obligation_ids) <= obligation_ids:
                raise ValueError("follow-up references an unknown obligation")
            if not followup.obligation_ids:
                raise ValueError("follow-up must link to an obligation")
            assessment_by_id = {
                item.obligation_id: item for item in summary.assessments
            }
            if not any(
                assessment_by_id[obligation_id].status
                in {"missing", "contradicted"}
                for obligation_id in followup.obligation_ids
            ):
                raise ValueError("follow-up must target an unresolved obligation")
        # Prevent silent rewrites even if an adapter returns the same IDs in a
        # different order or changes an old evidence record's surrounding data.
        for item in prior.evidence:
            if summary_by_id.get(item.evidence_id) != item:
                raise ValueError("summary rewrote or dropped prior evidence")


__all__ = [
    "AgenticResearchLoop",
    "AnswerAdapter",
    "Decision",
    "EvidenceItem",
    "EvidenceSummary",
    "FinalAnswer",
    "FollowUp",
    "LanguageQueryCase",
    "ObligationAssessment",
    "ObligationStatus",
    "RankedDocument",
    "ReaderAdapter",
    "ReadingBatch",
    "ResearchLoopPolicy",
    "ResearchObligation",
    "ResearchRun",
    "SearchAdapter",
    "SearchBatch",
    "SearchTask",
    "StopReason",
    "SummaryAdapter",
]
