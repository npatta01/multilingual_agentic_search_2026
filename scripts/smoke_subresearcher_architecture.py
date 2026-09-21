"""Zero-provider synthetic contract check for the approved team architecture.

This is deliberately a mechanism test.  It proves packet boundaries, source
identity, admission accounting, and deterministic orchestration with in-memory
Japanese fixtures.  It does not test model semantics, retrieval quality, or
entailment.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from typing import Literal

from mast_retrieval.research.contracts import ResearchUsage
from mast_retrieval.research.loop import (
    EvidenceItem,
    LanguageQueryCase,
    RankedDocument,
    SearchBatch,
    SearchTask,
)
from mast_retrieval.subresearch import validate_research_answer

GLOBAL_SEARCH_CEILING = 40
MAX_WORKER_SEARCHES = 3
RAW_SENTINEL = "SYNTHETIC_RAW_DOCUMENT_SENTINEL_7F3A"
Outcome = Literal["supported", "partial", "missing"]


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _contains_text(value: object, needle: str) -> bool:
    if isinstance(value, str):
        return needle in value
    if isinstance(value, Mapping):
        return any(_contains_text(item, needle) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_contains_text(item, needle) for item in value)
    return False


@dataclass(frozen=True, slots=True)
class Need:
    need_id: str
    need: str
    acceptance_condition: str


@dataclass(frozen=True, slots=True)
class SourceDocument:
    document_id: str
    source_locator: str
    content: str
    claims: tuple[tuple[str, str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class CaseEnvelope:
    case: LanguageQueryCase
    needs: tuple[Need, ...]
    sources: tuple[SourceDocument, ...]

    def need(self, need_id: str) -> Need:
        for need in self.needs:
            if need.need_id == need_id:
                return need
        raise ValueError(f"unknown need: {need_id}")

    def source(self, document_id: str) -> SourceDocument:
        for source in self.sources:
            if source.document_id == document_id:
                return source
        raise ValueError(f"unknown source document: {document_id}")


@dataclass(frozen=True, slots=True)
class WorkerRequest:
    """The scoped worker envelope; intentionally has no complete question."""

    qid: str
    language: str
    question_sha256: str
    assignment_id: str
    need_id: str
    need: str
    acceptance_condition: str
    prior_fact_ids: tuple[str, ...]
    max_searches: int
    max_documents: int
    token_reservation: int
    cost_reservation_usd: float

    def as_dict(self) -> dict[str, object]:
        # Keep this explicit so adding a broad case field cannot silently widen
        # the worker context boundary.
        return {
            "qid": self.qid,
            "language": self.language,
            "question_sha256": self.question_sha256,
            "assignment_id": self.assignment_id,
            "need_id": self.need_id,
            "need": self.need,
            "acceptance_condition": self.acceptance_condition,
            "prior_fact_ids": list(self.prior_fact_ids),
            "max_searches": self.max_searches,
            "max_documents": self.max_documents,
            "token_reservation": self.token_reservation,
            "cost_reservation_usd": self.cost_reservation_usd,
        }


@dataclass(frozen=True, slots=True)
class CompactPacket:
    """Only validated citation windows and compact audit data cross to lead."""

    qid: str
    language: str
    question_sha256: str
    assignment_id: str
    need_id: str
    need: str
    status: Outcome
    attempted_queries: tuple[str, ...]
    document_ids: tuple[str, ...]
    evidence: tuple[EvidenceItem, ...]
    remaining_gap: str | None
    usage: ResearchUsage
    quote_sha256: tuple[tuple[str, str], ...] = ()
    boundary_validated: bool = False


class BudgetAdmissionError(ValueError):
    """Raised when a whole worker reservation cannot be admitted."""


@dataclass
class BudgetReservation:
    ledger: BudgetLedger
    owner: str
    searches: int
    tokens: int
    cost_usd: float
    used_searches: int = 0
    used_tokens: int = 0
    used_cost_usd: float = 0.0
    _closed: bool = False

    def consume(
        self, *, searches: int = 0, tokens: int = 0, cost_usd: float = 0.0
    ) -> None:
        if self._closed:
            raise ValueError("reservation is closed")
        if any(type(value) is not int or value < 0 for value in (searches, tokens)):
            raise ValueError("consumption counts must be non-negative integers")
        if cost_usd < 0:
            raise ValueError("consumed cost must be non-negative")
        if self.used_searches + searches > self.searches:
            raise ValueError("reservation search capacity exceeded")
        if self.used_tokens + tokens > self.tokens:
            raise ValueError("reservation token capacity exceeded")
        if self.used_cost_usd + cost_usd > self.cost_usd + 1e-12:
            raise ValueError("reservation cost capacity exceeded")
        with self.ledger._lock:
            self.used_searches += searches
            self.used_tokens += tokens
            self.used_cost_usd += cost_usd
            self.ledger._reserved_searches -= searches
            self.ledger._reserved_tokens -= tokens
            self.ledger._reserved_cost_usd -= cost_usd
            self.ledger._used_searches += searches
            self.ledger._used_tokens += tokens
            self.ledger._used_cost_usd += cost_usd

    def refund_unused(self) -> None:
        if self._closed:
            return
        with self.ledger._lock:
            unused_searches = self.searches - self.used_searches
            unused_tokens = self.tokens - self.used_tokens
            unused_cost = self.cost_usd - self.used_cost_usd
            self.ledger._reserved_searches -= unused_searches
            self.ledger._reserved_tokens -= unused_tokens
            self.ledger._reserved_cost_usd -= unused_cost
            self.ledger._refunded_searches += unused_searches
            self.ledger._refunded_tokens += unused_tokens
            self.ledger._refunded_cost_usd += unused_cost
            self.ledger._active_owners.remove(self.owner)
            self._closed = True


@dataclass
class BudgetLedger:
    """Thread-safe whole-wave admission with explicit unused-capacity refunds."""

    max_searches: int = GLOBAL_SEARCH_CEILING
    max_tokens: int = 2400
    max_cost_usd: float = 0.40
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _reserved_searches: int = field(default=0, init=False)
    _reserved_tokens: int = field(default=0, init=False)
    _reserved_cost_usd: float = field(default=0.0, init=False)
    _total_reserved_searches: int = field(default=0, init=False)
    _total_reserved_tokens: int = field(default=0, init=False)
    _total_reserved_cost_usd: float = field(default=0.0, init=False)
    _used_searches: int = field(default=0, init=False)
    _used_tokens: int = field(default=0, init=False)
    _used_cost_usd: float = field(default=0.0, init=False)
    _refunded_searches: int = field(default=0, init=False)
    _refunded_tokens: int = field(default=0, init=False)
    _refunded_cost_usd: float = field(default=0.0, init=False)
    _peak_reserved_searches: int = field(default=0, init=False)
    _active_owners: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        if (
            self.max_searches <= 0
            or self.max_searches > GLOBAL_SEARCH_CEILING
            or self.max_tokens <= 0
            or not math.isfinite(self.max_cost_usd)
            or self.max_cost_usd < 0
        ):
            raise ValueError("budget ceilings must be positive")

    def reserve(
        self,
        owner: str,
        *,
        searches: int,
        tokens: int,
        cost_usd: float,
    ) -> BudgetReservation:
        if searches <= 0 or searches > MAX_WORKER_SEARCHES:
            raise BudgetAdmissionError("worker search reservation must be 1 through 3")
        if tokens <= 0 or cost_usd < 0:
            raise BudgetAdmissionError(
                "worker token and dollar reservations are invalid"
            )
        with self._lock:
            if owner in self._active_owners:
                raise BudgetAdmissionError(
                    "assignment already has an active reservation"
                )
            if (
                self._used_searches + self._reserved_searches + searches
                > self.max_searches
            ):
                raise BudgetAdmissionError(
                    "search budget cannot admit whole worker wave"
                )
            if self._used_tokens + self._reserved_tokens + tokens > self.max_tokens:
                raise BudgetAdmissionError(
                    "token budget cannot admit whole worker wave"
                )
            if (
                self._used_cost_usd + self._reserved_cost_usd + cost_usd
                > self.max_cost_usd + 1e-12
            ):
                raise BudgetAdmissionError(
                    "dollar budget cannot admit whole worker wave"
                )
            self._active_owners.add(owner)
            self._reserved_searches += searches
            self._reserved_tokens += tokens
            self._reserved_cost_usd += cost_usd
            self._total_reserved_searches += searches
            self._total_reserved_tokens += tokens
            self._total_reserved_cost_usd += cost_usd
            self._peak_reserved_searches = max(
                self._peak_reserved_searches, self._reserved_searches
            )
        return BudgetReservation(self, owner, searches, tokens, cost_usd)

    def record_usage(
        self, *, searches: int = 0, tokens: int = 0, cost_usd: float = 0.0
    ) -> None:
        """Charge work that is outside a worker reservation (the initial search)."""
        if searches < 0 or tokens < 0 or cost_usd < 0:
            raise ValueError("usage must be non-negative")
        with self._lock:
            if (
                self._used_searches + self._reserved_searches + searches
                > self.max_searches
            ):
                raise BudgetAdmissionError("search budget exceeded")
            if self._used_tokens + self._reserved_tokens + tokens > self.max_tokens:
                raise BudgetAdmissionError("token budget exceeded")
            if (
                self._used_cost_usd + self._reserved_cost_usd + cost_usd
                > self.max_cost_usd + 1e-12
            ):
                raise BudgetAdmissionError("dollar budget exceeded")
            self._used_searches += searches
            self._used_tokens += tokens
            self._used_cost_usd += cost_usd

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "max_searches": self.max_searches,
                "max_tokens": self.max_tokens,
                "max_cost_usd": self.max_cost_usd,
                "reserved_searches": self._total_reserved_searches,
                "reserved_tokens": self._total_reserved_tokens,
                "reserved_cost_usd": self._total_reserved_cost_usd,
                "active_reserved_searches": self._reserved_searches,
                "active_reserved_tokens": self._reserved_tokens,
                "active_reserved_cost_usd": self._reserved_cost_usd,
                "used_searches": self._used_searches,
                "used_tokens": self._used_tokens,
                "used_cost_usd": self._used_cost_usd,
                "refunded_searches": self._refunded_searches,
                "refunded_tokens": self._refunded_tokens,
                "refunded_cost_usd": self._refunded_cost_usd,
                "peak_reserved_searches": self._peak_reserved_searches,
            }


class EvidenceBoundaryValidator:
    """Validates raw source windows before a packet is handed to the lead."""

    def __init__(self, envelope: CaseEnvelope) -> None:
        self.envelope = envelope

    def validate_packet(self, packet: CompactPacket) -> CompactPacket:
        case = self.envelope.case
        if (
            packet.qid != case.qid
            or packet.language != case.language
            or packet.question_sha256 != case.question_sha256
        ):
            raise ValueError("packet has mismatched case identity")
        need = self.envelope.need(packet.need_id)
        if packet.need != need.need:
            raise ValueError("packet silently changed its parent need")
        if len(packet.document_ids) != len(set(packet.document_ids)):
            raise ValueError("packet document IDs must be unique")
        if len(packet.evidence) != len({item.evidence_id for item in packet.evidence}):
            raise ValueError("duplicate evidence IDs in packet")
        if packet.status in {"supported", "partial"} and not packet.evidence:
            raise ValueError(f"{packet.status} packet requires validated evidence")
        if packet.status == "supported" and packet.remaining_gap is not None:
            raise ValueError("supported packet cannot retain a remaining gap")
        if packet.status != "supported" and packet.remaining_gap is None:
            raise ValueError(f"{packet.status} packet requires a remaining gap")
        attested = dict(packet.quote_sha256)
        if len(attested) != len(packet.quote_sha256):
            raise ValueError("duplicate evidence attestations")
        for item in packet.evidence:
            if item.evidence_id not in attested:
                raise ValueError("packet is missing a source quote attestation")
            if item.obligation_ids != (packet.need_id,):
                raise ValueError("evidence belongs to another parent need")
            source = self.envelope.source(item.document_id)
            if item.document_id not in packet.document_ids:
                raise ValueError("evidence document was not selected")
            if item.source_locator != source.source_locator:
                raise ValueError("evidence has mismatched source locator")
            if item.quote not in source.content:
                raise ValueError("evidence has an invalid exact source quote")
            claim = next(
                (claim for claim in source.claims if claim[0] == item.evidence_id),
                None,
            )
            if claim != (item.evidence_id, packet.need_id, item.quote):
                raise ValueError("evidence fact/need binding is invalid")
            if attested[item.evidence_id] != _sha256(item.quote):
                raise ValueError("evidence quote attestation does not match quote")
        return replace(packet, boundary_validated=True)


class SyntheticRetriever:
    def __init__(self, envelope: CaseEnvelope) -> None:
        self.envelope = envelope
        self.queries: list[str] = []

    def initial(self) -> SearchBatch:
        case = self.envelope.case
        task = SearchTask.from_case(
            case,
            task_id=f"{case.qid}:initial",
            query=case.question,
            purpose="untouched native-language initial query",
            obligation_ids=tuple(need.need_id for need in self.envelope.needs),
            result_limit=1,
            wave_index=0,
            original_query=True,
        )
        self.queries.append(task.query)
        source = self.envelope.source("D-initial")
        return SearchBatch(
            qid=case.qid,
            language=case.language,
            question_sha256=case.question_sha256,
            task_id=task.task_id,
            query_sha256=_sha256(task.query),
            documents=(
                RankedDocument(
                    source.document_id,
                    1,
                    source.source_locator,
                    source.content,
                ),
            ),
        )


class SyntheticReader:
    def __init__(self, envelope: CaseEnvelope) -> None:
        self.envelope = envelope

    def initial_packet(self, batch: SearchBatch, *, mode: str) -> CompactPacket:
        case = self.envelope.case
        source = self.envelope.source(batch.documents[0].document_id)
        evidence: tuple[EvidenceItem, ...] = ()
        if mode != "best_effort":
            fact_id, need_id, quote = source.claims[0]
            evidence = (
                EvidenceItem(
                    fact_id,
                    source.document_id,
                    source.source_locator,
                    quote,
                    (need_id,),
                ),
            )
        return self._packet(
            assignment_id="initial-reader",
            need_id="need-a",
            status="partial" if evidence else "missing",
            query=case.question,
            source=source,
            evidence=evidence,
            remaining_gap="worker verification remains"
            if evidence
            else "no initial support",
        )

    def worker_packet(
        self,
        request: WorkerRequest,
        *,
        outcome: Outcome,
        document_id: str,
    ) -> CompactPacket:
        source = self.envelope.source(document_id)
        evidence: tuple[EvidenceItem, ...] = ()
        if outcome in {"supported", "partial"}:
            fact_id, need_id, quote = source.claims[0]
            evidence = (
                EvidenceItem(
                    fact_id,
                    source.document_id,
                    source.source_locator,
                    quote,
                    (need_id,),
                ),
            )
        return self._packet(
            assignment_id=request.assignment_id,
            need_id=request.need_id,
            status=outcome,
            query=f"{request.need_id} grounded anchor",
            source=source,
            evidence=evidence,
            remaining_gap=None
            if outcome == "supported"
            else "acceptance condition remains open",
        )

    def _packet(
        self,
        *,
        assignment_id: str,
        need_id: str,
        status: Outcome,
        query: str,
        source: SourceDocument,
        evidence: tuple[EvidenceItem, ...],
        remaining_gap: str | None,
    ) -> CompactPacket:
        case = self.envelope.case
        return CompactPacket(
            qid=case.qid,
            language=case.language,
            question_sha256=case.question_sha256,
            assignment_id=assignment_id,
            need_id=need_id,
            need=self.envelope.need(need_id).need,
            status=status,
            attempted_queries=(query,),
            document_ids=(source.document_id,),
            evidence=evidence,
            remaining_gap=remaining_gap,
            usage=ResearchUsage(searches=1, documents=1),
            quote_sha256=tuple(
                (item.evidence_id, _sha256(item.quote)) for item in evidence
            ),
        )


class LeadLedger:
    """Lead-side ledger: no source documents or worker traces are stored."""

    def __init__(
        self,
        case: LanguageQueryCase,
        needs: Sequence[Need],
        assignment_needs: Mapping[str, str],
    ) -> None:
        self.case = case
        self.assignment_needs = dict(assignment_needs)
        self.statuses = {need.need_id: "missing" for need in needs}
        self.evidence: list[EvidenceItem] = []
        self.received_packets: list[CompactPacket] = []

    def merge_packet(self, packet: CompactPacket) -> None:
        if not packet.boundary_validated:
            raise ValueError("lead accepts only boundary-validated packets")
        if (
            packet.qid != self.case.qid
            or packet.language != self.case.language
            or packet.question_sha256 != self.case.question_sha256
        ):
            raise ValueError("packet has mismatched case identity")
        expected_need = self.assignment_needs.get(packet.assignment_id)
        if expected_need is None:
            raise ValueError("packet assignment is not admitted")
        if packet.need_id != expected_need:
            raise ValueError("packet silently changed its parent need")
        known_ids = {item.evidence_id for item in self.evidence}
        if known_ids.intersection(item.evidence_id for item in packet.evidence):
            raise ValueError("duplicate evidence cannot enter lead ledger")
        self.evidence.extend(packet.evidence)
        self.received_packets.append(packet)
        current = self.statuses[packet.need_id]
        if packet.status == "supported":
            self.statuses[packet.need_id] = "supported"
        elif packet.status == "partial" and current != "supported":
            self.statuses[packet.need_id] = "partial"

    def answer(self) -> dict[str, object]:
        cited = tuple(item.evidence_id for item in self.evidence)
        unresolved = tuple(
            need_id
            for need_id, status in self.statuses.items()
            if status != "supported"
        )
        if all(status == "supported" for status in self.statuses.values()):
            evidence_status = "supported"
        elif cited:
            evidence_status = "partial"
        else:
            evidence_status = "best_effort"
        payload = {
            "answer": "Synthetic terminal answer from the compact evidence ledger.",
            "evidence_status": evidence_status,
            "cited_fact_ids": list(cited),
            "unresolved": list(unresolved),
        }
        validated = validate_research_answer(
            payload,
            allowed_fact_ids={item.evidence_id for item in self.evidence},
        )
        return {
            "answer": validated.answer,
            "evidence_status": validated.evidence_status,
            "cited_fact_ids": list(validated.cited_fact_ids),
            "unresolved": list(validated.unresolved),
        }


class _Worker:
    def __init__(
        self,
        request: WorkerRequest,
        reader: SyntheticReader,
        reservation: BudgetReservation,
        outcome: Outcome,
        document_id: str,
        start_gate: threading.Barrier,
        completion_order: list[str],
        completion_lock: threading.Lock,
        fast_worker_finished: threading.Event,
    ) -> None:
        self.request = request
        self.reader = reader
        self.reservation = reservation
        self.outcome = outcome
        self.document_id = document_id
        self.start_gate = start_gate
        self.completion_order = completion_order
        self.completion_lock = completion_lock
        self.fast_worker_finished = fast_worker_finished

    def run(self) -> CompactPacket:
        try:
            self.start_gate.wait(timeout=2)
            if self.request.assignment_id == "worker-a":
                self.fast_worker_finished.wait(timeout=2)
            self.reservation.consume(searches=1, tokens=20)
            packet = self.reader.worker_packet(
                self.request,
                outcome=self.outcome,
                document_id=self.document_id,
            )
            with self.completion_lock:
                self.completion_order.append(self.request.assignment_id)
                if self.request.assignment_id == "worker-b":
                    self.fast_worker_finished.set()
            return packet
        finally:
            self.reservation.refund_unused()


class ArchitectureHarness:
    def __init__(self, mode: str) -> None:
        if mode not in {
            "supported",
            "partial",
            "best_effort",
            "no_yield_independent",
            "budget_denied",
        }:
            raise ValueError("unknown synthetic smoke mode")
        question = "  研究対象は誰で、いつ発表されましたか？\t\n"
        case = LanguageQueryCase(qid="synthetic-ja-1", language="ja", question=question)
        needs = (
            Need("need-a", "identify the subject", "a named subject is grounded"),
            Need("need-b", "identify the publication date", "a date is grounded"),
        )
        sources = (
            SourceDocument(
                "D-initial",
                "synthetic://initial",
                f"{RAW_SENTINEL}\n初期記録は四月に公表された。",
                (("initial-context", "need-a", "初期記録は四月に公表された。"),),
            ),
            SourceDocument(
                "D-a",
                "synthetic://a",
                f"{RAW_SENTINEL}\n対象者はアオイである。",
                (("fact-a", "need-a", "対象者はアオイである。"),),
            ),
            SourceDocument(
                "D-b",
                "synthetic://b",
                f"{RAW_SENTINEL}\n発表日は二〇二四年四月である。",
                (("fact-b", "need-b", "発表日は二〇二四年四月である。"),),
            ),
        )
        self.mode = mode
        self.envelope = CaseEnvelope(case, needs, sources)
        self.retriever = SyntheticRetriever(self.envelope)
        self.reader = SyntheticReader(self.envelope)
        self.validator = EvidenceBoundaryValidator(self.envelope)
        self.budget = BudgetLedger(max_searches=4 if mode == "budget_denied" else 40)
        self.lead = LeadLedger(
            case,
            needs,
            {"initial-reader": "need-a", "worker-a": "need-a", "worker-b": "need-b"},
        )
        self.requests: dict[str, WorkerRequest] = {}
        self.packets: dict[str, CompactPacket] = {}
        self.completion_order: list[str] = []
        self.dispatch_started = False

    def run(self) -> dict[str, object]:
        case = self.envelope.case
        self.budget.record_usage(searches=1)
        initial_batch = self.retriever.initial()
        initial_packet = self.reader.initial_packet(
            initial_batch,
            mode="best_effort" if self.mode == "budget_denied" else self.mode,
        )
        self.lead.merge_packet(self.validator.validate_packet(initial_packet))

        outcomes: dict[str, Outcome]
        if self.mode == "supported":
            outcomes = {"worker-a": "supported", "worker-b": "supported"}
        elif self.mode == "partial":
            outcomes = {"worker-a": "supported", "worker-b": "partial"}
        elif self.mode == "best_effort":
            outcomes = {"worker-a": "missing", "worker-b": "missing"}
        else:
            outcomes = {"worker-a": "missing", "worker-b": "supported"}
        worker_specs = (
            ("worker-a", "need-a", outcomes["worker-a"], "D-a"),
            ("worker-b", "need-b", outcomes["worker-b"], "D-b"),
        )
        for assignment_id, need_id, _outcome, _document_id in worker_specs:
            need = self.envelope.need(need_id)
            self.requests[assignment_id] = WorkerRequest(
                qid=case.qid,
                language=case.language,
                question_sha256=case.question_sha256,
                assignment_id=assignment_id,
                need_id=need_id,
                need=need.need,
                acceptance_condition=need.acceptance_condition,
                prior_fact_ids=tuple(
                    item.evidence_id
                    for item in self.lead.evidence
                    if need_id in item.obligation_ids
                ),
                max_searches=MAX_WORKER_SEARCHES,
                max_documents=15,
                token_reservation=180,
                cost_reservation_usd=0.05,
            )
        reservations: dict[str, BudgetReservation] = {}
        try:
            for assignment_id, _need_id, _outcome, _document_id in worker_specs:
                request = self.requests[assignment_id]
                reservations[assignment_id] = self.budget.reserve(
                    assignment_id,
                    searches=request.max_searches,
                    tokens=request.token_reservation,
                    cost_usd=request.cost_reservation_usd,
                )
        except Exception:
            for reservation in reservations.values():
                reservation.refund_unused()
            if self.mode != "budget_denied":
                raise
            return self._result(
                answer=self.lead.answer(),
                budget=self.budget.snapshot(),
                stop_reason="budget_admission_denied",
            )

        start_gate = threading.Barrier(len(worker_specs))
        fast_worker_finished = threading.Event()
        completion_lock = threading.Lock()
        futures = {}
        self.dispatch_started = True
        with ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="synthetic-worker"
        ) as pool:
            for assignment_id, _need_id, outcome, document_id in worker_specs:
                futures[
                    pool.submit(
                        _Worker(
                            self.requests[assignment_id],
                            self.reader,
                            reservations[assignment_id],
                            outcome,
                            document_id,
                            start_gate,
                            self.completion_order,
                            completion_lock,
                            fast_worker_finished,
                        ).run
                    )
                ] = assignment_id
            completed: dict[str, CompactPacket] = {}
            for future in as_completed(futures):
                assignment_id = futures[future]
                completed[assignment_id] = self.validator.validate_packet(
                    future.result()
                )

        self.packets.update(completed)
        for assignment_id in sorted(completed):
            self.lead.merge_packet(completed[assignment_id])

        return self._result(
            answer=self.lead.answer(),
            budget=self.budget.snapshot(),
            stop_reason="workers_complete",
        )

    def _result(
        self,
        *,
        answer: Mapping[str, object],
        budget: Mapping[str, int | float],
        stop_reason: str,
    ) -> dict[str, object]:
        case = self.envelope.case
        request_payloads = {
            key: request.as_dict() for key, request in self.requests.items()
        }
        worker_assignments = [
            packet.assignment_id
            for packet in self.lead.received_packets
            if packet.assignment_id.startswith("worker-")
        ]
        return {
            "status": "passed",
            "mode": self.mode,
            "stop_reason": stop_reason,
            "evidence_status": answer["evidence_status"],
            "unresolved_needs": answer["unresolved"],
            "first_query_untouched": self.retriever.queries == [case.question],
            "source_language_preserved": case.language == "ja",
            "lead_saw_raw_sentinel": RAW_SENTINEL in repr(self.lead.received_packets),
            "lead_saw_worker_trace": hasattr(self.lead, "worker_trace"),
            "lead_has_source_documents": hasattr(self.lead, "sources"),
            "worker_requests_contain_complete_question": _contains_text(
                request_payloads, case.question
            ),
            "worker_request_need_sets": {
                key: [value["need_id"]]
                for key, value in sorted(request_payloads.items())
            },
            "worker_request_prior_fact_ids": {
                key: value["prior_fact_ids"]
                for key, value in sorted(request_payloads.items())
            },
            "workers_completed_in": list(self.completion_order),
            "merged_assignment_order": worker_assignments,
            "deterministic_merge": worker_assignments == ["worker-a", "worker-b"],
            "dispatched_worker_ids": (
                sorted(self.requests) if self.dispatch_started else []
            ),
            "fast_worker_finished_before_slow_worker": self.completion_order
            == ["worker-b", "worker-a"],
            "per_worker_search_limit": max(
                (request.max_searches for request in self.requests.values()), default=0
            ),
            "per_worker_document_limit": max(
                (request.max_documents for request in self.requests.values()), default=0
            ),
            "global_search_ceiling": GLOBAL_SEARCH_CEILING,
            "global_searches_used": budget["used_searches"],
            "global_worker_searches_used": max(0, budget["used_searches"] - 1),
            "budget": dict(budget),
            "provider_calls": 0,
            "gpu_calls": 0,
        }


def make_harness(mode: str = "supported") -> ArchitectureHarness:
    return ArchitectureHarness(mode)


def run_scenario(mode: str) -> dict[str, object]:
    return make_harness(mode).run()


def run_scenarios() -> dict[str, object]:
    scenario_modes = (
        "supported",
        "partial",
        "best_effort",
        "no_yield_independent",
        "budget_denied",
    )
    results: dict[str, dict[str, object]] = {}
    for mode in scenario_modes:
        try:
            result = run_scenario(mode)
            checks = (
                result["first_query_untouched"]
                and result["source_language_preserved"]
                and not result["lead_saw_raw_sentinel"]
                and not result["lead_saw_worker_trace"]
                and not result["worker_requests_contain_complete_question"]
                and result["per_worker_search_limit"] <= MAX_WORKER_SEARCHES
                and result["global_searches_used"] <= GLOBAL_SEARCH_CEILING
                and result["budget"]["active_reserved_searches"] == 0
                and result["budget"]["refunded_searches"] > 0
                and (
                    result["mode"] != "budget_denied"
                    or result["stop_reason"] == "budget_admission_denied"
                )
            )
            result["status"] = "passed" if checks else "failed"
            results[mode] = result
        except Exception as error:  # pragma: no cover - surfaced in JSON output
            results[mode] = {"status": "failed", "error": str(error)}
    overall = all(result["status"] == "passed" for result in results.values())
    return {
        "schema": "mast-synthetic-subresearcher-architecture-smoke-v1",
        "status": "passed" if overall else "failed",
        "provider_calls": 0,
        "gpu_calls": 0,
        "cache_hits": 0,
        "cost_usd": 0.0,
        "scenarios": results,
        "limits": {
            "max_searches_per_worker": MAX_WORKER_SEARCHES,
            "max_documents_per_worker": 15,
            "global_search_ceiling": GLOBAL_SEARCH_CEILING,
        },
        "gaps": [
            "Live provider, retrieval, cache, model semantics, entailment, and "
            "human adjudication remain untested.",
            "The synthetic fixture does not establish multilingual accuracy or "
            "production scheduler behavior.",
        ],
    }


def main() -> int:
    summary = run_scenarios()
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
