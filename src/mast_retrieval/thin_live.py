"""Small live adapters for the thin controller canary.

The module keeps the controller's pure contracts separate from the private
retrieval and provider boundaries. Raw passage text is accepted only by the
reader adapter; all worker handoffs are compact quote/report structures.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import msgspec

from mast_retrieval.artifact_store import ArtifactStoreError
from mast_retrieval.llm_cache import LLMCacheIdentity, LLMResponseCache
from mast_retrieval.openrouter import call_openrouter
from mast_retrieval.question_aware_reader import (
    ReaderNeed,
    ReaderOutputInvalid,
    ReaderTransportFailure,
    build_reader_request,
    generate_cached_reader,
)
from mast_retrieval.rag import (
    CostBudget,
    CostCapExceeded,
    EvidenceBundle,
    build_evidence_bundle,
    safe_max_request_cost_usd,
)
from mast_retrieval.research.raw_retrieval import FullCorpusRawRetriever
from mast_retrieval.thin_controller import (
    CaseIdentity,
    ControllerLimits,
    FinalAnswer,
    InitialReport,
    LeadBackend,
    LeadDecision,
    QuoteRecord,
    ReaderBackend,
    ResearchAssignment,
    ResearcherBackend,
    ResearchReport,
    SearchBackend,
    SearchEvent,
    SearchResult,
    SourcePassage,
    WorkerTools,
)
from mast_retrieval.types import Passage, ScoredPassage

CANARY_RUN_ID = "mast-thin-controller-canary-v5"
CANARY_QIDS = ("ar-684", "ml-798", "ru-10")
MAX_COST_USD = 6.0
PINNED_MODEL = "openai/gpt-5.6-luna-20260709"
PINNED_MODEL_ALIASES = frozenset({PINNED_MODEL, "openai/gpt-5.6-luna"})
PINNED_MODEL_REVISION = PINNED_MODEL
PINNED_PROVIDER = "OpenAI"
READER_MAX_TOKENS = 65_536
WORKER_MAX_TOKENS = 4_096
FINALIZER_MAX_TOKENS = 8_192
RRF_RANK_CONSTANT = 60.0
SEARCH_RESULT_PASSAGES = 50
CONTROLLER_LIMITS = ControllerLimits(
    max_total_searches=40,
    max_workers_per_wave=3,
    max_searches_per_assignment=3,
    max_total_reads=80,
    max_reads_per_assignment=5,
)
STRUCTURED_PROVIDER_OPTIONS = {
    "order": [PINNED_PROVIDER],
    "allow_fallbacks": False,
    "require_parameters": True,
    "data_collection": "deny",
}


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def compact_prompt_context(values: Sequence[str], *, max_chars: int = 160) -> str:
    """Return stable opaque labels for diagnostics that must not expose text."""

    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    labels = [f"item-{_sha256(value)[:16]}" for value in values]
    return ", ".join(labels)[:max_chars]


class StructuredCallFailure(RuntimeError):
    """A structured worker call could not be dispatched within the budget."""


class _StructuredCacheRecord(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    schema: str
    request_sha256: str
    model_requested: str
    model_returned: str
    provider: str
    usage: dict[str, Any]
    latency_seconds: float
    content: str


@dataclass(frozen=True, slots=True)
class StructuredCallResult:
    payload: Any
    cache_hit: bool
    provider_calls: int
    cost_usd: float
    validation_failed: bool
    request: Mapping[str, Any]


def _response_content(raw: Mapping[str, Any]) -> str:
    choices = raw.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("provider response choices are unavailable")
    first = choices[0]
    if not isinstance(first, Mapping):
        raise ValueError("provider response choice is invalid")
    message = first.get("message")
    if not isinstance(message, Mapping) or not isinstance(
        message.get("content"), str
    ):
        raise ValueError("provider response content is unavailable")
    return str(message["content"])


def _usage_cost(raw: Mapping[str, Any], fallback: float) -> float:
    usage = raw.get("usage")
    if isinstance(usage, Mapping):
        value = usage.get("cost")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if math.isfinite(float(value)) and float(value) >= 0:
                return float(value)
    return fallback


def _structured_call(
    body: Mapping[str, Any],
    *,
    cache: LLMResponseCache,
    budget: CostBudget,
    response_type: type[Any],
    fallback: Any,
    provider_call: Callable[[Mapping[str, Any]], tuple[dict[str, Any], float]] = (
        call_openrouter
    ),
    cache_schema: str = "mast-thin-controller-structured-v1",
) -> StructuredCallResult:
    """Cache, budget, decode, and safely fall back for one compact call."""

    request = dict(body)
    request.setdefault("model", PINNED_MODEL)
    request.setdefault("max_tokens", WORKER_MAX_TOKENS)
    request.setdefault("reasoning", {"effort": "medium"})
    request["provider"] = dict(STRUCTURED_PROVIDER_OPTIONS)
    identity = LLMCacheIdentity(
        schema=cache_schema,
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1/chat/completions",
        model=str(request["model"]),
        request=request,
    )
    try:
        cached = cache.read(identity, _StructuredCacheRecord)
    except ArtifactStoreError:
        cached = None
    if cached is not None and (
        cached.model_returned not in PINNED_MODEL_ALIASES
        or cached.provider != PINNED_PROVIDER
    ):
        cache.store.evict_local(identity.object_key(cache.namespace))
        cached = None
    if cached is not None:
        try:
            payload = msgspec.json.decode(cached.content, type=response_type)
        except (msgspec.DecodeError, msgspec.ValidationError, ValueError, TypeError):
            payload = fallback
            validation_failed = True
        else:
            validation_failed = False
        return StructuredCallResult(
            payload,
            True,
            0,
            0.0,
            validation_failed,
            request,
        )

    reservation = safe_max_request_cost_usd(
        request,
        input_price_usd_per_million=0.20,
        output_price_usd_per_million=1.20,
    )
    try:
        budget.ensure_call_allowed(reservation)
    except CostCapExceeded as exc:
        raise StructuredCallFailure(
            "structured call exceeds shared cost budget"
        ) from exc
    budget.record_call()
    try:
        raw, latency = provider_call(request)
    except (OSError, RuntimeError) as exc:
        if getattr(exc, "dispatched", False) is True:
            budget.charge_unknown(reservation)
        raise StructuredCallFailure("structured provider call failed") from exc
    cost = _usage_cost(raw, reservation)
    try:
        budget.charge(cost, reserved_cost_usd=reservation)
    except CostCapExceeded as exc:
        raise StructuredCallFailure("structured provider cost exceeded budget") from exc
    try:
        content = _response_content(raw)
        payload = msgspec.json.decode(content, type=response_type)
    except (msgspec.DecodeError, msgspec.ValidationError, ValueError, TypeError):
        return StructuredCallResult(
            fallback,
            False,
            1,
            cost,
            True,
            request,
        )
    returned_model = raw.get("model")
    returned_provider = raw.get("provider")
    if (
        returned_model not in PINNED_MODEL_ALIASES
        or returned_provider != PINNED_PROVIDER
    ):
        return StructuredCallResult(
            fallback,
            False,
            1,
            cost,
            True,
            request,
        )
    record = _StructuredCacheRecord(
        schema=cache_schema,
        request_sha256=_sha256(_json(request).decode("utf-8")),
        model_requested=str(request["model"]),
        model_returned=str(returned_model),
        provider=str(returned_provider),
        usage=dict(raw.get("usage", {}))
        if isinstance(raw.get("usage"), Mapping)
        else {"cost": cost},
        latency_seconds=float(latency),
        content=content,
    )
    try:
        cache.write(identity, record, _StructuredCacheRecord)
    except ArtifactStoreError:
        pass
    return StructuredCallResult(payload, False, 1, cost, False, request)


class HybridSearchBackend(SearchBackend):
    """Run dense and one shared passage BM25 index, then fuse with RRF."""

    def __init__(
        self,
        *,
        dense_source: Callable[[str], Sequence[ScoredPassage]],
        passages: Sequence[Passage],
        top_k: int = SEARCH_RESULT_PASSAGES,
        rrf_rank_constant: float = RRF_RANK_CONSTANT,
    ) -> None:
        if top_k <= 0 or not math.isfinite(rrf_rank_constant) or rrf_rank_constant <= 0:
            raise ValueError("hybrid search bounds are invalid")
        from mast_retrieval.lexical import BM25Index

        self.dense_source = dense_source
        self.passages = tuple(passages)
        self.bm25 = BM25Index.from_passages(self.passages)
        self.top_k = top_k
        self.rrf_rank_constant = rrf_rank_constant
        self.dense_calls = 0
        self.bm25_calls = 0

    def search(self, case: CaseIdentity, event: SearchEvent) -> SearchResult:
        if event.qid != case.qid or event.case_question_sha256 != case.question_sha256:
            raise ValueError("search event case identity mismatch")
        if event.original_query != (event.query == case.question):
            raise ValueError("search event original-query identity is invalid")
        if _sha256(event.query) != event.search_query_sha256:
            raise ValueError("search event query hash is invalid")
        dense = tuple(self.dense_source(event.query))
        self.dense_calls += 1
        lexical = self.bm25.search(event.query, self.top_k)
        self.bm25_calls += 1
        by_id = {item.passage.passage_id: item.passage for item in lexical}
        by_id.update({item.passage.passage_id: item.passage for item in dense})
        ranks: dict[str, float] = {}
        for rank, item in enumerate(dense, start=1):
            ranks[item.passage.passage_id] = ranks.get(item.passage.passage_id, 0.0) + (
                1.0 / (self.rrf_rank_constant + rank)
            )
        for rank, item in enumerate(lexical, start=1):
            ranks[item.passage.passage_id] = ranks.get(item.passage.passage_id, 0.0) + (
                1.0 / (self.rrf_rank_constant + rank)
            )
        ordered = sorted(ranks, key=lambda pid: (-ranks[pid], pid))[: self.top_k]
        return SearchResult(
            event=event,
            passages=tuple(
                SourcePassage(
                    document_id=by_id[pid].docid,
                    passage_id=by_id[pid].passage_id,
                    text=by_id[pid].text,
                )
                for pid in ordered
            ),
        )


def _as_passage(row: SourcePassage, ordinal: int) -> Passage:
    return Passage(
        passage_id=row.passage_id,
        docid=row.document_id,
        ordinal=ordinal,
        start_char=0,
        end_char=len(row.text),
        text=row.text,
        text_sha256=_sha256(row.text),
    )


def build_reader_bundle(case: CaseIdentity, result: SearchResult) -> EvidenceBundle:
    passages = tuple(
        ScoredPassage(_as_passage(row, index), 1.0 / (index + 1))
        for index, row in enumerate(result.passages)
    )
    return build_evidence_bundle(
        qid=case.qid,
        language=case.language,
        question=case.question,
        retrieved_docids=tuple(dict.fromkeys(row.passage.docid for row in passages)),
        reranked_passages=passages,
        passage_limit=len(passages),
    )


def _quote_records(
    case: CaseIdentity,
    bundle: EvidenceBundle,
    facts: Sequence[Any],
) -> tuple[QuoteRecord, ...]:
    source = {row.passage_id: row for row in bundle.passages}
    quotes: list[QuoteRecord] = []
    for fact in facts:
        text = str(getattr(fact, "text", "")).strip()
        for span in tuple(getattr(fact, "spans", ())):
            passage = source.get(str(getattr(span, "source_passage_id", "")))
            exact = str(getattr(span, "exact_quote", ""))
            if passage is None or not exact or exact not in passage.text:
                continue
            if case.question in text or case.question in exact:
                continue
            quote_id = "quote-" + _sha256(
                f"{case.qid}\0{passage.docid}\0{passage.passage_id}\0{text}\0{exact}"
            )[:32]
            quotes.append(
                QuoteRecord(
                    quote_id=quote_id,
                    document_id=passage.docid,
                    passage_id=passage.passage_id,
                    exact_quote=exact,
                    observation=text[:1000] or "Reader extracted a supported fact.",
                )
            )
    unique: dict[str, QuoteRecord] = {}
    for quote in quotes:
        unique.setdefault(quote.quote_id, quote)
    return tuple(unique.values())


def _reader_reservation(
    bundle: EvidenceBundle, focused_need: ReaderNeed | None
) -> float:
    requests = (
        build_reader_request(
            bundle,
            focused_need=focused_need,
            model=PINNED_MODEL,
            model_revision=PINNED_MODEL_REVISION,
            provider=PINNED_PROVIDER,
            max_tokens=READER_MAX_TOKENS,
            reading_scope="packet",
        ),
        build_reader_request(
            bundle,
            focused_need=focused_need,
            repair=True,
            validation_errors=("reader_transport_failure",),
            model=PINNED_MODEL,
            model_revision=PINNED_MODEL_REVISION,
            provider=PINNED_PROVIDER,
            max_tokens=READER_MAX_TOKENS,
            reading_scope="packet",
        ),
    )
    return max(
        safe_max_request_cost_usd(
            request,
            input_price_usd_per_million=0.20,
            output_price_usd_per_million=1.20,
        )
        for request in requests
    )


class CachedLunaReaderBackend(ReaderBackend):
    """Keep source bytes inside the existing cached reader boundary."""

    def __init__(
        self,
        *,
        cache: LLMResponseCache,
        budget: CostBudget,
        provider_call: Callable[[Mapping[str, Any]], tuple[dict[str, Any], float]] = (
            call_openrouter
        ),
    ) -> None:
        self.cache = cache
        self.budget = budget
        self.provider_call = provider_call
        self.provider_calls = 0
        self.cache_hits = 0
        self.cost_usd = 0.0

    def _read(
        self,
        case: CaseIdentity,
        result: SearchResult,
        *,
        focused_question: str | None,
    ) -> tuple[QuoteRecord, ...]:
        bundle = build_reader_bundle(case, result)
        starting_provider_calls = self.budget.provider_calls
        focused_need = None
        if focused_question is not None:
            focused_need = ReaderNeed(
                need_id="focused-gap",
                need=focused_question[:1000],
                acceptance_condition="A source-backed fact resolves the focused gap.",
                focused_query=focused_question,
            )
        try:
            generated = generate_cached_reader(
                bundle,
                cache=self.cache,
                provider_call=self.provider_call,
                budget=self.budget,
                focused_need=focused_need,
                model=PINNED_MODEL,
                model_revision=PINNED_MODEL_REVISION,
                provider=PINNED_PROVIDER,
                max_tokens=READER_MAX_TOKENS,
                reading_scope="packet",
            )
        except ReaderTransportFailure as exc:
            dispatched_failures = max(
                0,
                self.budget.provider_calls
                - starting_provider_calls
                - exc.provider_calls,
            )
            if dispatched_failures:
                reservation = _reader_reservation(bundle, focused_need)
                for _ in range(dispatched_failures):
                    self.budget.charge_unknown(reservation)
            return ()
        except (ReaderOutputInvalid, CostCapExceeded):
            return ()
        self.provider_calls += generated.provider_calls
        self.cache_hits += int(generated.cache_hit)
        self.cost_usd += generated.new_reported_cost_usd
        return _quote_records(case, bundle, generated.record.facts)

    def read_initial(self, case: CaseIdentity, result: SearchResult) -> InitialReport:
        quotes = self._read(case, result, focused_question=None)
        summary = "; ".join(quote.observation for quote in quotes)[:2000]
        return InitialReport(case.qid, case.question_sha256, quotes, summary)

    def read_document(
        self,
        case_identity: tuple[str, str],
        result: SearchResult,
        focused_question: str,
    ) -> tuple[QuoteRecord, ...]:
        case = CaseIdentity(
            qid=case_identity[0],
            language=case_identity[0].split("-", 1)[0],
            question=focused_question,
            question_sha256=case_identity[1],
        )
        # The controller supplies only the qid and immutable hash here. The
        # original question is retained in the bundle by the caller's wrapper;
        # this method is replaced by case-aware adapter factories in live runs.
        del case
        raise ValueError("case-aware reader wrapper is required")


class _CaseAwareReaderBackend(CachedLunaReaderBackend):
    """Bridge the controller's compact identity tuple to the original case."""

    def __init__(self, case: CaseIdentity, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.case = case

    def read_document(
        self,
        case_identity: tuple[str, str],
        result: SearchResult,
        focused_question: str,
    ) -> tuple[QuoteRecord, ...]:
        if case_identity != (self.case.qid, self.case.question_sha256):
            raise ValueError("reader case identity mismatch")
        return self._read(self.case, result, focused_question=focused_question)


class _LeadAssignmentPayload(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    assignment_id: str
    objective: str
    context_quote_ids: tuple[str, ...] = ()


class _LeadPayload(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    action: Literal["research", "finalize"]
    assignments: tuple[_LeadAssignmentPayload, ...] = ()
    unresolved_gaps: tuple[str, ...] = ()


class _ResearchPayload(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    queries: tuple[str, ...] = ()
    focused_question: str = ""
    candidates: tuple[str, ...] = ()
    contradictions: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    uncertainty: tuple[str, ...] = ()
    remaining_gap: str = ""


class _ResearchSynthesisPayload(
    msgspec.Struct, frozen=True, forbid_unknown_fields=True
):
    candidates: tuple[str, ...] = ()
    contradictions: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    uncertainty: tuple[str, ...] = ()
    remaining_gap: str = ""


class _FinalPayload(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    answer: str
    citation_ids: tuple[str, ...] = ()
    uncertainty: str = ""


def _schema(response_type: type[Any], name: str) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": msgspec.json.schema(response_type),
        },
    }


def _quote_payload(quotes: Sequence[QuoteRecord]) -> list[dict[str, str]]:
    return [
        {
            "quote_id": quote.quote_id,
            "exact_quote": quote.exact_quote[:500],
            "observation": quote.observation[:500],
            "uncertainty": quote.uncertainty[:240],
        }
        for quote in quotes
    ]


class LunaLeadBackend(LeadBackend):
    def __init__(
        self,
        *,
        cache: LLMResponseCache,
        budget: CostBudget,
        provider_call: Callable[[Mapping[str, Any]], tuple[dict[str, Any], float]] = (
            call_openrouter
        ),
    ) -> None:
        self.cache = cache
        self.budget = budget
        self.provider_call = provider_call
        self.provider_calls = 0
        self.cache_hits = 0
        self.cost_usd = 0.0

    def decide(
        self,
        case: CaseIdentity,
        initial: InitialReport,
        reports: tuple[ResearchReport, ...],
        remaining_searches: int,
    ) -> LeadDecision:
        compact_reports = [
            {
                "assignment_id": report.assignment_id,
                "wave_index": report.wave_index,
                "quotes": _quote_payload(report.quotes),
                "candidates": list(report.candidates)[:8],
                "remaining_gap": report.remaining_gap[:500],
            }
            for report in reports
        ]
        body = {
            "model": PINNED_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Return compact JSON. Analyze the original question and "
                        "validated quote reports only. Choose finalize or at most "
                        "three bounded research assignments. Assignment objectives "
                        "must be concise and must not copy the original question. "
                        "Never request or reproduce full source passages."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "qid": case.qid,
                            "question": case.question,
                            "initial_summary": initial.summary[:2000],
                            "initial_quotes": _quote_payload(initial.quotes),
                            "reports": compact_reports,
                            "remaining_searches": remaining_searches,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                },
            ],
            "response_format": _schema(_LeadPayload, "mast_thin_lead_decision"),
            "max_tokens": WORKER_MAX_TOKENS,
            "reasoning": {"effort": "high"},
        }
        fallback = _LeadPayload("finalize")
        try:
            result = _structured_call(
                body,
                cache=self.cache,
                budget=self.budget,
                response_type=_LeadPayload,
                fallback=fallback,
                provider_call=self.provider_call,
            )
        except StructuredCallFailure:
            return LeadDecision.finalize(unresolved_gaps=())
        self.provider_calls += result.provider_calls
        self.cache_hits += int(result.cache_hit)
        self.cost_usd += result.cost_usd
        if result.payload.action == "finalize" or remaining_searches <= 0:
            return LeadDecision.finalize(unresolved_gaps=result.payload.unresolved_gaps)
        accepted = {quote.quote_id: quote for quote in initial.quotes}
        accepted.update(
            {
                quote.quote_id: quote
                for report in reports
                for quote in report.quotes
            }
        )
        next_wave = max((report.wave_index for report in reports), default=0) + 1
        assignments: list[ResearchAssignment] = []
        for index, raw in enumerate(result.payload.assignments[:3], start=1):
            base_id = re.sub(
                r"[^A-Za-z0-9._:/-]+",
                "-",
                str(raw.assignment_id or f"research-{index}").strip(),
            ).strip("-") or f"research-{index}"
            assignment_id = f"{base_id[:88]}-w{next_wave}-{index}"
            objective = str(raw.objective or "Resolve a bounded evidence gap").strip()
            if not assignment_id or not objective or case.question in objective:
                continue
            context = tuple(
                accepted[str(value)]
                for value in raw.context_quote_ids
                if str(value) in accepted
            )
            assignments.append(
                ResearchAssignment(assignment_id, next_wave, objective, context)
            )
        if not assignments:
            return LeadDecision.finalize(unresolved_gaps=result.payload.unresolved_gaps)
        return LeadDecision.research(
            assignments=tuple(assignments),
            unresolved_gaps=result.payload.unresolved_gaps,
        )


class LunaResearcherBackend(ResearcherBackend):
    def __init__(
        self,
        *,
        cache: LLMResponseCache,
        budget: CostBudget,
        provider_call: Callable[[Mapping[str, Any]], tuple[dict[str, Any], float]] = (
            call_openrouter
        ),
    ) -> None:
        self.cache = cache
        self.budget = budget
        self.provider_call = provider_call
        self.provider_calls = 0
        self.cache_hits = 0
        self.cost_usd = 0.0

    def research(
        self,
        case_identity: tuple[str, str],
        assignment: ResearchAssignment,
        tools: WorkerTools,
    ) -> ResearchReport:
        body = {
            "model": PINNED_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Return compact JSON for one bounded research assignment. "
                        "Suggest at most three focused search strings and one "
                        "focused read question. Do not reproduce source documents "
                        "or the original question."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "assignment_id": assignment.assignment_id,
                            "objective": assignment.objective,
                            "context_quotes": _quote_payload(assignment.context_quotes),
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                },
            ],
            "response_format": _schema(_ResearchPayload, "mast_thin_research_plan"),
            "max_tokens": WORKER_MAX_TOKENS,
            "reasoning": {"effort": "medium"},
        }
        fallback = _ResearchPayload(
            queries=(assignment.objective[:240],),
            focused_question=assignment.objective[:240],
            remaining_gap=assignment.objective[:500],
        )
        try:
            result = _structured_call(
                body,
                cache=self.cache,
                budget=self.budget,
                response_type=_ResearchPayload,
                fallback=fallback,
                provider_call=self.provider_call,
            )
        except StructuredCallFailure:
            result = StructuredCallResult(fallback, False, 0, 0.0, True, body)
        self.provider_calls += result.provider_calls
        self.cache_hits += int(result.cache_hit)
        self.cost_usd += result.cost_usd
        queries: list[str] = []
        for query in result.payload.queries[:3]:
            query = str(query).strip()[:320]
            if query and query not in queries:
                queries.append(query)
        if not queries:
            queries.append(assignment.objective[:240])
        search_results: list[SearchResult] = []
        for query in queries:
            try:
                search_results.append(
                    tools.search(query, "resolve the assigned evidence gap")
                )
            except (ValueError, RuntimeError):
                continue
        focused = str(
            result.payload.focused_question or assignment.objective
        ).strip()[:320]
        for search_result in search_results[:5]:
            try:
                tools.read(search_result, focused)
            except (ValueError, RuntimeError):
                continue
        synthesis_fallback = _ResearchSynthesisPayload(
            uncertainty=(
                "Post-read synthesis unavailable; validated quotes were retained.",
            ),
            remaining_gap=assignment.objective[:1000],
        )
        synthesis_body = {
            "model": PINNED_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Synthesize only the host-recorded compact quote records "
                        "below. Do not infer unsupported candidates or reproduce "
                        "source documents. Return explicit uncertainty when the "
                        "quotes do not resolve the assignment."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "assignment_id": assignment.assignment_id,
                            "quote_records": _quote_payload(tools.quotes),
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                },
            ],
            "response_format": _schema(
                _ResearchSynthesisPayload, "mast_thin_research_synthesis"
            ),
            "max_tokens": WORKER_MAX_TOKENS,
            "reasoning": {"effort": "medium"},
        }
        if tools.quotes:
            try:
                synthesis = _structured_call(
                    synthesis_body,
                    cache=self.cache,
                    budget=self.budget,
                    response_type=_ResearchSynthesisPayload,
                    fallback=synthesis_fallback,
                    provider_call=self.provider_call,
                )
            except StructuredCallFailure:
                synthesis = StructuredCallResult(
                    synthesis_fallback, False, 0, 0.0, True, synthesis_body
                )
        else:
            synthesis = StructuredCallResult(
                synthesis_fallback, False, 0, 0.0, True, synthesis_body
            )
        self.provider_calls += synthesis.provider_calls
        self.cache_hits += int(synthesis.cache_hit)
        self.cost_usd += synthesis.cost_usd
        return ResearchReport(
            qid=case_identity[0],
            case_question_sha256=case_identity[1],
            assignment_id=assignment.assignment_id,
            wave_index=assignment.wave_index,
            quotes=(),
            candidates=tuple(
                str(item)[:1000] for item in synthesis.payload.candidates[:8]
            ),
            contradictions=tuple(
                str(item)[:500] for item in synthesis.payload.contradictions[:8]
            ),
            assumptions=tuple(
                str(item)[:500] for item in synthesis.payload.assumptions[:8]
            ),
            uncertainty=tuple(
                str(item)[:500] for item in synthesis.payload.uncertainty[:8]
            ),
            queries_tried=(),
            document_ids=(),
            remaining_gap=str(synthesis.payload.remaining_gap)[:1000],
            searches_used=0,
        )


class LunaFinalizerBackend:
    def __init__(
        self,
        *,
        cache: LLMResponseCache,
        budget: CostBudget,
        provider_call: Callable[[Mapping[str, Any]], tuple[dict[str, Any], float]] = (
            call_openrouter
        ),
    ) -> None:
        self.cache = cache
        self.budget = budget
        self.provider_call = provider_call
        self.provider_calls = 0
        self.cache_hits = 0
        self.cost_usd = 0.0
        self.validation_failures = 0

    def finalize(
        self,
        case: CaseIdentity,
        initial: InitialReport,
        reports: tuple[ResearchReport, ...],
        stop_reason: str,
    ) -> FinalAnswer:
        user_message = {
            "role": "user",
            "content": json.dumps(
                {
                    "qid": case.qid,
                    "question": case.question,
                    "initial_quotes": _quote_payload(initial.quotes),
                    "reports": [
                        {
                            "assignment_id": report.assignment_id,
                            "quotes": _quote_payload(report.quotes),
                            "candidates": list(report.candidates)[:8],
                            "uncertainty": list(report.uncertainty)[:8],
                        }
                        for report in reports
                    ],
                    "stop_reason": stop_reason,
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
        }
        body = {
            "model": PINNED_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Return a concise answer grounded only in compact quote "
                        "records. Cite quote IDs exactly. State unresolved "
                        "uncertainty briefly. Never reproduce full source documents."
                    ),
                },
                user_message,
            ],
            "response_format": _schema(_FinalPayload, "mast_thin_final_answer"),
            "max_tokens": FINALIZER_MAX_TOKENS,
            "reasoning": {"effort": "high"},
        }
        fallback = _FinalPayload(
            answer=(
                reports[0].candidates[0]
                if reports and reports[0].candidates
                else "Best-effort answer unavailable; validated evidence was retained."
            ),
            uncertainty="Final synthesis is best effort.",
        )
        try:
            result = _structured_call(
                body,
                cache=self.cache,
                budget=self.budget,
                response_type=_FinalPayload,
                fallback=fallback,
                provider_call=self.provider_call,
            )
        except StructuredCallFailure:
            result = StructuredCallResult(fallback, False, 0, 0.0, True, body)
        if result.validation_failed:
            self.validation_failures += 1
            repair_body = {
                **body,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "The previous final answer failed the required JSON "
                            "schema. Return exactly one schema-valid JSON answer. "
                            "Use only supplied quote IDs as citations."
                        ),
                    },
                    user_message,
                ],
                "response_format": _schema(
                    _FinalPayload, "mast_thin_final_answer_repair"
                ),
                "max_tokens": FINALIZER_MAX_TOKENS * 2,
            }
            try:
                repair = _structured_call(
                    repair_body,
                    cache=self.cache,
                    budget=self.budget,
                    response_type=_FinalPayload,
                    fallback=fallback,
                    provider_call=self.provider_call,
                )
            except StructuredCallFailure:
                repair = StructuredCallResult(
                    fallback, False, 0, 0.0, True, repair_body
                )
            result = StructuredCallResult(
                repair.payload,
                repair.cache_hit,
                result.provider_calls + repair.provider_calls,
                result.cost_usd + repair.cost_usd,
                repair.validation_failed,
                repair.request,
            )
            self.validation_failures += int(repair.validation_failed)
        self.provider_calls += result.provider_calls
        self.cache_hits += int(result.cache_hit)
        self.cost_usd += result.cost_usd
        return FinalAnswer(
            answer=str(result.payload.answer)[:16_384] or fallback.answer,
            citation_ids=tuple(str(item) for item in result.payload.citation_ids[:100]),
            uncertainty=str(result.payload.uncertainty)[:2_048]
            or "Final synthesis is best effort.",
        )


class LiveControllerBundle:
    """Adapters plus metrics for one case; useful to the CLI and tests."""

    def __init__(
        self,
        controller: Any,
        reader: CachedLunaReaderBackend,
        backends: tuple[Any, ...],
    ):
        self.controller = controller
        self.reader = reader
        self.backends = backends

    def metrics(self, budget: CostBudget) -> dict[str, object]:
        return {
            "provider_calls": budget.provider_calls,
            "cost_usd": round(budget.spent_usd, 8),
            "cache_hits": sum(getattr(item, "cache_hits", 0) for item in self.backends)
            + self.reader.cache_hits,
            "reader_backend_calls": self.reader.provider_calls,
            "structured_validation_failures": sum(
                getattr(item, "validation_failures", 0) for item in self.backends
            ),
        }


def build_live_controller(
    *,
    case: CaseIdentity,
    dense_source: Callable[[str], Sequence[ScoredPassage]],
    passages: Sequence[Passage],
    cache: LLMResponseCache,
    budget: CostBudget,
    search_backend: HybridSearchBackend | None = None,
    provider_call: Callable[[Mapping[str, Any]], tuple[dict[str, Any], float]] = (
        call_openrouter
    ),
) -> LiveControllerBundle:
    from mast_retrieval.thin_controller import ThinResearchController

    search = search_backend or HybridSearchBackend(
        dense_source=dense_source, passages=passages
    )
    reader = _CaseAwareReaderBackend(
        case,
        cache=cache,
        budget=budget,
        provider_call=provider_call,
    )
    lead = LunaLeadBackend(cache=cache, budget=budget, provider_call=provider_call)
    researcher = LunaResearcherBackend(
        cache=cache, budget=budget, provider_call=provider_call
    )
    finalizer = LunaFinalizerBackend(
        cache=cache, budget=budget, provider_call=provider_call
    )
    controller = ThinResearchController(
        search=search,
        reader=reader,
        lead=lead,
        researcher=researcher,
        finalizer=finalizer,
        limits=CONTROLLER_LIMITS,
        researchers_per_wave=3,
    )
    return LiveControllerBundle(controller, reader, (lead, researcher, finalizer))


def dense_source_from_raw_retriever(
    retriever: FullCorpusRawRetriever,
) -> Callable[[str], Sequence[ScoredPassage]]:
    """Expose the existing public raw search as a typed dense source."""

    def search(query: str) -> Sequence[ScoredPassage]:
        from mast_retrieval.research.queries import SelectedQuery

        selected = SelectedQuery(
            qid="thin-live",
            language="xx",
            text=query,
            text_sha256=_sha256(query),
        )
        return retriever.search(selected).passages

    return search


__all__ = [
    "CANARY_QIDS",
    "CANARY_RUN_ID",
    "CONTROLLER_LIMITS",
    "MAX_COST_USD",
    "PINNED_MODEL",
    "CachedLunaReaderBackend",
    "HybridSearchBackend",
    "LiveControllerBundle",
    "StructuredCallFailure",
    "StructuredCallResult",
    "build_live_controller",
    "build_reader_bundle",
    "compact_prompt_context",
    "dense_source_from_raw_retriever",
]
