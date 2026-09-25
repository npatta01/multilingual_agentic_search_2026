"""Small live adapters for the thin controller canary.

The module keeps the controller's pure contracts separate from the private
retrieval and provider boundaries. Raw passage text is accepted only by the
reader adapter; all worker handoffs are compact quote/report structures.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import msgspec

from mast_retrieval.artifact_store import ArtifactStoreError
from mast_retrieval.document_reader import (
    SELECT_PROMPT,
    WRITE_PROMPT,
    ExcerptSelection,
    WrittenFindings,
    materialize_findings,
    resolve_excerpts,
)
from mast_retrieval.llm_cache import LLMCacheIdentity, LLMResponseCache
from mast_retrieval.openrouter import call_openrouter
from mast_retrieval.question_aware_reader import (
    ReaderNeed,
)
from mast_retrieval.rag import (
    CostBudget,
    CostCapExceeded,
    EvidenceBundle,
    build_evidence_bundle,
    safe_max_request_cost_usd,
)
from mast_retrieval.research.raw_retrieval import FullCorpusRawRetriever
from mast_retrieval.thin_config import DEFAULT_THIN_CONFIG_PATH, load_thin_config
from mast_retrieval.thin_controller import (
    CandidateAssessment,
    CaseIdentity,
    ControllerLimits,
    DocumentReadOutcome,
    ExpectedResearchInterruption,
    FinalAnswer,
    InitialReport,
    LeadBackend,
    LeadDecision,
    QuoteRecord,
    ReaderBackend,
    ReadEvidence,
    ResearchActionRejected,
    ResearchAssignment,
    ResearcherBackend,
    ResearchReport,
    SearchBackend,
    SearchEvent,
    SearchResult,
    SourcePassage,
    WorkerTools,
    _contains_original_question,
    _valid_bounded_text,
)
from mast_retrieval.types import Passage, ScoredPassage

LOGGER = logging.getLogger(__name__)

CANARY_RUN_ID = "mast-thin-controller-canary-v8"
CANARY_QIDS = ("ar-684", "ml-798", "ru-10")
THIN_CONFIG = load_thin_config(DEFAULT_THIN_CONFIG_PATH)
MAX_COST_USD = THIN_CONFIG.runtime.max_cost_usd
PINNED_MODEL = THIN_CONFIG.model.id
PINNED_MODEL_ALIASES = frozenset(THIN_CONFIG.model.accepted_ids)
PINNED_MODEL_REVISION = THIN_CONFIG.model.revision
PINNED_PROVIDER = THIN_CONFIG.model.provider
READER_MAX_TOKENS = THIN_CONFIG.model.reader_max_tokens
WORKER_MAX_TOKENS = THIN_CONFIG.model.worker_max_tokens
FINALIZER_MAX_TOKENS = THIN_CONFIG.model.finalizer_max_tokens
RRF_RANK_CONSTANT = 60.0
SEARCH_RESULT_PASSAGES = 50
CONTROLLER_LIMITS = THIN_CONFIG.limits.controller_limits()
STRUCTURED_PROVIDER_OPTIONS = {
    "only": [THIN_CONFIG.model.provider],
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

    def __init__(
        self,
        message: str,
        *,
        reason_code: str,
        provider_calls: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        if not re.fullmatch(r"[a-z0-9_]{1,64}", reason_code):
            raise ValueError("structured failure reason code is invalid")
        super().__init__(message)
        self.reason_code = reason_code
        self.provider_calls = provider_calls
        self.cost_usd = cost_usd


def _record_structured_failure(backend: Any, exc: StructuredCallFailure) -> None:
    backend.provider_calls += exc.provider_calls
    backend.cost_usd += exc.cost_usd
    if exc.reason_code not in backend.interruption_codes:
        backend.interruption_codes.append(exc.reason_code)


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
    unvalidated_payload: Any | None = None
    usage: dict[str, Any] | None = None
    latency_seconds: float = 0.0


def _response_content(raw: Mapping[str, Any]) -> str:
    choices = raw.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("provider response choices are unavailable")
    first = choices[0]
    if not isinstance(first, Mapping):
        raise ValueError("provider response choice is invalid")
    finish_reason = first.get("finish_reason")
    if finish_reason is not None and str(finish_reason).strip().casefold() != "stop":
        raise ValueError("provider response did not finish cleanly")
    native_finish_reason = first.get("native_finish_reason")
    native_failure_reasons = {
        "length",
        "content_filter",
        "error",
        "cancelled",
        "canceled",
    }
    if (
        native_finish_reason is not None
        and str(native_finish_reason).strip().casefold() in native_failure_reasons
    ):
        raise ValueError("provider response did not finish cleanly")
    message = first.get("message")
    if not isinstance(message, Mapping) or not isinstance(message.get("content"), str):
        raise ValueError("provider response content is unavailable")
    if message.get("refusal"):
        raise ValueError("provider refused the structured request")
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
    validate_payload: Callable[[Any], bool] | None = None,
    retain_invalid_payload: bool = False,
) -> StructuredCallResult:
    """Cache one compact call, with opt-in retention of fresh invalid payloads.

    Retained payloads are available only after typed decoding and pinned
    provenance checks; they remain unvalidated and are never cached.
    """

    request = dict(body)
    request.setdefault("model", PINNED_MODEL)
    request.setdefault("max_tokens", WORKER_MAX_TOKENS)
    request.setdefault("reasoning", {"effort": THIN_CONFIG.model.worker_reasoning})
    request["provider"] = dict(STRUCTURED_PROVIDER_OPTIONS)

    def finish(result: StructuredCallResult) -> StructuredCallResult:
        observer = getattr(provider_call, "record_structured_result", None)
        if callable(observer):
            observer(result)
        return result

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
            cache.store.evict_local(identity.object_key(cache.namespace))
        else:
            if validate_payload is None or validate_payload(payload):
                return finish(
                    StructuredCallResult(payload, True, 0, 0.0, False, request)
                )
            cache.store.evict_local(identity.object_key(cache.namespace))

    reservation = safe_max_request_cost_usd(
        request,
        input_price_usd_per_million=THIN_CONFIG.model.input_price_usd_per_million,
        output_price_usd_per_million=THIN_CONFIG.model.output_price_usd_per_million,
    )
    try:
        budget.ensure_call_allowed(reservation)
    except CostCapExceeded as exc:
        raise StructuredCallFailure(
            "structured call exceeds shared cost budget",
            reason_code="budget_exhausted",
        ) from exc
    try:
        raw, latency = provider_call(request)
    except (OSError, RuntimeError) as exc:
        dispatched = getattr(exc, "dispatched", True) is True
        if dispatched:
            budget.record_call()
            budget.charge_unknown(reservation)
        provider_reason = getattr(exc, "reason_code", "transport_error")
        if not isinstance(provider_reason, str) or not re.fullmatch(
            r"[a-z0-9_]{1,48}", provider_reason
        ):
            provider_reason = "transport_error"
        raise StructuredCallFailure(
            "structured provider call failed",
            reason_code=f"provider_{provider_reason}",
            provider_calls=int(dispatched),
            cost_usd=reservation if dispatched else 0.0,
        ) from exc
    budget.record_call()
    cost = _usage_cost(raw, reservation)
    try:
        budget.charge(cost, reserved_cost_usd=reservation)
    except CostCapExceeded as exc:
        raise StructuredCallFailure(
            "structured provider cost exceeded budget",
            reason_code="budget_exhausted",
            provider_calls=1,
            cost_usd=cost,
        ) from exc

    raw_usage = raw.get("usage")
    usage = dict(raw_usage) if isinstance(raw_usage, Mapping) else None

    def fresh_result(
        payload: Any,
        *,
        validation_failed: bool,
        unvalidated_payload: Any | None = None,
    ) -> StructuredCallResult:
        return finish(
            StructuredCallResult(
                payload,
                False,
                1,
                cost,
                validation_failed,
                request,
                unvalidated_payload=unvalidated_payload,
                usage=usage,
                latency_seconds=float(latency),
            )
        )

    try:
        content = _response_content(raw)
        payload = msgspec.json.decode(content, type=response_type)
    except (msgspec.DecodeError, msgspec.ValidationError, ValueError, TypeError):
        return fresh_result(fallback, validation_failed=True)
    returned_model = raw.get("model")
    returned_provider = raw.get("provider")
    if (
        returned_model not in PINNED_MODEL_ALIASES
        or returned_provider != PINNED_PROVIDER
    ):
        return fresh_result(fallback, validation_failed=True)
    if validate_payload is not None and not validate_payload(payload):
        return fresh_result(
            fallback,
            validation_failed=True,
            unvalidated_payload=payload if retain_invalid_payload else None,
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
        cache.write_deferred(identity, record, _StructuredCacheRecord)
    except ArtifactStoreError:
        pass
    return fresh_result(payload, validation_failed=False)


class HybridSearchBackend(SearchBackend):
    """Run dense and one shared passage BM25 index, then fuse with RRF."""

    def __init__(
        self,
        *,
        dense_source: Callable[[str], Sequence[ScoredPassage]],
        passages: Sequence[Passage],
        bm25_index: Any | None = None,
        top_k: int = SEARCH_RESULT_PASSAGES,
        rrf_rank_constant: float = RRF_RANK_CONSTANT,
    ) -> None:
        if top_k <= 0 or not math.isfinite(rrf_rank_constant) or rrf_rank_constant <= 0:
            raise ValueError("hybrid search bounds are invalid")
        from mast_retrieval.lexical import BM25Index

        self.dense_source = dense_source
        self.passages = tuple(passages)
        self.bm25 = bm25_index or BM25Index.from_passages(self.passages)
        if tuple(self.bm25.passages) != self.passages:
            raise ValueError("BM25 index passages do not match hybrid search passages")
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
    *,
    focused_question: str | None = None,
) -> tuple[QuoteRecord, ...]:
    source = {row.passage_id: row for row in bundle.passages}
    read_identity = (
        case.qid,
        case.question_sha256,
        focused_question,
        tuple(
            (row.docid, row.passage_id, row.text_sha256)
            for row in bundle.passages
        ),
    )
    quotes: list[QuoteRecord] = []
    for fact_index, fact in enumerate(facts, start=1):
        text = str(getattr(fact, "text", "")).strip()
        uncertainty = str(getattr(fact, "uncertainty", "")).strip()
        local_fact_id = str(getattr(fact, "evidence_id", "")).strip()
        local_fact_id = local_fact_id or f"F{fact_index:03d}"
        fact_id = (
            f"{local_fact_id}:"
            + hashlib.sha256(
                _json((read_identity, local_fact_id, text, uncertainty))
            ).hexdigest()[:24]
        )
        for span in tuple(getattr(fact, "spans", ())):
            passage = source.get(str(getattr(span, "source_passage_id", "")))
            exact = str(getattr(span, "exact_quote", ""))
            start_char = getattr(span, "start_char", None)
            end_char = getattr(span, "end_char", None)
            if (
                passage is None
                or not exact
                or type(start_char) is not int
                or type(end_char) is not int
                or start_char < 0
                or end_char > len(passage.text)
                or passage.text[start_char:end_char] != exact
            ):
                continue
            quote_id = (
                "quote-"
                + _sha256(
                    f"{case.qid}\0{passage.docid}\0{passage.passage_id}\0{fact_id}\0{exact}\0{start_char}"
                )[:32]
            )
            quotes.append(
                QuoteRecord(
                    quote_id=quote_id,
                    document_id=passage.docid,
                    passage_id=passage.passage_id,
                    exact_quote=exact,
                    observation=text,
                    uncertainty=uncertainty[:1000],
                    fact_id=fact_id,
                    start_char=start_char,
                    end_char=end_char,
                )
            )
    unique: dict[str, QuoteRecord] = {}
    for quote in quotes:
        unique.setdefault(quote.quote_id, quote)
    return tuple(unique.values())


class OpenRouterReaderBackend(ReaderBackend):
    """Keep source bytes inside the existing cached reader boundary."""

    def __init__(
        self,
        *,
        cache: LLMResponseCache,
        budget: CostBudget,
        provider_call: Callable[[Mapping[str, Any]], tuple[dict[str, Any], float]] = (
            call_openrouter
        ),
        diagnostic_sink: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        self.cache = cache
        self.budget = budget
        self.provider_call = provider_call
        self.provider_calls = 0
        self.cache_hits = 0
        self.cost_usd = 0.0
        self.diagnostic_sink = diagnostic_sink

    def _read(
        self,
        case: CaseIdentity,
        result: SearchResult,
        *,
        focused_question: str | None,
    ) -> tuple[tuple[QuoteRecord, ...], tuple[ReaderNeed, ...], bool]:
        bundle = build_reader_bundle(case, result)
        budget_before = self.budget.spent_usd
        calls: list[StructuredCallResult] = []
        stage = "selection"
        outcome = "invalid_output"
        rejected_count = 0
        finding_count = 0
        failed_calls = 0
        failed_latency_seconds = 0.0
        reported_failure_cost = 0.0
        validation_categories: list[str] = []

        def body(
            prompt: str, content: object, response_type: type[Any], name: str
        ) -> dict[str, Any]:
            return {
                "model": PINNED_MODEL,
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(
                        content, ensure_ascii=False, sort_keys=True
                    )},
                ],
                "response_format": _schema(response_type, name),
                "reasoning": {"effort": THIN_CONFIG.model.worker_reasoning},
                "max_tokens": READER_MAX_TOKENS,
                "usage": {"include": True},
                "seed": 42,
            }

        def invoke(request: Mapping[str, Any], **kwargs: Any) -> StructuredCallResult:
            generated = _structured_call(
                request, cache=self.cache, budget=self.budget,
                provider_call=self.provider_call, **kwargs,
            )
            calls.append(generated)
            self.provider_calls += generated.provider_calls
            self.cache_hits += int(generated.cache_hit)
            self.cost_usd += generated.cost_usd
            return generated

        def invalid(category: str) -> ExpectedResearchInterruption:
            validation_categories.append(category)
            return ExpectedResearchInterruption(
                "document reader returned invalid evidence",
                reason_code="reader_output_invalid",
            )

        try:
            selected = invoke(
                body(
                    SELECT_PROMPT,
                    {
                        "original_question": case.question,
                        "focused_task": focused_question,
                        "sources": [
                            {"source_handle": p.handle, "document_id": p.docid,
                             "text": p.text}
                            for p in bundle.passages
                        ],
                    },
                    ExcerptSelection, "mast_document_excerpt_selection",
                ),
                response_type=ExcerptSelection, fallback=ExcerptSelection(()),
                cache_schema="mast-document-excerpt-selection-v1",
                validate_payload=lambda payload: (
                    resolve_excerpts(bundle, payload).rejected_count == 0
                ),
                retain_invalid_payload=True,
            )
            selection = (
                selected.unvalidated_payload
                if selected.validation_failed else selected.payload
            )
            if not isinstance(selection, ExcerptSelection):
                raise invalid("schema_validation_failed")
            resolved = resolve_excerpts(bundle, selection)
            rejected_count = resolved.rejected_count
            if not resolved.sources:
                if rejected_count:
                    raise invalid("exact_quote_not_found")
                outcome = "completed"
                return (), (), False

            def valid_findings(payload: WrittenFindings) -> bool:
                try:
                    materialize_findings(resolved, payload)
                except ValueError:
                    return False
                return True

            stage = "writing"
            written = invoke(
                body(
                    WRITE_PROMPT, {"evidence_groups": resolved.groups},
                    WrittenFindings, "mast_document_findings",
                ),
                response_type=WrittenFindings, fallback=WrittenFindings(()),
                cache_schema="mast-document-findings-v2",
                validate_payload=valid_findings,
            )
            if written.validation_failed:
                raise invalid("record_validation_failed")
            facts = materialize_findings(resolved, written.payload)
            finding_count = len(facts)
            outcome = "completed"
            return (
                _quote_records(case, bundle, facts, focused_question=focused_question),
                (), rejected_count > 0,
            )
        except StructuredCallFailure as exc:
            failed_calls = exc.provider_calls
            self.provider_calls += exc.provider_calls
            self.cost_usd += exc.cost_usd
            reported_failure_cost = getattr(exc.__cause__, "reported_cost_usd", 0.0)
            elapsed_ms = getattr(exc.__cause__, "elapsed_ms", None)
            if type(elapsed_ms) is int and elapsed_ms >= 0:
                failed_latency_seconds = elapsed_ms / 1000.0
            reason = (
                "reader_budget_exhausted" if exc.reason_code == "budget_exhausted"
                else f"reader_{exc.reason_code}"
            )
            outcome = (
                "budget_exhausted" if exc.reason_code == "budget_exhausted"
                else "transport_failure"
            )
            raise ExpectedResearchInterruption(
                "document reader was interrupted", reason_code=reason
            ) from exc
        finally:
            if self.diagnostic_sink is not None:
                usages = [call.usage or {} for call in calls]

                def tokens(value: object) -> int:
                    return value if type(value) is int and value >= 0 else 0

                reported = sum(
                    float(usage["cost"]) for usage in usages
                    if isinstance(usage.get("cost"), (int, float))
                    and not isinstance(usage["cost"], bool)
                    and math.isfinite(usage["cost"]) and usage["cost"] >= 0
                ) + (reported_failure_cost or 0.0)
                charged = max(0.0, self.budget.spent_usd - budget_before)
                self.diagnostic_sink({
                    "outcome": outcome,
                    "reader_stage": stage,
                    "document_ids": list(dict.fromkeys(
                        p.document_id for p in result.passages
                    )),
                    "source_bytes": sum(len(p.text.encode()) for p in result.passages),
                    "focused_question_sha256": (
                        _sha256(focused_question) if focused_question else None
                    ),
                    "provider_calls": sum(c.provider_calls for c in calls)
                    + failed_calls,
                    "cache_hit": bool(calls) and not failed_calls
                    and all(c.cache_hit for c in calls),
                    "cache_hits": sum(c.cache_hit for c in calls),
                    "repair_used": False,
                    "reported_cost_usd": reported,
                    "budget_charge_usd": round(charged, 8),
                    "unknown_reserve_usd": round(max(0.0, charged - reported), 8),
                    "prompt_tokens": sum(
                        tokens(u.get("prompt_tokens")) for u in usages
                    ),
                    "completion_tokens": sum(
                        tokens(u.get("completion_tokens")) for u in usages
                    ),
                    "cached_prompt_tokens": sum(
                        tokens(u["prompt_tokens_details"].get("cached_tokens"))
                        for u in usages
                        if isinstance(u.get("prompt_tokens_details"), Mapping)
                    ),
                    "latency_seconds": sum(c.latency_seconds for c in calls)
                    + failed_latency_seconds,
                    "partial": rejected_count > 0,
                    "withheld_fact_count": 0,
                    "rejected_excerpt_count": rejected_count,
                    "finding_count": finding_count,
                    "validation_categories": validation_categories,
                })

    def read_initial(self, case: CaseIdentity, result: SearchResult) -> InitialReport:
        quotes, unresolved_needs, partial = self._read(
            case, result, focused_question=None
        )
        summary_parts = [quote.observation for quote in quotes]
        summary = "; ".join(summary_parts)[:2000]
        return InitialReport(
            case.qid,
            case.question_sha256,
            quotes,
            summary,
            unresolved_needs=tuple(need.need for need in unresolved_needs)
            + (("Some source facts could not be validated.",) if partial else ()),
        )

    def read_document(
        self,
        case_identity: tuple[str, str],
        result: SearchResult,
        focused_question: str,
    ) -> ReadEvidence:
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


class _CaseAwareReaderBackend(OpenRouterReaderBackend):
    """Bridge the controller's compact identity tuple to the original case."""

    def __init__(self, case: CaseIdentity, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.case = case

    def read_document(
        self,
        case_identity: tuple[str, str],
        result: SearchResult,
        focused_question: str,
    ) -> ReadEvidence:
        if case_identity != (self.case.qid, self.case.question_sha256):
            raise ValueError("reader case identity mismatch")
        quotes, _unresolved_needs, partial = self._read(
            self.case, result, focused_question=focused_question
        )
        return ReadEvidence(
            (),
            quotes,
            complete=not partial,
            outcomes=(
                tuple(
                    DocumentReadOutcome(
                        document_id,
                        "partial",
                        reason_code="reader_facts_withheld",
                    )
                    for document_id in dict.fromkeys(
                        passage.document_id for passage in result.passages
                    )
                )
                if partial
                else ()
            ),
        )


class _LeadAssignmentPayload(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    assignment_id: str
    objective: str
    context_quote_ids: tuple[str, ...] = ()


class _LeadFinding(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    statement: str
    quote_ids: tuple[str, ...] = ()


class _LeadNote(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    findings: tuple[_LeadFinding, ...] = ()
    open_questions: tuple[str, ...] = ()
    uncertainties: tuple[str, ...] = ()
    covered_assignment_ids: tuple[str, ...] = ()
    initial_brief_reviewed: bool = False


class _LeadPayload(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    action: Literal["research", "finalize", "inspect_report"]
    assignments: tuple[_LeadAssignmentPayload, ...] = ()
    inspect_assignment_id: str = ""
    unresolved_gaps: tuple[str, ...] = ()
    stop_basis: Literal[
        "supported", "best_effort_no_promising_search", "budget_or_interruption"
    ] = "supported"
    selected_candidate: str = ""
    support_quote_ids: tuple[str, ...] = ()
    conflict_quote_ids: tuple[str, ...] = ()
    comparison_rationale: str = ""
    research_note: _LeadNote | None = None


class _ResearchPayload(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    queries: tuple[str, ...] = ()
    focused_question: str = ""
    candidates: tuple[str, ...] = ()
    contradictions: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    uncertainty: tuple[str, ...] = ()
    remaining_gap: str = ""


class _ReadSelectionPayload(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    document_ids: tuple[str, ...] = ()
    focused_question: str = ""
    search_observation: str = ""


class _CandidateAssessmentPayload(
    msgspec.Struct, frozen=True, forbid_unknown_fields=True
):
    candidate: str
    support_quote_ids: tuple[str, ...] = ()
    conflict_quote_ids: tuple[str, ...] = ()
    missing_links: tuple[str, ...] = ()
    rationale: str = ""


class _ResearchSynthesisPayload(
    msgspec.Struct, frozen=True, forbid_unknown_fields=True
):
    candidates: tuple[str, ...] = ()
    contradictions: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    uncertainty: tuple[str, ...] = ()
    remaining_gap: str = ""
    candidate_assessments: tuple[_CandidateAssessmentPayload, ...] = ()
    lead_quote_ids: tuple[str, ...] = ()


class _FinalPayload(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    answer: str
    citation_ids: tuple[str, ...] = ()
    uncertainty: str = ""
    language: Literal["en"] = "en"


def _assessment_payload(
    assessments: Sequence[CandidateAssessment],
) -> list[dict[str, object]]:
    return [
        {
            "candidate": item.candidate,
            "support_quote_ids": list(item.support_quote_ids),
            "conflict_quote_ids": list(item.conflict_quote_ids),
            "missing_links": list(item.missing_links),
            "rationale": item.rationale,
        }
        for item in assessments
    ]


def _schema(response_type: type[Any], name: str) -> dict[str, Any]:
    schema = msgspec.json.schema(response_type)
    root_ref = schema.get("$ref")
    definitions = schema.get("$defs")
    if (
        isinstance(root_ref, str)
        and root_ref.startswith("#/$defs/")
        and isinstance(definitions, dict)
    ):
        root_name = root_ref.removeprefix("#/$defs/")
        root = definitions.get(root_name)
        if isinstance(root, dict):
            schema = {**root, "$defs": definitions}

    def require_all_fields(node: object) -> None:
        if isinstance(node, dict):
            properties = node.get("properties")
            if isinstance(properties, dict):
                node["required"] = list(properties)
            for value in node.values():
                require_all_fields(value)
        elif isinstance(node, list):
            for value in node:
                require_all_fields(value)

    require_all_fields(schema)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": schema,
        },
    }


def _quote_payload(quotes: Sequence[QuoteRecord]) -> list[dict[str, str]]:
    return [
        {
            "quote_id": quote.quote_id,
            "fact_id": quote.fact_id,
            "document_id": quote.document_id,
            "passage_id": quote.passage_id,
            "exact_quote": quote.exact_quote,
            "observation": quote.observation,
            "uncertainty": quote.uncertainty,
            "section_context": quote.section_context,
        }
        for quote in quotes
    ]


def _expand_fact_quote_ids(
    selected_ids: Sequence[str], quotes: Sequence[QuoteRecord]
) -> tuple[str, ...]:
    """A selected finding carries every source span needed to assess it."""

    by_id = {quote.quote_id: quote for quote in quotes}

    def group(quote: QuoteRecord) -> tuple[str, str]:
        return (
            quote.document_id,
            quote.fact_id or quote.quote_id,
        )

    selected_groups = {
        group(by_id[quote_id]) for quote_id in selected_ids if quote_id in by_id
    }
    return tuple(
        dict.fromkeys(
            (
                *selected_ids,
                *(
                    quote.quote_id
                    for quote in quotes
                    if group(quote) in selected_groups
                ),
            )
        )
    )


class OpenRouterLeadBackend(LeadBackend):
    def __init__(
        self,
        *,
        cache: LLMResponseCache,
        budget: CostBudget,
        provider_call: Callable[[Mapping[str, Any]], tuple[dict[str, Any], float]] = (
            call_openrouter
        ),
        diagnostic_sink: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        self.cache = cache
        self.budget = budget
        self.provider_call = provider_call
        self.diagnostic_sink = diagnostic_sink
        self.provider_calls = 0
        self.cache_hits = 0
        self.cost_usd = 0.0
        self.validation_failures = 0
        self.interruption_codes: list[str] = []
        self.decision_rejection_reasons: list[str] = []
        self._inspected_reports_by_case: dict[tuple[str, str], set[str]] = {}
        self._research_note_by_case: dict[tuple[str, str], _LeadNote] = {}
        self._noted_reports_by_case: dict[tuple[str, str], set[str]] = {}
        self.evidence_inspections = 0

    def _record_decision_rejection(self, reason: str) -> None:
        """Keep bounded, non-content diagnostics for repeated lead decisions."""

        if reason not in self.decision_rejection_reasons:
            self.decision_rejection_reasons.append(reason)
        LOGGER.warning("lead decision rejected: %s", reason)
        self._emit_diagnostic("decision_rejected", reason=reason)

    def _emit_diagnostic(self, outcome: str, **fields: object) -> None:
        if self.diagnostic_sink is not None:
            self.diagnostic_sink(outcome, fields)

    def decide(
        self,
        case: CaseIdentity,
        initial: InitialReport,
        reports: tuple[ResearchReport, ...],
        remaining_searches: int,
    ) -> LeadDecision:
        accepted = {quote.quote_id: quote for quote in initial.quotes}
        accepted.update(
            {quote.quote_id: quote for report in reports for quote in report.quotes}
        )
        case_key = (case.qid, case.question_sha256)
        inspected_reports = self._inspected_reports_by_case.setdefault(case_key, set())
        current_note = self._research_note_by_case.get(case_key)
        noted_reports = self._noted_reports_by_case.get(case_key, set())
        initial_reviewed = (
            current_note is not None and current_note.initial_brief_reviewed
        )
        note_quote_ids = (
            {
                quote_id
                for finding in current_note.findings
                for quote_id in finding.quote_ids
            }
            if current_note is not None
            else set()
        )

        def lead_packet() -> tuple[list[dict[str, Any]], set[str]]:
            visible_quote_ids = {
                *(quote.quote_id for quote in initial.quotes),
                *note_quote_ids,
            }
            compact_reports = []
            for report in reports:
                if (
                    current_note is not None
                    and report.assignment_id in noted_reports
                    and report.assignment_id not in inspected_reports
                ):
                    continue
                selected_ids = report.lead_quote_ids
                if selected_ids is None and report.quotes:
                    # Older reports predate researcher-selected lead evidence.
                    selected_ids = tuple(
                        dict.fromkeys(
                            quote_id
                            for assessment in report.candidate_assessments
                            for quote_id in (
                                *assessment.support_quote_ids,
                                *assessment.conflict_quote_ids,
                            )
                            if quote_id in accepted
                        )
                    ) or tuple(quote.quote_id for quote in report.quotes)
                selected_ids = (selected_ids or ())[
                    : THIN_CONFIG.context.lead_quotes_per_report
                ]
                selected_ids = _expand_fact_quote_ids(selected_ids, report.quotes)
                if report.assignment_id in inspected_reports:
                    selected_ids = tuple(
                        dict.fromkeys(
                            (
                                *selected_ids,
                                *(quote.quote_id for quote in report.quotes),
                            )
                        )
                    )
                selected_quotes = [
                    accepted[quote_id]
                    for quote_id in selected_ids
                    if quote_id in accepted and quote_id not in visible_quote_ids
                ]
                visible_quote_ids.update(quote.quote_id for quote in selected_quotes)
                compact_reports.append(
                    {
                        "assignment_id": report.assignment_id,
                        "wave_index": report.wave_index,
                        "quotes": _quote_payload(selected_quotes),
                        "retained_quote_count": len(report.quotes),
                        "unseen_quote_count": 0,
                        "candidates": list(report.candidates)[:8],
                        "contradictions": list(report.contradictions)[:8],
                        "assumptions": list(report.assumptions)[:8],
                        "uncertainty": list(report.uncertainty)[:8],
                        "candidate_assessments": [
                            {
                                **item,
                                "support_quote_ids": [
                                    quote_id
                                    for quote_id in item["support_quote_ids"]
                                    if quote_id in visible_quote_ids
                                ],
                                "conflict_quote_ids": [
                                    quote_id
                                    for quote_id in item["conflict_quote_ids"]
                                    if quote_id in visible_quote_ids
                                ],
                            }
                            for item in _assessment_payload(
                                report.candidate_assessments
                            )
                        ],
                        "queries_tried": list(report.queries_tried),
                        "remaining_gap": report.remaining_gap[:500],
                    }
                )
            active_reports = [
                report
                for report in reports
                if current_note is None
                or report.assignment_id not in noted_reports
                or report.assignment_id in inspected_reports
            ]
            for report, compact in zip(active_reports, compact_reports, strict=True):
                compact["unseen_quote_count"] = sum(
                    quote.quote_id not in visible_quote_ids for quote in report.quotes
                )
            active_report_ids = {report.assignment_id for report in active_reports}
            self._emit_diagnostic(
                "packet_built",
                active_report_ids=sorted(active_report_ids),
                active_report_quote_ids={
                    report["assignment_id"]: [
                        quote["quote_id"] for quote in report["quotes"]
                    ]
                    for report in compact_reports
                },
                archived_report_ids=[
                    report.assignment_id
                    for report in reports
                    if report.assignment_id not in active_report_ids
                ],
                inspected_report_ids=sorted(inspected_reports),
                visible_quote_ids=sorted(visible_quote_ids),
                note_finding_count=len(current_note.findings)
                if current_note is not None
                else 0,
                note_open_question_count=len(current_note.open_questions)
                if current_note is not None
                else 0,
                remaining_searches=remaining_searches,
            )
            return compact_reports, visible_quote_ids

        compact_reports, visible_quote_ids = lead_packet()

        def lead_user_content() -> str:
            report_catalog = [
                {
                    "assignment_id": report.assignment_id,
                    "wave_index": report.wave_index,
                    "unseen_quote_count": sum(
                        quote.quote_id not in visible_quote_ids
                        for quote in report.quotes
                    ),
                    "candidates": list(report.candidates)[:8],
                    "historical_gap": report.remaining_gap[:500],
                }
                for report in reports
                if report.assignment_id in noted_reports
                and report.assignment_id not in inspected_reports
            ]
            return json.dumps(
                {
                    "qid": case.qid,
                    "question": case.question,
                    "initial_summary": initial.summary[:2000]
                    if not initial_reviewed
                    else "",
                    "initial_unresolved_needs": list(initial.unresolved_needs)
                    if not initial_reviewed
                    else [],
                    "initial_quotes": _quote_payload(initial.quotes),
                    "current_research_note": msgspec.to_builtins(current_note)
                    if current_note is not None
                    else None,
                    "note_evidence_quotes": _quote_payload(
                        [accepted[qid] for qid in sorted(note_quote_ids)]
                    ),
                    "reports": compact_reports,
                    "report_catalog": report_catalog,
                    "remaining_searches": remaining_searches,
                },
                ensure_ascii=False,
                sort_keys=True,
            )

        body = {
            "model": PINNED_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Return compact JSON. Analyze the original question, "
                        "current research note, new researcher reports, and selected "
                        "validated quote records. Update research_note on each "
                        "decision: retain source-linked findings, replace resolved "
                        "doubts with findings, and keep only still-open questions and "
                        "uncertainties. Each finding needs visible quote IDs. "
                        "Copy quote IDs exactly; omit a finding rather than use an "
                        "uncertain quote ID. Mark covered_assignment_ids only for "
                        "reports faithfully captured "
                        "by this note: for every covered report containing quotes, "
                        "at least one finding must cite a quote from that report. "
                        "Otherwise leave that report active. Set "
                        "initial_brief_reviewed only after its "
                        "unresolved needs are resolved or carried into open_questions. "
                        "Older reports are archived in report_catalog and can be "
                        "inspected, including their historical analysis. "
                        "The researchers retain additional quotes; their summaries "
                        "are analysis, not source evidence. If an existing report has "
                        "unseen quotes that may resolve a gap, choose inspect_report "
                        "with its inspect_assignment_id. This reveals its remaining "
                        "validated quotes without a new search or read; then decide "
                        "again. Otherwise choose finalize or at most "
                        "three bounded research assignments. Assignment objectives "
                        "must be concise and must not copy the original question. "
                        "Finalize when the requested answer is supported through every "
                        "necessary identification or inferential link and no material "
                        "assumption or contradiction remains. Check that each claimed "
                        "answer quote concerns the requested target, rather than only "
                        "a related background mechanism, person, place, or work. A "
                        "quoted title or name alone does not establish that it is the "
                        "one described by the question. Ancillary clues need not "
                        "all be reverified after the target is established. Continue "
                        "only when a named missing fact could materially change the "
                        "answer, and say how in the assignment objective. When an "
                        "uncertain candidate anchor is unsupported or search progress "
                        "has stalled, issue a candidate-independent discovery "
                        "assignment based on the original clues. Never request or "
                        "reproduce full source passages. Before finalizing, compare "
                        "plausible interpretations when relevant and cite supporting "
                        "and conflicting quote IDs. Use stop_basis supported only "
                        "when the requested answer and necessary links have direct "
                        "support, no known conflicts, and no unresolved "
                        "answer-critical "
                        "gaps. State uncertainty rather than claiming support when "
                        "evidence is incomplete. Use "
                        "best_effort_no_promising_search when "
                        "gaps remain but no focused search has clear expected value."
                        " A research action is valid only when unresolved_gaps names "
                        "a material answer-critical gap and every assignment has a "
                        "concrete bounded objective. Do not retry a gap already "
                        "investigated without direct evidence unless a materially "
                        "different source or search strategy is identified. When no "
                        "such path is promising, finalize with uncertainty. A "
                        "rejected finalize remains a "
                        "best-effort stop; do not replace it with generic discovery."
                        " If remaining_searches is zero, finalize best effort and "
                        "do not assign research."
                    ),
                },
                {
                    "role": "user",
                    "content": lead_user_content(),
                },
            ],
            "response_format": _schema(_LeadPayload, "mast_thin_lead_decision"),
            "max_tokens": THIN_CONFIG.model.lead_max_tokens,
            "reasoning": {"effort": THIN_CONFIG.model.lead_reasoning},
        }
        fallback = _LeadPayload("finalize")
        next_wave = max((report.wave_index for report in reports), default=0) + 1

        def valid_assignment_objectives(payload: _LeadPayload) -> bool:
            return payload.action != "research" or all(
                _valid_bounded_text(raw.objective.strip(), "assignment objective")
                and not _contains_original_question(raw.objective, case.question)
                for raw in payload.assignments
            )

        try:
            result = _structured_call(
                body,
                cache=self.cache,
                budget=self.budget,
                response_type=_LeadPayload,
                fallback=fallback,
                provider_call=self.provider_call,
                validate_payload=valid_assignment_objectives,
            )
        except StructuredCallFailure as exc:
            _record_structured_failure(self, exc)
            if exc.reason_code == "budget_exhausted":
                raise ExpectedResearchInterruption(
                    "lead model budget exhausted", reason_code=exc.reason_code
                ) from exc
            # A failed lead call cannot authorize another research wave.
            return LeadDecision.finalize(
                unresolved_gaps=("Lead decision was interrupted.",),
                stop_basis="budget_or_interruption",
            )
        self.provider_calls += result.provider_calls
        self.cache_hits += int(result.cache_hit)
        self.cost_usd += result.cost_usd
        self.validation_failures += int(
            result.validation_failed and (result.provider_calls > 0 or result.cache_hit)
        )

        invalid_inspections = 0
        while (
            not result.validation_failed and result.payload.action == "inspect_report"
        ):
            report_id = result.payload.inspect_assignment_id.strip()
            report_to_inspect = next(
                (report for report in reports if report.assignment_id == report_id),
                None,
            )
            can_inspect_archived = (
                report_to_inspect is not None
                and report_id in noted_reports
                and report_id not in inspected_reports
            )
            has_unseen_quotes = report_to_inspect is not None and any(
                quote.quote_id not in visible_quote_ids
                for quote in report_to_inspect.quotes
            )
            if report_to_inspect is not None and (
                can_inspect_archived or has_unseen_quotes
            ):
                previously_visible = set(visible_quote_ids)
                inspected_reports.add(report_id)
                self.evidence_inspections += 1
                compact_reports, visible_quote_ids = lead_packet()
                self._emit_diagnostic(
                    "inspection_revealed",
                    assignment_id=report_id,
                    revealed_quote_ids=sorted(visible_quote_ids - previously_visible),
                )
                body = {
                    **body,
                    "messages": [
                        body["messages"][0],
                        {
                            **body["messages"][1],
                            "content": lead_user_content(),
                        },
                    ],
                }
            else:
                invalid_inspections += 1
                self._record_decision_rejection("inspect_report_has_no_unseen_quotes")
                if invalid_inspections >= 2:
                    return LeadDecision.finalize(
                        unresolved_gaps=(
                            "Lead could not inspect additional evidence.",
                        ),
                        stop_basis="best_effort_no_promising_search",
                    )
                body = {
                    **body,
                    "messages": [
                        *body["messages"],
                        {
                            "role": "user",
                            "content": (
                                "That report has no unseen quotes. Choose another "
                                "report with unseen_quote_count > 0, research, "
                                "or finalize."
                            ),
                        },
                    ],
                }
            try:
                result = _structured_call(
                    body,
                    cache=self.cache,
                    budget=self.budget,
                    response_type=_LeadPayload,
                    fallback=fallback,
                    provider_call=self.provider_call,
                    validate_payload=valid_assignment_objectives,
                )
            except StructuredCallFailure as exc:
                _record_structured_failure(self, exc)
                return LeadDecision.finalize(
                    unresolved_gaps=("Lead evidence inspection was interrupted.",),
                    stop_basis="budget_or_interruption",
                )
            self.provider_calls += result.provider_calls
            self.cache_hits += int(result.cache_hit)
            self.cost_usd += result.cost_usd
            self.validation_failures += int(
                result.validation_failed
                and (result.provider_calls > 0 or result.cache_hit)
            )

        accepted_quote_ids = visible_quote_ids

        def retain_current_note(payload: _LeadPayload) -> None:
            note = payload.research_note
            if note is None:
                self._emit_diagnostic("note_rejected", reason="absent")
                return
            if len(json.dumps(msgspec.to_builtins(note), ensure_ascii=False)) > (
                THIN_CONFIG.context.max_lead_note_chars
            ):
                self._emit_diagnostic("note_rejected", reason="oversized")
                return
            reports_by_id = {report.assignment_id: report for report in reports}
            findings = tuple(
                _LeadFinding(
                    statement=finding.statement.strip(),
                    quote_ids=tuple(dict.fromkeys(finding.quote_ids)),
                )
                for finding in note.findings
                if finding.statement.strip()
                and finding.quote_ids
                and all(
                    quote_id in accepted_quote_ids for quote_id in finding.quote_ids
                )
            )
            note_ids = {
                quote_id
                for finding in findings
                for quote_id in finding.quote_ids
            }
            covered_ids = {
                report_id
                for report_id in note.covered_assignment_ids
                if report_id in reports_by_id
                and (
                    reports_by_id[report_id].quotes
                    and any(
                        quote.quote_id in note_ids
                        for quote in reports_by_id[report_id].quotes
                    )
                )
            }
            dropped_findings = len(note.findings) - len(findings)
            dropped_coverage = len(note.covered_assignment_ids) - len(covered_ids)
            open_questions = tuple(
                dict.fromkeys(
                    text.strip() for text in note.open_questions if text.strip()
                )
            )
            uncertainties = tuple(
                dict.fromkeys(
                    text.strip() for text in note.uncertainties if text.strip()
                )
            )
            if dropped_findings or dropped_coverage:
                self._emit_diagnostic(
                    "note_sanitized",
                    dropped_findings=dropped_findings,
                    dropped_coverage=dropped_coverage,
                )
            if not (findings or open_questions or uncertainties):
                self._emit_diagnostic(
                    "note_rejected", reason="empty_after_sanitization"
                )
                return
            note = _LeadNote(
                findings=findings,
                open_questions=open_questions,
                uncertainties=uncertainties,
                covered_assignment_ids=tuple(sorted(covered_ids)),
                initial_brief_reviewed=(
                    note.initial_brief_reviewed
                    and dropped_findings == 0
                    and dropped_coverage == 0
                    and len(open_questions) == len(note.open_questions)
                    and len(uncertainties) == len(note.uncertainties)
                ),
            )
            self._research_note_by_case[case_key] = note
            self._noted_reports_by_case[case_key] = covered_ids
            inspected_reports.clear()
            self._emit_diagnostic(
                "note_accepted",
                covered_assignment_ids=sorted(covered_ids),
                note_quote_ids=sorted(note_ids),
                finding_count=len(note.findings),
                open_question_count=len(note.open_questions),
                uncertainty_count=len(note.uncertainties),
                initial_brief_reviewed=note.initial_brief_reviewed,
            )

        def quote_references(
            payload: _LeadPayload,
        ) -> tuple[tuple[str, ...], tuple[str, ...], set[str]]:
            support_quote_ids = tuple(
                dict.fromkeys(map(str, payload.support_quote_ids))
            )
            conflict_quote_ids = tuple(
                dict.fromkeys(map(str, payload.conflict_quote_ids))
            )
            referenced = set(support_quote_ids) | set(conflict_quote_ids)
            return (
                tuple(qid for qid in support_quote_ids if qid in accepted_quote_ids),
                tuple(qid for qid in conflict_quote_ids if qid in accepted_quote_ids),
                referenced - accepted_quote_ids,
            )

        def conservative_finalize(
            payload: _LeadPayload,
            reason: str,
            *,
            preserve_valid_citations: bool = True,
            support_quote_ids: tuple[str, ...] | None = None,
            conflict_quote_ids: tuple[str, ...] | None = None,
            additional_gaps: Sequence[str] = (),
        ) -> LeadDecision:
            payload_support_ids, payload_conflict_ids, _invalid = quote_references(
                payload
            )
            support_ids = (
                payload_support_ids
                if support_quote_ids is None
                else support_quote_ids
            )
            conflict_ids = (
                payload_conflict_ids
                if conflict_quote_ids is None
                else conflict_quote_ids
            )
            gaps = tuple(dict.fromkeys((*payload.unresolved_gaps, *additional_gaps)))
            if reason and reason not in gaps:
                gaps = (*gaps, reason)
            return LeadDecision.finalize(
                unresolved_gaps=gaps,
                stop_basis="best_effort_no_promising_search",
                selected_candidate="",
                support_quote_ids=support_ids if preserve_valid_citations else (),
                conflict_quote_ids=conflict_ids if preserve_valid_citations else (),
                comparison_rationale="",
            )

        repair_attempted = False

        def repair_finalize(reason: str) -> StructuredCallResult | None:
            nonlocal repair_attempted
            if repair_attempted:
                return None
            repair_attempted = True
            self._record_decision_rejection(reason)
            try:
                repair_result = _structured_call(
                    body
                    | {
                        "messages": [
                            *body["messages"],
                            {
                                "role": "user",
                                "content": (
                                    "One bounded finalize repair: return a valid "
                                    "finalize decision only. Do not request research. "
                                    "Use only accepted quote IDs and preserve any "
                                    "remaining uncertainty."
                                ),
                            },
                        ]
                    },
                    cache=self.cache,
                    budget=self.budget,
                    response_type=_LeadPayload,
                    fallback=fallback,
                    provider_call=self.provider_call,
                    cache_schema="mast-thin-lead-finalize-repair-v1",
                    validate_payload=lambda payload: payload.action == "finalize",
                )
            except StructuredCallFailure as exc:
                _record_structured_failure(self, exc)
                return None
            self.provider_calls += repair_result.provider_calls
            self.cache_hits += int(repair_result.cache_hit)
            self.cost_usd += repair_result.cost_usd
            self.validation_failures += int(
                repair_result.validation_failed
                and (repair_result.provider_calls > 0 or repair_result.cache_hit)
            )
            if repair_result.validation_failed:
                return None
            return repair_result

        if result.validation_failed:
            repaired = repair_finalize("malformed_finalize_decision")
            if repaired is not None:
                result = repaired
            else:
                return conservative_finalize(
                    result.payload,
                    "Lead finalize decision was malformed; the answer is best effort.",
                    preserve_valid_citations=False,
                )
        if remaining_searches <= 0 and result.payload.action != "finalize":
            support_quote_ids, conflict_quote_ids, invalid_quote_ids = quote_references(
                result.payload
            )
            unresolved_gaps = result.payload.unresolved_gaps
            stop_basis = "budget_or_interruption"
            selected_candidate = result.payload.selected_candidate
            if invalid_quote_ids:
                stop_basis = "best_effort_no_promising_search"
                unresolved_gaps = (
                    *unresolved_gaps,
                    "Unavailable lead citations were omitted at the search limit.",
                )
                selected_candidate = ""
            retain_current_note(result.payload)
            return LeadDecision.finalize(
                unresolved_gaps=unresolved_gaps,
                stop_basis=stop_basis,
                selected_candidate=selected_candidate,
                support_quote_ids=support_quote_ids,
                conflict_quote_ids=conflict_quote_ids,
                comparison_rationale=result.payload.comparison_rationale,
            )
        if result.payload.action == "finalize":
            support_quote_ids, conflict_quote_ids, invalid_quote_ids = quote_references(
                result.payload
            )
            if invalid_quote_ids:
                repaired = repair_finalize("unsupported_quote_reference")
                if repaired is not None:
                    result = repaired
                    support_quote_ids, conflict_quote_ids, invalid_quote_ids = (
                        quote_references(result.payload)
                    )
                if invalid_quote_ids:
                    self._record_decision_rejection(
                        "unsupported_quote_reference_repair_failed"
                    )
                    return conservative_finalize(
                        result.payload,
                        "Some lead citations were unavailable; answer is best effort.",
                        support_quote_ids=support_quote_ids,
                        conflict_quote_ids=conflict_quote_ids,
                    )

            # The lead owns semantic stopping. These fields can be checked for
            # internal consistency, but never authorize host-generated research.
            if result.payload.stop_basis == "supported" and (
                not support_quote_ids
                or conflict_quote_ids
                or result.payload.unresolved_gaps
            ):
                self._record_decision_rejection("supported_stop_inconsistent_fields")
                return conservative_finalize(
                    result.payload,
                    "The lead's supported claim conflicts with its evidence fields.",
                    support_quote_ids=support_quote_ids,
                    conflict_quote_ids=conflict_quote_ids,
                )
            retain_current_note(result.payload)
            return LeadDecision.finalize(
                unresolved_gaps=result.payload.unresolved_gaps,
                stop_basis=result.payload.stop_basis,
                selected_candidate=result.payload.selected_candidate,
                support_quote_ids=support_quote_ids,
                conflict_quote_ids=conflict_quote_ids,
                comparison_rationale=result.payload.comparison_rationale,
            )
        material_gaps = tuple(
            gap.strip() for gap in result.payload.unresolved_gaps if gap.strip()
        )
        if not material_gaps:
            self._record_decision_rejection("research_missing_material_gap")
            return conservative_finalize(
                result.payload,
                "The lead requested research without a material evidence gap.",
                preserve_valid_citations=False,
            )
        assignments: list[ResearchAssignment] = []
        for index, raw in enumerate(result.payload.assignments[:3], start=1):
            base_id = (
                re.sub(
                    r"[^A-Za-z0-9._:/-]+",
                    "-",
                    str(raw.assignment_id or f"research-{index}").strip(),
                ).strip("-")
                or f"research-{index}"
            )
            assignment_id = f"{base_id[:88]}-w{next_wave}-{index}"
            objective = str(raw.objective or "Resolve a bounded evidence gap").strip()
            if not assignment_id or not _valid_bounded_text(
                objective, "assignment objective"
            ) or _contains_original_question(objective, case.question):
                continue
            normalized_objective = " ".join(objective.casefold().split())
            if normalized_objective in {
                "research",
                "search",
                "continue research",
                "do more research",
                "find bounded evidence",
                "resolve a bounded evidence gap",
            }:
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
            self._record_decision_rejection("research_missing_concrete_objective")
            return conservative_finalize(
                result.payload,
                "The lead research request had no concrete bounded objective.",
                preserve_valid_citations=False,
            )
        retain_current_note(result.payload)
        return LeadDecision.research(
            assignments=tuple(assignments),
            unresolved_gaps=material_gaps,
        )


class OpenRouterResearcherBackend(ResearcherBackend):
    def __init__(
        self,
        *,
        case: CaseIdentity,
        cache: LLMResponseCache,
        budget: CostBudget,
        max_read_documents: int = THIN_CONFIG.retrieval.max_read_documents,
        max_searches_per_assignment: int = (
            CONTROLLER_LIMITS.max_searches_per_assignment
        ),
        provider_call: Callable[[Mapping[str, Any]], tuple[dict[str, Any], float]] = (
            call_openrouter
        ),
    ) -> None:
        if max_read_documents <= 0 or max_searches_per_assignment <= 0:
            raise ValueError("researcher limits must be positive")
        self.case = case
        self.cache = cache
        self.budget = budget
        self.max_read_documents = max_read_documents
        self.max_searches_per_assignment = max_searches_per_assignment
        self.provider_call = provider_call
        self.provider_calls = 0
        self.cache_hits = 0
        self.cost_usd = 0.0
        self.validation_failures = 0
        self.interruption_codes: list[str] = []

    def research(
        self,
        case_identity: tuple[str, str],
        assignment: ResearchAssignment,
        tools: WorkerTools,
    ) -> ResearchReport:
        if case_identity != (self.case.qid, self.case.question_sha256):
            raise ValueError("researcher case identity mismatch")
        original_question = {
            "language": self.case.language,
            "text": self.case.question,
        }
        planning_fallback = _ResearchPayload(
            queries=(assignment.objective[:240],),
            focused_question=assignment.objective[:240],
            remaining_gap=assignment.objective[:500],
        )
        rejected_actions: list[str] = []
        search_observations: list[str] = []
        for iteration in range(
            min(self.max_searches_per_assignment, tools.searches_remaining)
        ):
            planning_body = {
                "model": PINNED_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Choose the next single action for one bounded research "
                            "assignment. The complete original multilingual question "
                            "is authoritative. The unchanged native-language query has "
                            "already been searched once. Return zero queries when the "
                            "current evidence resolves the objective or another search "
                            "has no clear expected value; otherwise return exactly one "
                            "focused follow-up query and one focused read question. "
                            "Follow-ups may use any useful language. Treat inferred "
                            "identities, dates, places, and relationships as "
                            "hypotheses until quoted evidence supports the necessary "
                            "links. If an uncertain anchor is unsupported or progress "
                            "has stalled, "
                            "search from the original clues without that anchor. Never "
                            "reproduce source documents."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "original_question": original_question,
                                "assignment_id": assignment.assignment_id,
                                "objective": assignment.objective,
                                "iteration": iteration + 1,
                                "context_quotes": _quote_payload(
                                    assignment.context_quotes
                                ),
                                "evidence_so_far": _quote_payload(tools.quotes),
                                "queries_tried": list(
                                    getattr(tools, "queries_tried", ())
                                ),
                                "rejected_actions": rejected_actions,
                                "search_observations": search_observations,
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                    },
                ],
                "response_format": _schema(
                    _ResearchPayload, "mast_thin_research_next_action"
                ),
                "max_tokens": WORKER_MAX_TOKENS,
                "reasoning": {"effort": THIN_CONFIG.model.worker_reasoning},
            }
            fallback = planning_fallback if iteration == 0 else _ResearchPayload()
            try:
                plan = _structured_call(
                    planning_body,
                    cache=self.cache,
                    budget=self.budget,
                    response_type=_ResearchPayload,
                    fallback=fallback,
                    provider_call=self.provider_call,
                )
            except StructuredCallFailure as exc:
                _record_structured_failure(self, exc)
                if exc.reason_code == "budget_exhausted":
                    raise ExpectedResearchInterruption(
                        "research model budget exhausted", reason_code=exc.reason_code
                    ) from exc
                if iteration == 0:
                    plan = StructuredCallResult(
                        fallback, False, 0, 0.0, True, planning_body
                    )
                else:
                    break
            self.provider_calls += plan.provider_calls
            self.cache_hits += int(plan.cache_hit)
            self.cost_usd += plan.cost_usd
            self.validation_failures += int(
                plan.validation_failed and (plan.provider_calls > 0 or plan.cache_hit)
            )
            query = next(
                (
                    str(value).strip()[:320]
                    for value in plan.payload.queries
                    if str(value).strip()
                ),
                "",
            )
            if not query:
                break
            focused = str(
                plan.payload.focused_question or assignment.objective
            ).strip()[:320]
            try:
                search_result = tools.search(query, "resolve the assigned evidence gap")
            except ResearchActionRejected:
                rejected_actions.append(
                    "The proposed query was already attempted; choose a materially "
                    "different query or stop."
                )
                continue
            grouped: dict[str, list[str]] = {}
            for passage in search_result.passages:
                grouped.setdefault(passage.document_id, []).append(passage.text)
            unavailable_ids = {
                item.document_id
                for item in getattr(tools, "known_read_outcomes", ())
                if item.status == "failed"
                and not item.retryable
                and item.http_status in {400, 413, 422}
            }
            grouped = {
                document_id: snippets
                for document_id, snippets in grouped.items()
                if document_id not in unavailable_ids
            }
            if not grouped:
                search_observations.append("No available results in this search.")
                if plan.validation_failed:
                    break
                continue
            selection_schema = _schema(
                _ReadSelectionPayload, "mast_thin_read_selection"
            )
            allowed_ids = list(grouped)
            schema_body = selection_schema["json_schema"]["schema"]
            schema_body["properties"]["document_ids"]["items"]["enum"] = allowed_ids
            schema_body["$defs"]["_ReadSelectionPayload"]["properties"][
                "document_ids"
            ]["items"]["enum"] = allowed_ids
            selection_body = {
                "model": PINNED_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are the focused researcher inspecting the complete "
                            "search-result snippet packet before any full-document "
                            f"read. Choose up to {self.max_read_documents} document "
                            "IDs worth opening "
                            "for the assigned objective, in your preferred order; "
                            "they need not be the highest ranked results. Choose no "
                            "documents if none has a clear reason to read. "
                            "Treat titles "
                            "and snippets as leads, not established facts. Briefly "
                            "record what this search found or failed to find so your "
                            "next search can change course. Return only IDs present in "
                            "the supplied results. Full documents will be read by an "
                            "isolated reader, not by you. Set focused_question "
                            "for those selected documents using what you saw in "
                            "the snippets."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "original_question": original_question,
                                "assignment_id": assignment.assignment_id,
                                "objective": assignment.objective,
                                "search_query": query,
                                "focused_read_question": focused,
                                "context_quotes": _quote_payload(
                                    assignment.context_quotes
                                ),
                                "evidence_so_far": _quote_payload(tools.quotes),
                                "max_read_documents": self.max_read_documents,
                                "results": [
                                    {"document_id": document_id, "snippets": snippets}
                                    for document_id, snippets in grouped.items()
                                ],
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                    },
                ],
                "response_format": selection_schema,
                "max_tokens": WORKER_MAX_TOKENS,
                "reasoning": {"effort": THIN_CONFIG.model.worker_reasoning},
            }

            def valid_selection(
                payload: _ReadSelectionPayload,
                available_documents: frozenset[str] = frozenset(grouped),
                default_focused: str = focused,
            ) -> bool:
                document_ids = payload.document_ids
                read_question = payload.focused_question.strip() or default_focused
                return (
                    len(document_ids) <= self.max_read_documents
                    and len(document_ids) == len(set(document_ids))
                    and all(
                        document_id in available_documents
                        for document_id in document_ids
                    )
                    and (
                        not document_ids
                        or (
                            bool(read_question)
                            and not _contains_original_question(
                                read_question, self.case.question
                            )
                        )
                    )
                )

            selection: StructuredCallResult | None = None
            for selection_attempt in range(2):
                request = selection_body
                if selection_attempt:
                    request = {
                        **selection_body,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "The previous document choice was invalid. "
                                    "Reinspect the same complete search results. "
                                    "Choose only listed document IDs, at most "
                                    f"{self.max_read_documents}, with a focused "
                                    "read question that does not copy the original "
                                    "question. Return valid JSON."
                                ),
                            },
                            selection_body["messages"][1],
                        ],
                    }
                try:
                    attempted = _structured_call(
                        request,
                        cache=self.cache,
                        budget=self.budget,
                        response_type=_ReadSelectionPayload,
                        fallback=_ReadSelectionPayload(),
                        provider_call=self.provider_call,
                        cache_schema="mast-thin-read-selection-v2",
                        validate_payload=valid_selection,
                    )
                except StructuredCallFailure as exc:
                    _record_structured_failure(self, exc)
                    if exc.reason_code == "budget_exhausted":
                        raise ExpectedResearchInterruption(
                            "selection model budget exhausted",
                            reason_code=exc.reason_code,
                        ) from exc
                    break
                self.provider_calls += attempted.provider_calls
                self.cache_hits += int(attempted.cache_hit)
                self.cost_usd += attempted.cost_usd
                self.validation_failures += int(
                    attempted.validation_failed
                    and (attempted.provider_calls > 0 or attempted.cache_hit)
                )
                if not attempted.validation_failed:
                    selection = attempted
                    break
            if selection is None:
                rejected_actions.append(
                    "Search results could not be assessed; choose a new query or stop."
                )
                if plan.validation_failed:
                    break
                continue
            observation = selection.payload.search_observation.strip()[:500]
            if observation:
                search_observations.append(observation)
            document_ids = tuple(selection.payload.document_ids)
            if document_ids:
                read_question = selection.payload.focused_question.strip()[:320]
                tools.read(
                    search_result,
                    read_question or focused,
                    document_ids=document_ids,
                )
            if plan.validation_failed:
                break
        synthesis_quotes = tuple(
            {
                quote.quote_id: quote
                for quote in (*assignment.context_quotes, *tools.quotes)
            }.values()
        )
        synthesis_fallback = _ResearchSynthesisPayload(
            uncertainty=(
                (
                    "Post-read synthesis unavailable; validated quotes were retained."
                    if synthesis_quotes
                    else (
                        "No validated source evidence was collected "
                        "for this assignment."
                    )
                ),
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
                        "below against the authoritative original multilingual "
                        "question and focused assignment. Do not infer unsupported "
                        "candidates or reproduce source documents. For every candidate "
                        "return a candidate_assessment that cites supporting and "
                        "conflicting quote IDs, names missing identification links, "
                        "and explains the comparison. Distinguish what a source says "
                        "from whether it concerns the requested target. Return "
                        "explicit uncertainty when the quotes do not resolve the "
                        "assignment. Select up to "
                        f"{THIN_CONFIG.context.lead_quotes_per_report} "
                        "lead_quote_ids containing the decisive support or conflict "
                        "for the assignment. The lead sees only those selected quote "
                        "texts plus this synthesis; other validated quotes remain "
                        "available to the finalizer. Select no IDs if none of the "
                        "quotes materially informs the assignment."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "original_question": original_question,
                            "assignment_id": assignment.assignment_id,
                            "objective": assignment.objective,
                            "quote_records": _quote_payload(synthesis_quotes),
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
            "reasoning": {"effort": THIN_CONFIG.model.worker_reasoning},
        }
        if synthesis_quotes:
            try:
                synthesis = _structured_call(
                    synthesis_body,
                    cache=self.cache,
                    budget=self.budget,
                    response_type=_ResearchSynthesisPayload,
                    fallback=synthesis_fallback,
                    provider_call=self.provider_call,
                )
            except StructuredCallFailure as exc:
                _record_structured_failure(self, exc)
                if exc.reason_code == "budget_exhausted":
                    raise ExpectedResearchInterruption(
                        "synthesis model budget exhausted",
                        reason_code=exc.reason_code,
                    ) from exc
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
        self.validation_failures += int(
            synthesis.validation_failed
            and (synthesis.provider_calls > 0 or synthesis.cache_hit)
        )
        known_quote_ids = {quote.quote_id for quote in synthesis_quotes}
        selected_ids = tuple(dict.fromkeys(map(str, synthesis.payload.lead_quote_ids)))
        invalid_lead_refs = any(
            quote_id not in known_quote_ids for quote_id in selected_ids
        )
        selected_ids = tuple(
            quote_id for quote_id in selected_ids if quote_id in known_quote_ids
        )[: THIN_CONFIG.context.lead_quotes_per_report]
        if synthesis.validation_failed and not selected_ids:
            selected_ids = tuple(
                quote.quote_id
                for quote in synthesis_quotes[
                    : THIN_CONFIG.context.lead_quotes_per_report
                ]
            )
        candidate_assessments: list[CandidateAssessment] = []
        invalid_assessment_refs = False
        for item in synthesis.payload.candidate_assessments[:8]:
            support_ids = tuple(dict.fromkeys(map(str, item.support_quote_ids)))
            conflict_ids = tuple(dict.fromkeys(map(str, item.conflict_quote_ids)))
            if any(
                quote_id not in known_quote_ids
                for quote_id in (*support_ids, *conflict_ids)
            ):
                invalid_assessment_refs = True
                continue
            candidate = str(item.candidate).strip()[:1000]
            rationale = str(item.rationale).strip()[:1000]
            if not candidate or not rationale:
                continue
            candidate_assessments.append(
                CandidateAssessment(
                    candidate=candidate,
                    support_quote_ids=support_ids,
                    conflict_quote_ids=conflict_ids,
                    missing_links=tuple(
                        str(value)[:500] for value in item.missing_links[:8]
                    ),
                    rationale=rationale,
                )
            )
        synthesis_uncertainty = [
            str(item)[:500] for item in synthesis.payload.uncertainty[:8]
        ]
        if invalid_assessment_refs:
            synthesis_uncertainty.append(
                "A candidate assessment referenced unknown evidence and was withheld."
            )
        if invalid_lead_refs:
            synthesis_uncertainty.append(
                "Some selected lead evidence IDs were unknown and were withheld."
            )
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
            uncertainty=tuple(synthesis_uncertainty),
            queries_tried=(),
            document_ids=(),
            remaining_gap=str(synthesis.payload.remaining_gap)[:1000],
            searches_used=0,
            lead_quote_ids=selected_ids,
            candidate_assessments=tuple(candidate_assessments),
        )


class OpenRouterFinalizerBackend:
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
        self.interruption_codes: list[str] = []

    def finalize(
        self,
        case: CaseIdentity,
        initial: InitialReport,
        reports: tuple[ResearchReport, ...],
        stop_reason: str,
        lead_decision: LeadDecision | None = None,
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
                            "quote_refs": list(report.quote_refs),
                            "candidates": list(report.candidates)[:8],
                            "contradictions": list(report.contradictions)[:8],
                            "assumptions": list(report.assumptions)[:8],
                            "uncertainty": list(report.uncertainty)[:8],
                            "candidate_assessments": _assessment_payload(
                                report.candidate_assessments
                            ),
                            "remaining_gap": report.remaining_gap[:1000],
                        }
                        for report in reports
                    ],
                    "stop_reason": stop_reason,
                    "lead_decision": (
                        {
                            "stop_basis": lead_decision.stop_basis,
                            "selected_candidate": lead_decision.selected_candidate,
                            "support_quote_ids": list(lead_decision.support_quote_ids),
                            "conflict_quote_ids": list(
                                lead_decision.conflict_quote_ids
                            ),
                            "comparison_rationale": (
                                lead_decision.comparison_rationale
                            ),
                            "unresolved_gaps": list(lead_decision.unresolved_gaps),
                        }
                        if lead_decision is not None
                        else None
                    ),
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
                        "Answer in English, regardless of the question or research "
                        "languages. The answer field must contain only the value or "
                        "values requested by the question, such as a name, place, "
                        "date, title, number, or short list. Do not put an "
                        "explanation, lead-in, qualification, citation, or Markdown "
                        "formatting in "
                        "the answer field. Preserve the standard spelling of proper "
                        "names and official titles when translation would change them. "
                        "Put any qualification or evidence gap only in uncertainty. "
                        "Ground the answer only in compact quote records. Assess all "
                        "reported support, conflicts, and uncertainty against the "
                        "authoritative original question, even if the lead marked the "
                        "answer supported. If the lead reports unresolved gaps or a "
                        "best-effort stop, preserve that uncertainty. "
                        "If research_time_exhausted appears as the stop reason, "
                        "answer from the retained evidence and state what remains "
                        "unresolved. Distinguish a "
                        "source claim "
                        "from evidence that the claim belongs to the requested target. "
                        "Cite quote IDs exactly. State unresolved "
                        "uncertainty briefly. Never reproduce full source documents."
                    ),
                },
                user_message,
            ],
            "response_format": _schema(_FinalPayload, "mast_thin_final_answer"),
            "max_tokens": FINALIZER_MAX_TOKENS,
            "reasoning": {"effort": THIN_CONFIG.model.finalizer_reasoning},
        }
        retained_evidence = bool(initial.quotes) or any(
            report.quotes or report.quote_refs or report.candidates
            for report in reports
        )
        fallback = _FinalPayload(
            answer=(
                "Best-effort answer unavailable; validated evidence was retained."
                if retained_evidence
                else (
                    "Best-effort answer unavailable; no validated evidence was "
                    "retained."
                )
            ),
            uncertainty=(
                "Final English synthesis was unavailable; the answer remains "
                "unresolved."
            ),
            language="en",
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
        except StructuredCallFailure as exc:
            self.interruption_codes.append(exc.reason_code)
            self.provider_calls += exc.provider_calls
            self.cost_usd += exc.cost_usd
            return FinalAnswer(
                answer=fallback.answer,
                citation_ids=(),
                uncertainty=fallback.uncertainty,
            )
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
                            "Answer in English. The answer field must contain only "
                            "the requested value or values, with no explanation, "
                            "lead-in, qualification, citation, or Markdown. Put any "
                            "qualification only in uncertainty. Use only supplied "
                            "quote IDs as citations."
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
            except StructuredCallFailure as exc:
                self.interruption_codes.append(exc.reason_code)
                self.provider_calls += result.provider_calls + exc.provider_calls
                self.cost_usd += result.cost_usd + exc.cost_usd
                return FinalAnswer(
                    answer=fallback.answer,
                    citation_ids=(),
                    uncertainty=fallback.uncertainty,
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
        reader: OpenRouterReaderBackend,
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
            "lead_evidence_inspections": sum(
                getattr(item, "evidence_inspections", 0) for item in self.backends
            ),
        }


def build_live_controller(
    *,
    case: CaseIdentity,
    cache: LLMResponseCache,
    budget: CostBudget,
    dense_source: Callable[[str], Sequence[ScoredPassage]] | None = None,
    passages: Sequence[Passage] | None = None,
    search_backend: SearchBackend | None = None,
    reader_wrapper: Callable[[ReaderBackend], ReaderBackend] | None = None,
    max_read_documents: int = THIN_CONFIG.retrieval.max_read_documents,
    limits: ControllerLimits = CONTROLLER_LIMITS,
    provider_call: Callable[[Mapping[str, Any]], tuple[dict[str, Any], float]] = (
        call_openrouter
    ),
) -> LiveControllerBundle:
    from mast_retrieval.thin_controller import ThinResearchController

    if search_backend is None:
        if dense_source is None or passages is None:
            raise ValueError(
                "dense_source and passages are required without a search backend"
            )
        search: SearchBackend = HybridSearchBackend(
            dense_source=dense_source, passages=passages
        )
    else:
        search = search_backend
    isolated_reader = _CaseAwareReaderBackend(
        case,
        cache=cache,
        budget=budget,
        provider_call=provider_call,
    )
    reader = (
        reader_wrapper(isolated_reader)
        if reader_wrapper is not None
        else isolated_reader
    )
    lead = OpenRouterLeadBackend(
        cache=cache, budget=budget, provider_call=provider_call
    )
    researcher = OpenRouterResearcherBackend(
        case=case,
        cache=cache,
        budget=budget,
        max_read_documents=max_read_documents,
        max_searches_per_assignment=limits.max_searches_per_assignment,
        provider_call=provider_call,
    )
    finalizer = OpenRouterFinalizerBackend(
        cache=cache, budget=budget, provider_call=provider_call
    )
    controller = ThinResearchController(
        search=search,
        reader=reader,
        lead=lead,
        researcher=researcher,
        finalizer=finalizer,
        limits=limits,
        researchers_per_wave=limits.max_workers_per_wave,
    )
    return LiveControllerBundle(
        controller, isolated_reader, (lead, researcher, finalizer)
    )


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


# Keep the old names for historical experiment scripts and tests.
CachedLunaReaderBackend = OpenRouterReaderBackend
LunaLeadBackend = OpenRouterLeadBackend
LunaResearcherBackend = OpenRouterResearcherBackend
LunaFinalizerBackend = OpenRouterFinalizerBackend


__all__ = [
    "CANARY_QIDS",
    "CANARY_RUN_ID",
    "CONTROLLER_LIMITS",
    "MAX_COST_USD",
    "PINNED_MODEL",
    "CachedLunaReaderBackend",
    "OpenRouterReaderBackend",
    "OpenRouterLeadBackend",
    "OpenRouterResearcherBackend",
    "OpenRouterFinalizerBackend",
    "HybridSearchBackend",
    "LiveControllerBundle",
    "StructuredCallFailure",
    "StructuredCallResult",
    "build_live_controller",
    "build_reader_bundle",
    "compact_prompt_context",
    "dense_source_from_raw_retriever",
]
