#!/usr/bin/env python3
"""Run one private thin-controller case through the canonical serverless path."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mast_retrieval.artifact_store import ArtifactStore
from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.openrouter import call_openrouter
from mast_retrieval.rag import CostBudget
from mast_retrieval.thin_config import DEFAULT_THIN_CONFIG_PATH
from mast_retrieval.thin_controller import (
    CaseIdentity,
    ReaderBackend,
    ResearchReport,
    SearchBackend,
    SearchEvent,
    SearchResult,
    sanitized_run_record,
)
from mast_retrieval.thin_live import THIN_CONFIG, build_live_controller
from mast_retrieval.thin_serverless import (
    ServerlessControllerAdapters,
    ServerlessRetrievalClient,
)

SCHEMA = "mast-thin-serverless-canary-v1"
MAX_ALLOWED_COST_USD = THIN_CONFIG.runtime.max_cost_usd
STARTUP_DEADLINE_SECONDS = THIN_CONFIG.runtime.startup_deadline_seconds
DEFAULT_ENDPOINT = THIN_CONFIG.runtime.endpoint_url
DEPLOYED_IMAGE = THIN_CONFIG.runtime.deployed_image


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _summarize_trace(path: Path) -> dict[str, object]:
    """Aggregate event metadata without duplicating private trajectory text."""

    stages: dict[str, dict[str, Any]] = {}
    operations: dict[str, dict[str, float | int]] = {}
    structured_operations: dict[str, dict[str, int]] = {}
    reader_validation_categories: dict[str, int] = {}
    terminal_outcome: str | None = None
    elapsed_seconds = 0.0
    unpriced_provider_failures = 0
    reader_repairs = 0
    reader_cache_hits = 0
    reader_budget_charge_usd = 0.0
    reader_unknown_reserve_usd = 0.0
    accepted_reports = 0
    accepted_report_quotes = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        stage = str(event["stage"])
        outcome = str(event["outcome"])
        elapsed_seconds = float(event["elapsed_seconds"])
        row = stages.setdefault(
            stage,
            {
                "started": 0,
                "completed": 0,
                "failed": 0,
                "duration_seconds": 0.0,
                "outcomes": {},
            },
        )
        outcomes = row["outcomes"]
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        if outcome in ("started", "completed", "failed"):
            row[outcome] += 1
        if outcome in ("completed", "failed"):
            duration = event.get("duration_seconds")
            if isinstance(duration, (int, float)):
                row["duration_seconds"] = round(row["duration_seconds"] + duration, 3)
        if stage == "run" and outcome in ("completed", "failed"):
            terminal_outcome = outcome
        if stage == "reader_generation":
            reader_repairs += int(event.get("repair_used") is True)
            reader_cache_hits += int(event.get("cache_hit") is True)
            charge = event.get("budget_charge_usd")
            if isinstance(charge, (int, float)):
                reader_budget_charge_usd += charge
            reserve = event.get("unknown_reserve_usd")
            if isinstance(reserve, (int, float)):
                reader_unknown_reserve_usd += reserve
            categories = event.get("validation_categories")
            if isinstance(categories, list):
                for category in categories:
                    if isinstance(category, str):
                        reader_validation_categories[category] = (
                            reader_validation_categories.get(category, 0) + 1
                        )
        if stage == "research_report" and outcome == "accepted":
            accepted_reports += 1
            accepted_report_quotes += int(event.get("quote_count", 0))
        if stage == "structured_call" and outcome == "completed":
            operation = str(event.get("operation") or "unknown")
            structured = structured_operations.setdefault(
                operation,
                {"calls": 0, "cache_hits": 0, "validation_failures": 0},
            )
            structured["calls"] += 1
            structured["cache_hits"] += int(event.get("cache_hit") is True)
            structured["validation_failures"] += int(
                event.get("validation_failed") is True
            )
        if stage != "provider_call":
            continue
        operation = event.get("operation") or event.get("kind") or "unknown"
        model = operations.setdefault(
            str(operation),
            {
                "started": 0,
                "completed": 0,
                "failed": 0,
                "duration_seconds": 0.0,
                "reported_cost_usd": 0.0,
                "cost_reported_calls": 0,
                "cache_discount_usd": 0.0,
                "cache_discount_reported_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_prompt_tokens": 0,
                "cache_write_tokens": 0,
                "cache_usage_reported_calls": 0,
            },
        )
        if outcome in ("started", "completed", "failed"):
            model[outcome] += 1
        if outcome in ("completed", "failed"):
            duration = event.get("duration_seconds")
            if isinstance(duration, (int, float)):
                model["duration_seconds"] = round(
                    model["duration_seconds"] + duration, 3
                )
        if outcome == "completed":
            cost = event.get("reported_cost_usd")
            if (
                isinstance(cost, (int, float))
                and not isinstance(cost, bool)
                and math.isfinite(cost)
                and cost >= 0
            ):
                model["reported_cost_usd"] = round(model["reported_cost_usd"] + cost, 8)
                model["cost_reported_calls"] += 1
            discount = event.get("cache_discount_usd")
            if (
                isinstance(discount, (int, float))
                and not isinstance(discount, bool)
                and math.isfinite(discount)
            ):
                model["cache_discount_usd"] = round(
                    model["cache_discount_usd"] + discount, 8
                )
                model["cache_discount_reported_calls"] += 1
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "cached_prompt_tokens",
                "cache_write_tokens",
            ):
                value = event.get(key)
                if (
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and value >= 0
                ):
                    model[key] += value
            if isinstance(event.get("cached_prompt_tokens"), int) and not isinstance(
                event["cached_prompt_tokens"], bool
            ):
                model["cache_usage_reported_calls"] += 1
        elif outcome == "failed":
            unpriced_provider_failures += 1
    return {
        "schema": "mast-thin-trace-summary-v1",
        "terminal_outcome": terminal_outcome,
        "elapsed_seconds": elapsed_seconds,
        "stages": stages,
        "model_operations": operations,
        "structured_operations": structured_operations,
        "reader_validation_categories": reader_validation_categories,
        "reader_repairs": reader_repairs,
        "reader_cache_hits": reader_cache_hits,
        "reader_budget_charge_usd": round(reader_budget_charge_usd, 8),
        "reader_unknown_reserve_usd": round(reader_unknown_reserve_usd, 8),
        "unpriced_provider_failures": unpriced_provider_failures,
        "accepted_reports": accepted_reports,
        "accepted_report_quotes": accepted_report_quotes,
    }


class _EventLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.started = time.monotonic()
        self.sequence = 0

    def write(self, stage: str, outcome: str, **fields: object) -> None:
        with self._lock:
            self.sequence += 1
            event = {
                "sequence": self.sequence,
                "elapsed_seconds": round(time.monotonic() - self.started, 3),
                "stage": stage,
                "outcome": outcome,
                **fields,
            }
            encoded = json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n"
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()


class _TracedProviderCall:
    """Keep complete request/response evidence in ignored per-run artifacts."""

    def __init__(self, delegate, events: _EventLog):  # type: ignore[no-untyped-def]
        self.delegate = delegate
        self.events = events
        self.artifact_dir = events.path.parent / "provider-responses"

    def record_structured_result(self, result: Any) -> None:
        response_format = result.request.get("response_format")
        schema = (
            response_format.get("json_schema")
            if isinstance(response_format, Mapping)
            else None
        )
        self.events.write(
            "structured_call",
            "completed",
            operation=schema.get("name") if isinstance(schema, Mapping) else None,
            cache_hit=result.cache_hit,
            validation_failed=result.validation_failed,
            provider_calls=result.provider_calls,
            cost_usd=result.cost_usd,
        )

    def __call__(self, body: Mapping[str, Any]) -> tuple[dict[str, Any], float]:
        call_id = uuid.uuid4().hex
        response_format = body.get("response_format")
        schema = (
            response_format.get("json_schema")
            if isinstance(response_format, Mapping)
            else None
        )
        operation = schema.get("name") if isinstance(schema, Mapping) else None
        kind = (
            "document_reader"
            if "mast_reader_model_revision" in body
            or operation
            in {"mast_document_excerpt_selection", "mast_document_findings"}
            else "controller"
        )
        request_bytes = json.dumps(body, ensure_ascii=False, sort_keys=True).encode()
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        request_path = self.artifact_dir / f"{call_id}-request.json.gz"
        request_path.write_bytes(gzip.compress(request_bytes, mtime=0))
        started = time.monotonic()
        self.events.write(
            "provider_call",
            "started",
            call_id=call_id,
            kind=kind,
            operation=operation,
            request_artifact=str(request_path.relative_to(self.events.path.parent)),
            request_bytes=len(request_bytes),
            request_sha256=hashlib.sha256(request_bytes).hexdigest(),
        )
        try:
            raw, latency = self.delegate(body)
        except BaseException as exc:
            self.events.write(
                "provider_call",
                "failed",
                call_id=call_id,
                kind=kind,
                operation=operation,
                duration_seconds=round(time.monotonic() - started, 3),
                error_type=type(exc).__name__,
                reason_code=getattr(exc, "reason_code", None),
            )
            raise
        response_bytes = json.dumps(raw, ensure_ascii=False, sort_keys=True).encode()
        response_path = self.artifact_dir / f"{call_id}-response.json.gz"
        response_path.write_bytes(gzip.compress(response_bytes, mtime=0))
        usage = raw.get("usage") if isinstance(raw, Mapping) else None
        cost = usage.get("cost") if isinstance(usage, Mapping) else None
        discount = raw.get("cache_discount") if isinstance(raw, Mapping) else None
        if discount is None and isinstance(usage, Mapping):
            discount = usage.get("cache_discount")
        prompt_details = (
            usage.get("prompt_tokens_details") if isinstance(usage, Mapping) else None
        )
        choices = raw.get("choices") if isinstance(raw, Mapping) else None
        finish_reason = (
            choices[0].get("finish_reason")
            if isinstance(choices, list) and choices and isinstance(choices[0], Mapping)
            else None
        )
        self.events.write(
            "provider_call",
            "completed",
            call_id=call_id,
            kind=kind,
            operation=operation,
            duration_seconds=round(time.monotonic() - started, 3),
            latency_seconds=round(float(latency), 3),
            response_artifact=str(response_path.relative_to(self.events.path.parent)),
            response_bytes=len(response_bytes),
            finish_reason=finish_reason,
            reported_cost_usd=cost
            if isinstance(cost, (int, float))
            and not isinstance(cost, bool)
            and math.isfinite(cost)
            and cost >= 0
            else None,
            cache_discount_usd=discount
            if isinstance(discount, (int, float))
            and not isinstance(discount, bool)
            and math.isfinite(discount)
            else None,
            prompt_tokens=usage.get("prompt_tokens")
            if isinstance(usage, Mapping)
            else None,
            completion_tokens=usage.get("completion_tokens")
            if isinstance(usage, Mapping)
            else None,
            cached_prompt_tokens=prompt_details.get("cached_tokens")
            if isinstance(prompt_details, Mapping)
            else None,
            cache_write_tokens=prompt_details.get("cache_write_tokens")
            if isinstance(prompt_details, Mapping)
            else None,
        )
        return raw, latency


class _TracedRetrievalClient:
    """Separate endpoint startup, GPU search, and document-fetch wall time."""

    def __init__(self, delegate: Any, events: _EventLog) -> None:
        self.delegate = delegate
        self.events = events

    def __getattr__(self, name: str) -> Any:
        return getattr(self.delegate, name)

    def _call(
        self,
        stage: str,
        function: Any,
        fields: dict[str, object],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        started = time.monotonic()
        self.events.write(stage, "started", **fields)
        try:
            value = function(*args, **kwargs)
        except BaseException as exc:
            self.events.write(
                stage,
                "failed",
                duration_seconds=round(time.monotonic() - started, 3),
                error_type=type(exc).__name__,
                reason_code=getattr(exc, "reason_code", getattr(exc, "code", None)),
            )
            raise
        details: dict[str, object] = {}
        if stage == "serverless_search":
            details = {
                "document_count": len(value.results),
                "service_timings_ms": value.timings_ms,
            }
        elif stage == "serverless_read_full":
            details = {
                "document_id": fields["document_id"],
                "content_bytes": len(value.content.encode()),
            }
        else:
            details = {"corpus_release": value}
        self.events.write(
            stage,
            "completed",
            duration_seconds=round(time.monotonic() - started, 3),
            **details,
        )
        return value

    def wait_until_ready(self, **kwargs: Any) -> str:
        return self._call(
            "endpoint_ready", self.delegate.wait_until_ready, {}, **kwargs
        )

    def search(self, query: str, **kwargs: Any) -> Any:
        return self._call(
            "serverless_search",
            self.delegate.search,
            {"query_sha256": _sha256_bytes(query.encode())},
            query,
            **kwargs,
        )

    def read_full(self, provenance: Any, **kwargs: Any) -> Any:
        return self._call(
            "serverless_read_full",
            self.delegate.read_full,
            {"document_id": provenance.document_id},
            provenance,
            **kwargs,
        )


class _TracedSearch(SearchBackend):
    def __init__(self, delegate: SearchBackend, events: _EventLog) -> None:
        self.delegate = delegate
        self.events = events

    def search(self, case: CaseIdentity, event: SearchEvent) -> SearchResult:
        started = time.monotonic()
        self.events.write(
            "search",
            "started",
            query=event.query,
            purpose=event.purpose,
            worker_id=event.worker_id,
            original_query=event.original_query,
            wave_index=event.wave_index,
            query_sha256=event.search_query_sha256,
        )
        try:
            result = self.delegate.search(case, event)
        except BaseException as exc:
            self.events.write(
                "search",
                "failed",
                duration_seconds=round(time.monotonic() - started, 3),
                error_type=type(exc).__name__,
                reason_code=getattr(exc, "reason_code", None),
            )
            raise
        self.events.write(
            "search",
            "completed",
            duration_seconds=round(time.monotonic() - started, 3),
            passage_count=len(result.passages),
            document_count=len({row.document_id for row in result.passages}),
            passages=[
                {"rank": rank, **asdict(row)}
                for rank, row in enumerate(result.passages, 1)
            ],
        )
        return result


class _TracedReader(ReaderBackend):
    def __init__(self, delegate: ReaderBackend, events: _EventLog) -> None:
        self.delegate = delegate
        self.events = events

    @property
    def interruption_codes(self) -> object:
        return getattr(self.delegate, "interruption_codes", ())

    def read_initial(self, case: CaseIdentity, result: SearchResult):  # type: ignore[no-untyped-def]
        return self._call(
            "initial_reader",
            self.delegate.read_initial,
            case,
            result,
            document_ids=list(dict.fromkeys(p.document_id for p in result.passages)),
        )

    def read_document(self, case_identity, result, focused_question):  # type: ignore[no-untyped-def]
        return self._call(
            "document_reader",
            self.delegate.read_document,
            case_identity,
            result,
            focused_question,
            document_ids=list(dict.fromkeys(p.document_id for p in result.passages)),
            focused_question=focused_question,
        )

    def _call(self, stage: str, function, *args, **fields):  # type: ignore[no-untyped-def]
        metrics_backend = getattr(self.delegate, "delegate", self.delegate)
        before = (
            getattr(metrics_backend, "provider_calls", 0),
            getattr(metrics_backend, "cache_hits", 0),
            getattr(metrics_backend, "cost_usd", 0.0),
        )
        started = time.monotonic()
        self.events.write(stage, "started", **fields)
        try:
            value = function(*args)
        except BaseException as exc:
            self.events.write(
                stage,
                "failed",
                duration_seconds=round(time.monotonic() - started, 3),
                error_type=type(exc).__name__,
                reason_code=getattr(exc, "reason_code", None),
                interruption_codes=list(self.interruption_codes),
                provider_calls=getattr(metrics_backend, "provider_calls", 0)
                - before[0],
                cache_hits=getattr(metrics_backend, "cache_hits", 0) - before[1],
                model_cost_usd=round(
                    getattr(metrics_backend, "cost_usd", 0.0) - before[2], 8
                ),
            )
            raise
        quotes = getattr(value, "quotes", value if isinstance(value, tuple) else ())
        passages = getattr(value, "passages", ())
        self.events.write(
            stage,
            "completed",
            duration_seconds=round(time.monotonic() - started, 3),
            quote_ids=[quote.quote_id for quote in quotes],
            complete=getattr(value, "complete", True),
            document_read_outcomes=[
                asdict(item) for item in getattr(value, "outcomes", ())
            ],
            source_bytes=sum(len(p.text.encode()) for p in passages),
            interruption_codes=list(self.interruption_codes),
            provider_calls=getattr(metrics_backend, "provider_calls", 0) - before[0],
            cache_hits=getattr(metrics_backend, "cache_hits", 0) - before[1],
            model_cost_usd=round(
                getattr(metrics_backend, "cost_usd", 0.0) - before[2], 8
            ),
        )
        return value


class _TracedAgent:
    """Record lead, researcher, and finalizer decisions in trajectory order."""

    def __init__(self, delegate: Any, events: _EventLog) -> None:
        self.delegate = delegate
        self.events = events

    def __getattr__(self, name: str) -> Any:
        return getattr(self.delegate, name)

    def _call(
        self, stage: str, function: Any, input_data: dict[str, object], *args: Any
    ) -> Any:
        before = (
            getattr(self.delegate, "provider_calls", 0),
            getattr(self.delegate, "cache_hits", 0),
            getattr(self.delegate, "cost_usd", 0.0),
        )
        started = time.monotonic()
        self.events.write(stage, "started", input=input_data)
        try:
            value = function(*args)
        except BaseException as exc:
            self.events.write(
                stage,
                "failed",
                duration_seconds=round(time.monotonic() - started, 3),
                error_type=type(exc).__name__,
                reason_code=getattr(exc, "reason_code", None),
                interruption_codes=list(
                    getattr(self.delegate, "interruption_codes", ())
                ),
                provider_calls=getattr(self.delegate, "provider_calls", 0) - before[0],
                cache_hits=getattr(self.delegate, "cache_hits", 0) - before[1],
                model_cost_usd=round(
                    getattr(self.delegate, "cost_usd", 0.0) - before[2], 8
                ),
            )
            raise
        self.events.write(
            stage,
            "completed",
            duration_seconds=round(time.monotonic() - started, 3),
            output=asdict(value),
            report_phase="backend_before_controller_acceptance"
            if stage == "researcher"
            else None,
            provider_calls=getattr(self.delegate, "provider_calls", 0) - before[0],
            cache_hits=getattr(self.delegate, "cache_hits", 0) - before[1],
            model_cost_usd=round(
                getattr(self.delegate, "cost_usd", 0.0) - before[2], 8
            ),
        )
        return value

    def decide(self, case, initial, reports, remaining_searches):  # type: ignore[no-untyped-def]
        return self._call(
            "lead",
            self.delegate.decide,
            {
                "initial_summary": initial.summary,
                "initial_quote_ids": [quote.quote_id for quote in initial.quotes],
                "report_ids": [report.assignment_id for report in reports],
                "remaining_searches": remaining_searches,
            },
            case,
            initial,
            reports,
            remaining_searches,
        )

    def research(self, case_identity, assignment, tools):  # type: ignore[no-untyped-def]
        return self._call(
            "researcher",
            self.delegate.research,
            {"assignment": asdict(assignment)},
            case_identity,
            assignment,
            tools,
        )

    def finalize(self, case, initial, reports, stop_reason, lead_decision=None):  # type: ignore[no-untyped-def]
        return self._call(
            "finalizer",
            self.delegate.finalize,
            {
                "stop_reason": stop_reason,
                "report_ids": [report.assignment_id for report in reports],
                "lead_decision": asdict(lead_decision) if lead_decision else None,
            },
            case,
            initial,
            reports,
            stop_reason,
            lead_decision,
        )


def load_private_case(path: Path) -> CaseIdentity:
    """Load the minimal private input contract without accepting extra fields."""

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"qid", "language", "question"}:
        raise ValueError("private case must contain only qid, language, and question")
    if any(not isinstance(raw[key], str) or not raw[key].strip() for key in raw):
        raise ValueError("private case fields must be non-empty strings")
    return CaseIdentity.from_text(
        qid=raw["qid"],
        language=raw["language"],
        question=raw["question"],
    )


def build_serverless_live(
    *,
    case: CaseIdentity,
    cache: LLMResponseCache,
    budget: CostBudget,
    client: ServerlessRetrievalClient,
    events: _EventLog | None = None,
    max_read_documents: int = THIN_CONFIG.retrieval.max_read_documents,
) -> tuple[Any, ServerlessControllerAdapters]:
    """Assemble the only supported live canary retrieval and read boundaries."""

    adapters = ServerlessControllerAdapters(
        client,
        profile=THIN_CONFIG.retrieval.profile,
        result_documents=THIN_CONFIG.retrieval.result_documents,
        result_passages_per_document=(
            THIN_CONFIG.retrieval.result_passages_per_document
        ),
        max_read_documents=max_read_documents,
    )
    search: SearchBackend = adapters.search
    reader_wrapper = adapters.wrap_reader
    provider_call = call_openrouter
    if events is not None:
        search = _TracedSearch(search, events)

        def reader_wrapper(delegate: ReaderBackend) -> ReaderBackend:
            return _TracedReader(adapters.wrap_reader(delegate), events)

        provider_call = _TracedProviderCall(call_openrouter, events)

    live = build_live_controller(
        case=case,
        cache=cache,
        budget=budget,
        search_backend=search,
        reader_wrapper=reader_wrapper,
        max_read_documents=max_read_documents,
        limits=THIN_CONFIG.limits.controller_limits(),
        provider_call=provider_call,
    )
    if events is not None:
        def record_accepted_report(report: ResearchReport) -> None:
            events.write(
                "research_report",
                "accepted",
                assignment_id=report.assignment_id,
                wave_index=report.wave_index,
                quote_count=len(report.quotes),
                report=asdict(report),
            )

        live.controller.report_sink = record_accepted_report
        if hasattr(live.controller.lead, "diagnostic_sink"):
            live.controller.lead.diagnostic_sink = (
                lambda outcome, fields: events.write(
                    "lead_context", outcome, **fields
                )
            )
        live.controller.lead = _TracedAgent(live.controller.lead, events)
        live.controller.researcher = _TracedAgent(live.controller.researcher, events)
        live.controller.finalizer = _TracedAgent(live.controller.finalizer, events)

        def record_reader_diagnostic(payload: dict[str, object]) -> None:
            events.write(
                "reader_generation",
                str(payload["outcome"]),
                **{key: value for key, value in payload.items() if key != "outcome"},
            )

        live.reader.diagnostic_sink = record_reader_diagnostic
    return live, adapters


def run_live(
    *,
    case_path: Path,
    run_dir: Path,
    endpoint_url: str,
    api_key: str,
    max_cost_usd: float,
    max_read_documents: int = THIN_CONFIG.retrieval.max_read_documents,
) -> dict[str, object]:
    """Run one case and persist private evidence plus a sanitized summary."""

    if not 0 < max_cost_usd <= MAX_ALLOWED_COST_USD:
        raise ValueError(
            f"max cost must be positive and at most ${MAX_ALLOWED_COST_USD:g}"
        )
    ArtifactStore.require_ignored_git_location(run_dir.resolve(strict=False))
    if run_dir.exists():
        raise FileExistsError(run_dir)
    case_bytes = case_path.read_bytes()
    case = load_private_case(case_path)
    run_dir.mkdir(parents=True)
    events = _EventLog(run_dir / "events.jsonl")
    _write_json(
        run_dir / "start.json",
        {
            "schema": SCHEMA,
            "case_sha256": _sha256_bytes(case_bytes),
            "question_sha256": case.question_sha256,
            "language": case.language,
            "endpoint_host": endpoint_url.removeprefix("https://").rstrip("/"),
            "deployed_image": DEPLOYED_IMAGE,
            "config_sha256": _sha256_bytes(DEFAULT_THIN_CONFIG_PATH.read_bytes()),
            "budget_usd": max_cost_usd,
        },
    )
    events.write("run", "started")

    budget = CostBudget(max_cost_usd)
    live: Any = None
    try:
        store = ArtifactStore.from_env()
        cache = LLMResponseCache(store, namespace=store.namespace)
        with ServerlessRetrievalClient(
            endpoint_url,
            api_key,
            request_timeout_seconds=THIN_CONFIG.runtime.request_timeout_seconds,
            deadline_seconds=THIN_CONFIG.runtime.request_deadline_seconds,
            max_attempts=THIN_CONFIG.runtime.max_attempts,
        ) as raw_client:
            client = _TracedRetrievalClient(raw_client, events)
            corpus_release = client.wait_until_ready(
                deadline_seconds=STARTUP_DEADLINE_SECONDS
            )
            events.write("endpoint", "ready", corpus_release=corpus_release)
            live, _adapters = build_serverless_live(
                case=case,
                cache=cache,
                budget=budget,
                client=client,
                events=events,
                max_read_documents=max_read_documents,
            )
            run = live.controller.run(case)
            metrics = live.metrics(budget)
            events.write("run", "completed", **metrics)
    except BaseException as exc:
        events.write("run", "failed", error_type=type(exc).__name__)
        metric_function = getattr(live, "metrics", None)
        failure_metrics = (
            metric_function(budget)
            if callable(metric_function)
            else {
                "provider_calls": budget.provider_calls,
                "cost_usd": round(budget.spent_usd, 8),
            }
        )
        _write_json(
            run_dir / "failure.json",
            {"error_type": type(exc).__name__, "metrics": failure_metrics},
        )
        _write_json(run_dir / "trace-summary.json", _summarize_trace(events.path))
        raise

    _write_json(run_dir / "trace-summary.json", _summarize_trace(events.path))
    private = {
        "schema": f"{SCHEMA}-private",
        "qid": case.qid,
        "language": case.language,
        "question": case.question,
        "run": {
            "initial_report": asdict(run.initial_report),
            "reports": [asdict(report) for report in run.reports],
            "answer": asdict(run.answer),
            "stop_reason": run.stop_reason,
            "searches": run.searches,
            "waves": run.waves,
            "reads": run.reads,
            "reader_backend_calls": run.reader_backend_calls,
            "worker_read_invocations": run.worker_read_invocations,
            "read_cache_hits": run.read_cache_hits,
            "lead_stop_basis": run.lead_stop_basis,
            "unresolved_gaps": run.unresolved_gaps,
            "interruption_codes": run.interruption_codes,
        },
        "metrics": metrics,
    }
    _write_json(run_dir / "case.json", private)
    summary: dict[str, object] = {
        "schema": SCHEMA,
        "config_sha256": _sha256_bytes(DEFAULT_THIN_CONFIG_PATH.read_bytes()),
        "retrieval": {
            "backend": "runpod_serverless",
            "endpoint_host": endpoint_url.removeprefix("https://").rstrip("/"),
            "profile": THIN_CONFIG.retrieval.profile,
            "result_documents": THIN_CONFIG.retrieval.result_documents,
            "result_passages_per_document": (
                THIN_CONFIG.retrieval.result_passages_per_document
            ),
            "read_mode": "full_document",
            "max_read_documents": max_read_documents,
        },
        "input": {
            "case_sha256": _sha256_bytes(case_bytes),
            "qid_sha256": _sha256_bytes(case.qid.encode()),
            "question_sha256": case.question_sha256,
            "language": case.language,
        },
        "case": sanitized_run_record(run),
        "metrics": metrics,
        "budget_usd": max_cost_usd,
    }
    _write_json(run_dir / "sanitized-summary.json", summary)
    files = sorted(path for path in run_dir.rglob("*") if path.is_file())
    (run_dir / "SHA256SUMS").write_text(
        "".join(
            f"{_sha256_bytes(path.read_bytes())}  {path.relative_to(run_dir)}\n"
            for path in files
        ),
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--endpoint-url",
        default=os.getenv("MAST_SERVERLESS_ENDPOINT_URL", DEFAULT_ENDPOINT),
    )
    parser.add_argument("--max-cost-usd", type=float, default=MAX_ALLOWED_COST_USD)
    parser.add_argument(
        "--max-read-documents",
        type=int,
        default=THIN_CONFIG.retrieval.max_read_documents,
    )
    args = parser.parse_args()
    api_key = os.getenv("RUNPOD_API_KEY", "")
    if not api_key:
        parser.error("RUNPOD_API_KEY is required")
    summary = run_live(
        case_path=args.case,
        run_dir=args.run_dir,
        endpoint_url=args.endpoint_url,
        api_key=api_key,
        max_cost_usd=args.max_cost_usd,
        max_read_documents=args.max_read_documents,
    )
    print(json.dumps({"case": summary["case"], "metrics": summary["metrics"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
