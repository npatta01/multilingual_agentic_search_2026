"""Budgeted search and isolated document-reading tools.

The retrieval adapter is synchronous because it owns the HTTP client and its
retry/readiness policy.  The Deep Agents tools are asynchronous, so adapter
and reader calls run in worker threads and never block the model event loop.
Each toolset owns the document IDs returned to one researcher; a shared
``BudgetState`` accounts for hard case-wide search and read ceilings.
"""

from __future__ import annotations

import asyncio
import inspect
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, cast


class ToolError(RuntimeError):
    """A categorized researcher tool failure with explicit retry semantics."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code or type(self).__name__
        self.retryable = retryable


@dataclass(slots=True)
class BudgetState:
    """Mutable case-wide search and document-read accounting.

    Pass the same instance to every researcher's ``ResearchToolset``.  The
    lock makes reservations atomic when isolated researchers issue calls
    concurrently.  A reservation is consumed once a call is admitted, even
    if the downstream adapter later reports a transport or validation error.
    """

    max_searches: int
    max_document_reads: int
    searches: int = 0
    document_reads: int = 0
    _lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("max_searches", "max_document_reads"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("searches", "document_reads"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.searches > self.max_searches:
            raise ValueError("searches exceed max_searches")
        if self.document_reads > self.max_document_reads:
            raise ValueError("document_reads exceed max_document_reads")


@dataclass(slots=True)
class ToolUsage:
    """Per-researcher search and document-read counts."""

    searches: int = 0
    document_reads: int = 0


@dataclass(slots=True)
class CaseSearchState:
    """Shared retrieval memory for every researcher in one benchmark case."""

    original_question: str
    first_search_dispatched: bool = False
    search_cache: dict[str, tuple[dict[str, object], ...]] = field(
        default_factory=dict, init=False, repr=False
    )
    read_cache: dict[tuple[str, str], object] = field(
        default_factory=dict, init=False, repr=False
    )
    _lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _positive_text(self.original_question, "original_question")

    def query_for_dispatch(self, query: str) -> str:
        """Return the query the backend must execute.

        The first backend request uses the original source-language question
        unchanged. Later attempts may use focused queries even when that
        initial request failed.
        """

        with self._lock:
            if not self.first_search_dispatched:
                self.first_search_dispatched = True
                return self.original_question
            return query

    @staticmethod
    def _key(text: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

    def cached_search(self, query: str) -> list[dict[str, object]] | None:
        with self._lock:
            cached = self.search_cache.get(self._key(query))
            return [dict(row) for row in cached] if cached is not None else None

    def store_search(
        self, query: str, results: Sequence[Mapping[str, object]]
    ) -> None:
        with self._lock:
            self.search_cache[self._key(query)] = tuple(dict(row) for row in results)

    def cached_read(self, document_id: str, focused_question: str) -> object | None:
        with self._lock:
            return self.read_cache.get((document_id, self._key(focused_question)))

    def store_read(
        self, document_id: str, focused_question: str, result: object
    ) -> None:
        with self._lock:
            self.read_cache[(document_id, self._key(focused_question))] = result


def _positive_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty text")
    return value


def _budget_value(budget: object, name: str) -> int:
    value = getattr(budget, name, None)
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _coerce_global_budget(
    budget: object | None,
    *,
    max_searches: int,
    max_document_reads: int,
) -> BudgetState:
    if budget is None:
        return BudgetState(
            max_searches=max_searches,
            max_document_reads=max_document_reads,
        )
    if isinstance(budget, BudgetState):
        return budget
    return BudgetState(
        max_searches=_budget_value(budget, "max_searches"),
        max_document_reads=_budget_value(budget, "max_document_reads"),
    )


async def _call_in_worker(function: Any, *args: Any) -> Any:
    """Call a synchronous adapter method without blocking the event loop."""

    result = await asyncio.to_thread(function, *args)
    if inspect.isawaitable(result):
        return await result
    return result


async def _finish_started_call(awaitable: Any) -> tuple[Any, bool]:
    """Do not abandon a provider call that has already started on cancellation."""

    task = asyncio.create_task(awaitable)
    cancelled = False
    try:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
                current = asyncio.current_task()
                if current is not None:
                    current.uncancel()
        return task.result(), cancelled
    except BaseException:
        if not task.done():
            task.cancel()
        raise


def _compact_reader_result(result: object) -> object:
    """Return the reader's model-visible compact representation.

    ``IsolatedDocumentReader`` deliberately keeps the complete document
    private and exposes ``model_visible_payload``.  The fallback supports
    small test doubles while removing obvious top-level raw-document fields;
    excerpts nested inside findings remain intact.
    """

    payload_method = getattr(result, "model_visible_payload", None)
    if callable(payload_method):
        return payload_method()
    if not isinstance(result, Mapping):
        return result
    payload = dict(result)
    if "document" in payload:
        payload.pop("document")
    if "text" in payload and ("docid" in payload or "document_id" in payload):
        payload.pop("text")
    return payload


class ResearchToolset:
    """Search and privately read documents for one isolated researcher.

    ``global_budget`` may be a shared :class:`BudgetState` or a compatible
    configuration object exposing ``max_searches`` and ``max_document_reads``.
    ``researcher_budget`` is accepted as the corresponding local configuration
    object.  Passing a shared ``BudgetState`` is the recommended way to make
    hard ceilings span parallel isolated researchers.
    """

    def __init__(
        self,
        backend: Any,
        reader: Any,
        original_question: str,
        *,
        max_searches: int | None = None,
        max_document_reads: int | None = None,
        researcher_budget: object | None = None,
        local_budget: object | None = None,
        global_budget: object | None = None,
        budget: object | None = None,
        case_search_state: CaseSearchState | None = None,
        event_sink: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        self.backend = backend
        self.reader = reader
        self.original_question = _positive_text(original_question, "original_question")
        self._case_search_state = case_search_state or CaseSearchState(
            self.original_question
        )
        self._event_sink = event_sink
        if self._case_search_state.original_question != self.original_question:
            raise ValueError("case search state has a different original question")
        if global_budget is not None and budget is not None:
            raise ValueError("pass only one of global_budget or budget")
        if researcher_budget is not None and local_budget is not None:
            raise ValueError("pass only one of researcher_budget or local_budget")
        configured_local_budget = (
            researcher_budget if researcher_budget is not None else local_budget
        )
        if configured_local_budget is not None:
            configured_searches = _budget_value(configured_local_budget, "max_searches")
            configured_reads = _budget_value(
                configured_local_budget, "max_document_reads"
            )
            if max_searches is not None and max_searches != configured_searches:
                raise ValueError("max_searches disagrees with researcher_budget")
            if (
                max_document_reads is not None
                and max_document_reads != configured_reads
            ):
                raise ValueError("max_document_reads disagrees with researcher_budget")
            max_searches = configured_searches
            max_document_reads = configured_reads
        local_searches = 12 if max_searches is None else max_searches
        local_reads = 30 if max_document_reads is None else max_document_reads
        for name, value in (
            ("max_searches", local_searches),
            ("max_document_reads", local_reads),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        self.max_searches = local_searches
        self.max_document_reads = local_reads
        self._global_budget = _coerce_global_budget(
            global_budget if global_budget is not None else budget,
            max_searches=local_searches,
            max_document_reads=local_reads,
        )
        self.usage = ToolUsage()
        self._usage_lock = Lock()
        self._authorized_document_ids: set[str] = set()
        self._successfully_read_document_ids: set[str] = set()
        self._pending_document_ids: set[str] = set()
        self._failed_pending_document_ids: set[str] = set()
        self._attempted_queries: list[str] = []
        self._attempted_documents: list[str] = []
        self._observed_findings: list[dict[str, object]] = []
        self._read_required = False

    async def search(self, query: str) -> list[dict[str, object]]:
        """Run one search and authorize every returned document ID for reads."""

        if not isinstance(query, str) or not query.strip():
            raise ToolError(
                "search query must be non-empty text",
                code="invalid_argument",
                retryable=True,
            )
        if self._read_required:
            terminal = self._read_budget_exhausted() or (
                bool(self._pending_document_ids)
                and self._pending_document_ids <= self._failed_pending_document_ids
            )
            if self._event_sink is not None:
                self._event_sink(
                    "search_blocked",
                    {"query": query, "code": "document_read_required"},
                )
            raise ToolError(
                (
                    "document reads are exhausted; finish with a partial report"
                    if terminal
                    else (
                        "read at least one promising returned document or dismiss "
                        "the result set before searching again"
                    )
                ),
                code="document_read_required",
                retryable=not terminal,
            )
        requested_query = query
        query = self._case_search_state.query_for_dispatch(query)

        self._attempted_queries.append(query)
        cached = self._case_search_state.cached_search(query)
        if cached is not None:
            self._authorize(cached)
            self._set_pending(cached)
            if self._event_sink is not None:
                self._event_sink(
                    "search_cache_hit",
                    {
                        "query": query,
                        "requested_query": requested_query,
                        "document_ids": [row.get("docid") for row in cached],
                    },
                )
            return cached

        self._reserve("search")
        try:
            raw_results = await _call_in_worker(self.backend.search, query)
            results = self._validate_search_results(raw_results)
        except ToolError:
            raise
        except Exception as exc:
            category = getattr(exc, "code", type(exc).__name__)
            if self._event_sink is not None:
                self._event_sink(
                    "search_failure",
                    {"query": query, "error_category": str(category)},
                )
            raise ToolError(
                f"search failed: {category}",
                code=str(category),
                retryable=bool(getattr(exc, "retryable", False)),
            ) from exc

        self._authorize(results)
        self._set_pending(results)
        self._case_search_state.store_search(query, results)
        if self._event_sink is not None:
            self._event_sink(
                "search_result",
                {
                    "query": query,
                    "requested_query": requested_query,
                    "document_ids": [row.get("docid") for row in results],
                },
            )
        return results

    async def read_document(self, document_id: str, focused_question: str) -> object:
        """Return compact findings for an ID returned by this researcher."""

        if not isinstance(document_id, str) or not document_id.strip():
            raise ToolError(
                "document_id must be non-empty text",
                code="invalid_argument",
                retryable=True,
            )
        if document_id not in self._authorized_document_ids:
            raise ToolError(
                "document was not returned by search",
                code="invalid_argument",
                retryable=True,
            )
        if not isinstance(focused_question, str) or not focused_question.strip():
            raise ToolError(
                "focused_question must be non-empty text",
                code="invalid_argument",
                retryable=True,
            )

        self._attempted_documents.append(document_id)
        cached = self._case_search_state.cached_read(document_id, focused_question)
        if cached is not None:
            self._remember_findings(document_id, cached)
            if self._read_succeeded(cached):
                self._successfully_read_document_ids.add(document_id)
            if (
                document_id in self._pending_document_ids
                and self._read_succeeded(cached)
            ):
                self._read_required = False
            if self._event_sink is not None:
                self._event_sink(
                    "document_read_cache_hit",
                    {
                        "document_id": document_id,
                        "focused_question": focused_question,
                    },
                )
            return cached

        self._reserve("document read")
        try:
            async_read = getattr(self.reader, "read_async", None)
            pending_read = (
                async_read(document_id, focused_question)
                if callable(async_read)
                else _call_in_worker(self.reader.read, document_id, focused_question)
            )
            result, cancelled = await _finish_started_call(pending_read)
            payload = _compact_reader_result(result)
            succeeded = self._read_succeeded(payload)
            if not succeeded and document_id in self._pending_document_ids:
                self._failed_pending_document_ids.add(document_id)
            if succeeded:
                self._successfully_read_document_ids.add(document_id)
            if document_id in self._pending_document_ids and succeeded:
                self._read_required = False
            if self._read_cacheable(payload):
                self._case_search_state.store_read(
                    document_id, focused_question, payload
                )
            if succeeded:
                self._remember_findings(document_id, payload)
            if self._event_sink is not None:
                self._event_sink(
                    "document_read",
                    {
                        "document_id": document_id,
                        "focused_question": focused_question,
                        "result": payload,
                    },
                )
            if cancelled:
                raise asyncio.CancelledError
            return payload
        except ToolError:
            if document_id in self._pending_document_ids:
                self._failed_pending_document_ids.add(document_id)
            raise
        except Exception as exc:
            if document_id in self._pending_document_ids:
                self._failed_pending_document_ids.add(document_id)
            category = getattr(exc, "code", type(exc).__name__)
            if self._event_sink is not None:
                self._event_sink(
                    "document_read_failure",
                    {"document_id": document_id, "error_category": str(category)},
                )
            raise ToolError(
                f"document read failed: {category}",
                code=str(category),
                retryable=bool(getattr(exc, "retryable", False)),
            ) from exc

    async def dismiss_search_results(self, reason: str) -> dict[str, object]:
        """Dismiss an irrelevant result set so the researcher can search again."""

        if not isinstance(reason, str) or not reason.strip():
            raise ToolError(
                "dismissal reason must be non-empty text",
                code="invalid_argument",
                retryable=True,
            )
        if not self._read_required:
            raise ToolError(
                "there is no unread search result set to dismiss",
                code="invalid_argument",
                retryable=True,
            )
        self._read_required = False
        if self._event_sink is not None:
            self._event_sink(
                "search_results_dismissed",
                {"reason": reason.strip()},
            )
        return {"ok": True, "dismissed": True, "reason": reason.strip()}

    def fallback_report(self, objective: str) -> dict[str, object]:
        """Build a typed partial handoff from host-observed tool activity."""

        return {
            "objective": objective,
            "findings": list(self._observed_findings),
            "attempted_queries": list(dict.fromkeys(self._attempted_queries)),
            "attempted_documents": list(dict.fromkeys(self._attempted_documents)),
            "remaining_gaps": [
                "The focused researcher ended without a valid structured report; "
                "this host-derived partial report preserves its executed work."
            ],
            "proposed_answer": None,
            "partial": True,
        }

    def _authorize(self, results: Sequence[Mapping[str, object]]) -> None:
        for row in results:
            document_id = row.get("docid")
            if isinstance(document_id, str) and document_id.strip():
                self._authorized_document_ids.add(document_id)

    def _set_pending(self, results: Sequence[Mapping[str, object]]) -> None:
        self._pending_document_ids = (
            self._document_ids(results) - self._successfully_read_document_ids
        )
        self._failed_pending_document_ids.clear()
        self._read_required = bool(self._pending_document_ids)

    @staticmethod
    def _document_ids(results: Sequence[Mapping[str, object]]) -> set[str]:
        return {
            document_id
            for row in results
            if isinstance((document_id := row.get("docid")), str)
            and document_id.strip()
        }

    @staticmethod
    def _read_succeeded(payload: object) -> bool:
        if not isinstance(payload, Mapping):
            return True
        return payload.get("status") != "failed"

    @staticmethod
    def _read_cacheable(payload: object) -> bool:
        if not isinstance(payload, Mapping) or "status" not in payload:
            return True
        return payload.get("status") in {"complete", "no_relevant_evidence"}

    def _read_budget_exhausted(self) -> bool:
        with self._usage_lock:
            local_exhausted = self.usage.document_reads >= self.max_document_reads
            with self._global_budget._lock:
                global_exhausted = (
                    self._global_budget.document_reads
                    >= self._global_budget.max_document_reads
                )
        return local_exhausted or global_exhausted

    def _remember_findings(self, document_id: str, payload: object) -> None:
        if not isinstance(payload, Mapping):
            return
        raw_findings = payload.get("findings")
        if not isinstance(raw_findings, Sequence) or isinstance(
            raw_findings, (str, bytes, bytearray)
        ):
            return
        for raw in raw_findings:
            if not isinstance(raw, Mapping):
                continue
            statement = raw.get("statement")
            if not isinstance(statement, str) or not statement.strip():
                continue
            excerpts: list[str] = []
            raw_excerpts = raw.get("excerpts")
            if isinstance(raw_excerpts, Sequence) and not isinstance(
                raw_excerpts, (str, bytes, bytearray)
            ):
                for excerpt in raw_excerpts:
                    text = excerpt.get("text") if isinstance(excerpt, Mapping) else None
                    if isinstance(text, str) and text.strip():
                        excerpts.append(text)
            uncertainty = raw.get("uncertainty")
            self._observed_findings.append(
                {
                    "statement": statement,
                    "document_ids": [document_id],
                    "excerpts": excerpts,
                    "inference": None,
                    "uncertainty": (
                        uncertainty if isinstance(uncertainty, str) else None
                    ),
                }
            )

    def _validate_search_results(self, raw_results: object) -> list[dict[str, object]]:
        if not isinstance(raw_results, Sequence) or isinstance(
            raw_results, (str, bytes, bytearray)
        ):
            raise ToolError("search returned an invalid result set")
        results: list[dict[str, object]] = []
        for row in raw_results:
            if not isinstance(row, Mapping):
                raise ToolError("search returned an invalid result row")
            results.append(cast(dict[str, object], dict(row)))
        return results

    def _reserve(self, operation: str) -> None:
        if operation == "search":
            local_limit = self.max_searches
            global_name = "searches"
            global_limit = self._global_budget.max_searches
        else:
            local_limit = self.max_document_reads
            global_name = "document_reads"
            global_limit = self._global_budget.max_document_reads
        with self._usage_lock:
            local_count = getattr(self.usage, global_name)
            if local_count >= local_limit:
                if self._event_sink is not None:
                    self._event_sink(
                        "budget_blocked",
                        {"operation": operation, "scope": "researcher"},
                    )
                raise ToolError(f"{operation} budget exhausted for researcher")
            with self._global_budget._lock:
                global_count = getattr(self._global_budget, global_name)
                if global_count >= global_limit:
                    if self._event_sink is not None:
                        self._event_sink(
                            "budget_blocked",
                            {"operation": operation, "scope": "case"},
                        )
                    raise ToolError(f"global {operation} budget exhausted")
                setattr(self.usage, global_name, local_count + 1)
                setattr(self._global_budget, global_name, global_count + 1)



__all__ = [
    "BudgetState",
    "CaseSearchState",
    "ResearchToolset",
    "ToolError",
    "ToolUsage",
]
