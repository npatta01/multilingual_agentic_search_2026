"""Sanitized, ordered trajectory records for deep-research experiments."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


@dataclass(frozen=True, slots=True)
class TraceEvent:
    sequence: int
    elapsed_seconds: float
    kind: str
    role: str | None
    run_id: str | None = None
    parent_run_id: str | None = None
    latency_seconds: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached_input_tokens: int = 0
    reported_cost_usd: float | None = None
    error_type: str | None = None
    details: dict[str, Any] | None = None


def _integer(value: Any) -> int:
    return value if type(value) is int and value >= 0 else 0


def _identifier(value: Any) -> str | None:
    return str(value) if isinstance(value, UUID) else None


class TrajectoryRecorder(BaseCallbackHandler):
    """Collect timings, usage, and private research events without raw documents."""

    raise_error = True

    def __init__(
        self,
        *,
        max_model_calls: int | None = None,
        reserve_finalizer_calls: int = 0,
        max_model_cost_usd: float | None = None,
        reserve_finalizer_cost_usd: float = 0.0,
        live_event_path: Path | None = None,
    ) -> None:
        super().__init__()
        self._origin = time.monotonic()
        self._lock = threading.Lock()
        self._events: list[TraceEvent] = []
        self._started: dict[UUID, float] = {}
        self._roles: dict[UUID, str | None] = {}
        self._sources: dict[UUID, str | None] = {}
        self._max_model_calls = max_model_calls
        self._reserve_finalizer_calls = reserve_finalizer_calls
        self._max_model_cost_usd = max_model_cost_usd
        self._reserve_finalizer_cost_usd = reserve_finalizer_cost_usd
        self._model_calls = 0
        self._reported_cost_usd = 0.0
        self._live_event_path = live_event_path
        if live_event_path is not None:
            live_event_path.parent.mkdir(parents=True, exist_ok=True)
            live_event_path.write_text("", encoding="utf-8")

    @property
    def events(self) -> tuple[TraceEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def _append(
        self,
        kind: str,
        *,
        run_id: UUID | None = None,
        parent_run_id: UUID | None = None,
        finish_run: bool = False,
        **data: Any,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            started = (
                self._started.pop(run_id, None)
                if finish_run and run_id is not None
                else None
            )
            event = TraceEvent(
                sequence=len(self._events) + 1,
                elapsed_seconds=round(now - self._origin, 6),
                kind=kind,
                run_id=_identifier(run_id),
                parent_run_id=_identifier(parent_run_id),
                latency_seconds=(round(now - started, 6) if started else None),
                **data,
            )
            self._events.append(event)
            if self._live_event_path is not None:
                with self._live_event_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")

    def record(
        self,
        kind: str,
        *,
        role: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Append sanitized non-payload metadata from retrieval or budgets."""

        self._append(kind, role=role, details=details)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        del messages
        metadata = kwargs.get("metadata", {})
        role = metadata.get("lc_agent_name")
        source = metadata.get("lc_source")
        parent_run_id = kwargs.get("parent_run_id")
        role = str(role) if role else None
        with self._lock:
            finalizer = role == "finalizer"
            if self._max_model_calls is not None:
                research_call_limit = max(
                    0, self._max_model_calls - self._reserve_finalizer_calls
                )
                call_limit = (
                    self._max_model_calls if finalizer else research_call_limit
                )
                if self._model_calls >= call_limit:
                    raise RuntimeError("case model-call budget exhausted")
            if self._max_model_cost_usd is not None:
                research_cost_limit = max(
                    0.0,
                    self._max_model_cost_usd
                    - self._reserve_finalizer_cost_usd,
                )
                cost_limit = (
                    self._max_model_cost_usd if finalizer else research_cost_limit
                )
                if self._reported_cost_usd >= cost_limit:
                    raise RuntimeError("case model-cost budget exhausted")
            self._model_calls += 1
            self._started[run_id] = time.monotonic()
            self._roles[run_id] = role
            self._sources[run_id] = str(source) if source else None
        self._append(
            "model_start",
            run_id=run_id,
            parent_run_id=parent_run_id,
            role=role,
            details={"source": str(source)} if source else None,
        )

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        role = kwargs.get("metadata", {}).get("lc_agent_name")
        parent_run_id = kwargs.get("parent_run_id")
        with self._lock:
            stored_role = self._roles.pop(run_id, None)
            source = self._sources.pop(run_id, None)
        role = str(role) if role else stored_role
        usage: dict[str, Any] = {}
        output = response.llm_output or {}
        raw_usage = output.get("token_usage") or output.get("usage")
        if isinstance(raw_usage, dict):
            usage = raw_usage
        details = usage.get("prompt_tokens_details")
        if not isinstance(details, dict):
            details = usage.get("input_token_details")
        if not isinstance(details, dict):
            details = {}
        completion_details = usage.get("completion_tokens_details")
        if not isinstance(completion_details, dict):
            completion_details = usage.get("output_token_details")
        if not isinstance(completion_details, dict):
            completion_details = {}
        cost = usage.get("cost")
        reported_cost = (
            float(cost)
            if isinstance(cost, (int, float)) and not isinstance(cost, bool)
            else None
        )
        if reported_cost is not None:
            with self._lock:
                self._reported_cost_usd += reported_cost
        finish_reason = None
        tool_calls: list[dict[str, Any]] = []
        invalid_tool_calls: list[dict[str, Any]] = []
        for generation_group in response.generations:
            for generation in generation_group:
                message = getattr(generation, "message", None)
                metadata = getattr(message, "response_metadata", {})
                calls = getattr(message, "tool_calls", [])
                if isinstance(calls, list):
                    tool_calls.extend(
                        dict(call) for call in calls if isinstance(call, dict)
                    )
                invalid_calls = getattr(message, "invalid_tool_calls", [])
                if isinstance(invalid_calls, list):
                    invalid_tool_calls.extend(
                        dict(call) for call in invalid_calls if isinstance(call, dict)
                    )
                if isinstance(metadata, dict) and metadata.get("finish_reason"):
                    finish_reason = str(metadata["finish_reason"])
                    break
            if finish_reason is not None:
                break
        self._append(
            "model_end",
            run_id=run_id,
            parent_run_id=parent_run_id,
            finish_run=True,
            role=role,
            input_tokens=_integer(
                usage.get("prompt_tokens", usage.get("input_tokens"))
            ),
            output_tokens=_integer(
                usage.get("completion_tokens", usage.get("output_tokens"))
            ),
            reasoning_tokens=_integer(completion_details.get("reasoning_tokens")),
            cached_input_tokens=_integer(
                details.get("cached_tokens", details.get("cache_read"))
            ),
            reported_cost_usd=reported_cost,
            details={
                "finish_reason": finish_reason,
                "cost_reported": reported_cost is not None,
                "tool_calls": tool_calls,
                "invalid_tool_calls": invalid_tool_calls,
                "source": source,
            },
        )

    def on_llm_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        role = kwargs.get("metadata", {}).get("lc_agent_name")
        parent_run_id = kwargs.get("parent_run_id")
        with self._lock:
            stored_role = self._roles.pop(run_id, None)
            source = self._sources.pop(run_id, None)
        role = str(role) if role else stored_role
        self._append(
            "model_error",
            run_id=run_id,
            parent_run_id=parent_run_id,
            finish_run=True,
            role=role,
            error_type=type(error).__name__,
            details={"source": source},
        )

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        del inputs
        metadata = kwargs.get("metadata", {})
        role = metadata.get("lc_agent_name") if isinstance(metadata, dict) else None
        source = metadata.get("lc_source") if isinstance(metadata, dict) else None
        if not role and isinstance(serialized, dict):
            role = serialized.get("name")
        role = str(role) if role else None
        parent_run_id = kwargs.get("parent_run_id")
        with self._lock:
            self._started[run_id] = time.monotonic()
            self._roles[run_id] = role
            self._sources[run_id] = str(source) if source else None
        self._append(
            "chain_start",
            run_id=run_id,
            parent_run_id=parent_run_id,
            role=role,
            details={"source": str(source)} if source else None,
        )

    def on_chain_end(
        self, outputs: dict[str, Any], *, run_id: UUID, **kwargs: Any
    ) -> None:
        del outputs
        parent_run_id = kwargs.get("parent_run_id")
        with self._lock:
            role = self._roles.pop(run_id, None)
            source = self._sources.pop(run_id, None)
        self._append(
            "chain_end",
            run_id=run_id,
            parent_run_id=parent_run_id,
            finish_run=True,
            role=role,
            details={"source": source},
        )

    def on_chain_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        parent_run_id = kwargs.get("parent_run_id")
        with self._lock:
            role = self._roles.pop(run_id, None)
            source = self._sources.pop(run_id, None)
        self._append(
            "chain_error",
            run_id=run_id,
            parent_run_id=parent_run_id,
            finish_run=True,
            role=role,
            error_type=type(error).__name__,
            details={"source": source},
        )

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        name = serialized.get("name")
        parent_run_id = kwargs.get("parent_run_id")
        with self._lock:
            self._started[run_id] = time.monotonic()
            self._roles[run_id] = str(name) if name else None
        self._append(
            "tool_start",
            run_id=run_id,
            parent_run_id=parent_run_id,
            role=str(name) if name else None,
            details={"input": input_str},
        )

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        del output
        parent_run_id = kwargs.get("parent_run_id")
        with self._lock:
            role = self._roles.pop(run_id, None)
        self._append(
            "tool_end",
            run_id=run_id,
            parent_run_id=parent_run_id,
            finish_run=True,
            role=role,
        )

    def on_tool_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        parent_run_id = kwargs.get("parent_run_id")
        with self._lock:
            role = self._roles.pop(run_id, None)
        self._append(
            "tool_error",
            run_id=run_id,
            parent_run_id=parent_run_id,
            finish_run=True,
            role=role,
            error_type=type(error).__name__,
        )

    def write(self, path: Path, *, metadata: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "mast-deep-research-trace-v2",
            "metadata": metadata,
            "events": [asdict(event) for event in self.events],
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


__all__ = ["TraceEvent", "TrajectoryRecorder"]
