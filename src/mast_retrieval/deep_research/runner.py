"""Canonical one-case runner and one-way tool-free finalization."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, ConfigDict, Field

from mast_retrieval.deep_research.config import DeepResearchConfig
from mast_retrieval.deep_research.harness import (
    FocusedResearchReport,
    LeadResearchPacket,
    ResearcherConclusion,
    ResearchFinding,
    Toolset,
    build_research_graph,
)
from mast_retrieval.deep_research.provider import ainvoke_with_provider_retry
from mast_retrieval.deep_research.trace import TrajectoryRecorder


class FinalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    exact_answer: str
    explanation: str
    cited_document_ids: list[str] = Field(default_factory=list)
    answer_language: Literal["en"]
    support_status: Literal["supported", "best_effort_hypothesis"]


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    case_id: str
    question: str


@dataclass(frozen=True, slots=True)
class CaseRunResult:
    case_id: str
    answer: FinalAnswer
    lead_packet: LeadResearchPacket
    finalizer_fallback_used: bool
    terminal_reason: str
    trace_path: Path | None


@dataclass(frozen=True, slots=True)
class Runtime:
    config: DeepResearchConfig
    lead_model: BaseChatModel
    researcher_model: BaseChatModel
    finalizer_model: BaseChatModel
    lead_prompt: str
    researcher_prompt: str
    finalizer_prompt: str
    toolset_factory: Callable[[TrajectoryRecorder], Toolset]
    artifact_directory: Path | None = None
    git_revision: str | None = None
    reader_select_prompt: str = ""
    reader_write_prompt: str = ""


def _run_identity(
    *,
    config_json: str,
    prompts: dict[str, str],
    git_revision: str | None,
) -> dict[str, object]:
    """Return stable identities for every local input that affects a run."""

    def digest(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    return {
        "git_revision": git_revision,
        "config_sha256": digest(config_json),
        "prompt_sha256": {
            name: digest(prompt) for name, prompt in sorted(prompts.items())
        },
    }


def _result_message(result: dict[str, Any]) -> AIMessage | None:
    messages = result.get("messages", [])
    if isinstance(messages, list) and messages:
        message = messages[-1]
        if (
            isinstance(message, AIMessage)
            and not message.tool_calls
            and not message.invalid_tool_calls
            and message.response_metadata.get("finish_reason") != "tool_calls"
            and message.text.strip()
        ):
            text = message.text.strip()
            if not text.startswith("Model call limits exceeded:"):
                return message
    return None


def _result_text(result: dict[str, Any]) -> str:
    message = _result_message(result)
    if message is None:
        return ""
    if message.response_metadata.get("finish_reason") in {"length", "content_filter"}:
        return ""
    return message.text.strip()


def _result_context(result: dict[str, Any]) -> str:
    message = _result_message(result)
    return message.text.strip() if message is not None else ""


def _result_brief(result: dict[str, Any]) -> str | None:
    files = result.get("files", {})
    raw = files.get("/research/brief.md") if isinstance(files, dict) else None
    content = (
        raw.get("content") if isinstance(raw, dict) else getattr(raw, "content", None)
    )
    return content.strip() if isinstance(content, str) and content.strip() else None


def _fallback_packet(
    *,
    lead_text: str,
    lead_complete: bool,
    brief: str | None,
    reports: list[FocusedResearchReport],
) -> LeadResearchPacket:
    findings: list[ResearchFinding] = []
    open_needs: list[str] = []
    attempted: list[str] = []
    conclusions: list[ResearcherConclusion] = []
    proposed = _exact_answer_line(lead_text) if lead_complete else ""
    seen: set[str] = set()
    for report in reports:
        if report.proposed_answer:
            conclusions.append(
                ResearcherConclusion(
                    objective=report.objective,
                    conclusion=report.proposed_answer,
                    partial=report.partial,
                )
            )
        open_needs.extend(report.remaining_gaps)
        attempted.extend(report.attempted_queries)
        for finding in report.findings:
            key = finding.model_dump_json()
            if key not in seen:
                seen.add(key)
                findings.append(finding)
    return LeadResearchPacket(
        proposed_answer=proposed or "Unable to determine from the available research.",
        lead_conclusion=lead_text or None,
        research_brief=brief,
        findings=findings,
        researcher_conclusions=conclusions,
        open_needs=list(dict.fromkeys(open_needs)),
        uncertainty=(
            "This packet was rebuilt deterministically from validated "
            "focused-researcher reports."
        ),
        attempted_paths=list(dict.fromkeys(attempted)),
    )


def _exact_answer_line(text: str) -> str:
    for line in text.splitlines():
        label, separator, value = line.partition(":")
        if separator and label.strip().casefold() == "answer":
            return value.strip()
    return ""


def _build_lead_packet(
    lead_result: dict[str, Any],
    reports: list[FocusedResearchReport],
) -> LeadResearchPacket:
    lead_text = _result_context(lead_result)
    brief = _result_brief(lead_result)
    return _fallback_packet(
        lead_text=lead_text,
        lead_complete=bool(_result_text(lead_result)),
        brief=brief,
        reports=reports,
    )


async def _finalize(
    *,
    question: str,
    packet: LeadResearchPacket,
    model: BaseChatModel,
    prompt: str,
    callbacks: list[BaseCallbackHandler],
) -> tuple[FinalAnswer, bool]:
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(
            content=(
                f"Original question:\n{question}\n\nLead research packet:\n"
                f"{packet.model_dump_json()}"
            )
        ),
    ]
    allowed_documents = {
        document_id
        for finding in packet.findings
        for document_id in finding.document_ids
    }
    try:
        finalizer = model.with_structured_output(FinalAnswer)
        invoke_config: RunnableConfig = {
            "callbacks": callbacks,
            "metadata": {"lc_agent_name": "finalizer"},
        }
        output = await ainvoke_with_provider_retry(
            lambda: finalizer.ainvoke(messages, config=invoke_config)
        )
        answer = FinalAnswer.model_validate(output)
        valid_citations = (
            [
                document_id
                for document_id in answer.cited_document_ids
                if document_id in allowed_documents
            ]
            if answer.support_status == "supported"
            else []
        )
        if answer.exact_answer.strip() and answer.explanation.strip():
            validated = answer.model_copy(
                update={"cited_document_ids": valid_citations}
            )
            return validated, False
    except Exception as exc:
        for callback in callbacks:
            record = getattr(callback, "record", None)
            if callable(record):
                record(
                    "finalizer_validation_failure",
                    role="finalizer",
                    details={"error_type": type(exc).__name__},
                )
    fallback = (
        packet.proposed_answer.strip() or "Unable to determine from the evidence."
    )
    for callback in callbacks:
        record = getattr(callback, "record", None)
        if callable(record):
            record(
                "finalizer_fallback",
                role="finalizer",
                details={"reason": "invalid_or_failed_structured_output"},
            )
    return (
        FinalAnswer(
            exact_answer=fallback,
            explanation=(
                "The finalizer did not return valid structured output; this is the "
                "lead researcher’s best-supported answer."
            ),
            # The host cannot know which findings support a prose fallback.
            # Never turn every document read into an implied citation.
            cited_document_ids=[],
            answer_language="en",
            support_status="best_effort_hypothesis",
        ),
        True,
    )


async def _recovery_packet(
    graph: Any,
    graph_config: RunnableConfig,
    error: Exception,
    reports: list[FocusedResearchReport],
) -> LeadResearchPacket:
    brief: str | None = None
    proposed = ""
    lead_complete = False
    try:
        state = await graph.aget_state(graph_config)
        values = state.values if isinstance(state.values, dict) else {}
        files = values.get("files", {})
        raw_brief = files.get("/research/brief.md") if isinstance(files, dict) else None
        candidate_brief = (
            raw_brief.get("content")
            if isinstance(raw_brief, dict)
            else getattr(raw_brief, "content", None)
        )
        if isinstance(candidate_brief, str) and candidate_brief.strip():
            brief = candidate_brief.strip()
        proposed = _result_context(values) or proposed
        lead_complete = bool(_result_text(values))
    except Exception:
        pass
    packet = _fallback_packet(
        lead_text=proposed,
        lead_complete=lead_complete,
        brief=brief,
        reports=reports,
    )
    return packet.model_copy(
        update={
            "open_needs": [
                *packet.open_needs,
                f"research stopped after {type(error).__name__}",
            ]
        }
    )


def _terminal_reason(error: Exception) -> str:
    """Classify incomplete research without depending on one provider type."""

    message = str(error).casefold()
    if isinstance(error, ModelCallLimitExceededError):
        return "budget_exhausted:calls"
    if "model-call budget" in message or "model call limits exceeded" in message:
        return "budget_exhausted:calls"
    if "model-cost budget" in message:
        return "budget_exhausted:cost"
    if "recursion limit" in message:
        return "task_limit"
    return f"research_failure:{type(error).__name__}"


def _completed_research_reason(result: dict[str, Any]) -> str:
    """Classify a normal graph return from structured message metadata."""

    messages = result.get("messages", [])
    last = messages[-1] if isinstance(messages, list) and messages else None
    if isinstance(last, AIMessage):
        if last.invalid_tool_calls:
            return "incomplete:lead_invalid_tool_calls"
        finish_reason = last.response_metadata.get("finish_reason")
        if finish_reason == "tool_calls" and not last.tool_calls:
            return "incomplete:lead_missing_tool_calls"
        if finish_reason in {"length", "content_filter"}:
            return f"incomplete:lead_{finish_reason}"
    if _result_text(result):
        return "completed"
    return "incomplete:lead_no_terminal_message"


async def run_case(case: BenchmarkCase, runtime: Runtime) -> CaseRunResult:
    """Run research and finalization with one persistent thread for one case."""

    if not case.case_id.strip() or not case.question.strip():
        raise ValueError("case ID and question must be non-empty")
    budget = runtime.config.global_budget
    live_event_path = None
    if runtime.config.tracing.enabled and runtime.artifact_directory is not None:
        live_event_path = (
            runtime.artifact_directory / case.case_id / "trajectory.events.jsonl"
        )
    recorder = TrajectoryRecorder(
        max_model_calls=budget.max_model_calls,
        reserve_finalizer_calls=budget.reserve_finalizer_calls,
        max_model_cost_usd=budget.max_model_cost_usd,
        reserve_finalizer_cost_usd=budget.reserve_finalizer_cost_usd,
        live_event_path=live_event_path,
    )
    reports: list[FocusedResearchReport] = []

    def record_research_event(kind: str, details: dict[str, object]) -> None:
        recorder.record(kind, role="focused-researcher", details=details)
        if kind == "researcher_report":
            try:
                reports.append(FocusedResearchReport.model_validate(details))
            except ValueError:
                recorder.record(
                    "researcher_report_rejected",
                    role="focused-researcher",
                    details={"error_type": "ValidationError"},
                )

    graph = build_research_graph(
        original_question=case.question,
        config=runtime.config,
        lead_model=runtime.lead_model,
        researcher_model=runtime.researcher_model,
        lead_prompt=runtime.lead_prompt,
        researcher_prompt=runtime.researcher_prompt,
        toolset_factory=lambda: runtime.toolset_factory(recorder),
        checkpointer=InMemorySaver(),
        event_sink=record_research_event,
    )
    graph_config: RunnableConfig = {
        "configurable": {"thread_id": case.case_id},
        "callbacks": [recorder],
        "metadata": {"lc_agent_name": "research-lead"},
        "recursion_limit": (
            runtime.config.global_budget.max_researcher_assignments * 24 + 4
        ),
    }
    terminal_reason = "completed"
    try:
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content=case.question)]},
            config=graph_config,
        )
        terminal_reason = _completed_research_reason(result)
        messages = result.get("messages", [])
        last = messages[-1] if isinstance(messages, list) and messages else None
        recorder.record(
            "graph_return",
            role="research-lead",
            details={
                "last_message_type": type(last).__name__ if last is not None else None,
                "finish_reason": (
                    last.response_metadata.get("finish_reason")
                    if isinstance(last, AIMessage)
                    else None
                ),
                "tool_calls": (
                    last.tool_calls if isinstance(last, AIMessage) else []
                ),
                "invalid_tool_calls": (
                    last.invalid_tool_calls if isinstance(last, AIMessage) else []
                ),
            },
        )
        packet = _build_lead_packet(result, reports)
    except Exception as exc:
        terminal_reason = _terminal_reason(exc)
        recorder.record(
            "research_failure",
            role="research-lead",
            details={"error_type": type(exc).__name__},
        )
        packet = await _recovery_packet(graph, graph_config, exc, reports)
    recorder.record("lead_packet", role="research-lead", details=packet.model_dump())
    answer, fallback_used = await _finalize(
        question=case.question,
        packet=packet,
        model=runtime.finalizer_model,
        prompt=runtime.finalizer_prompt,
        callbacks=[recorder],
    )
    recorder.record("final_answer", role="finalizer", details=answer.model_dump())
    recorder.record(
        "terminal",
        details={
            "finalizer_fallback_used": fallback_used,
            "terminal_reason": terminal_reason,
        },
    )
    trace_path = None
    if runtime.config.tracing.enabled and runtime.artifact_directory is not None:
        trace_path = runtime.artifact_directory / case.case_id / "trajectory.json"
        recorder.write(
            trace_path,
            metadata={
                "case_id": case.case_id,
                "models": {
                    "lead": runtime.config.models.lead.model,
                    "researcher": runtime.config.models.researcher.model,
                    "finalizer": runtime.config.models.finalizer.model,
                },
                "config": json.loads(runtime.config.model_dump_json(by_alias=True)),
                "run_identity": _run_identity(
                    config_json=runtime.config.model_dump_json(by_alias=True),
                    prompts={
                        "lead": runtime.lead_prompt,
                        "researcher": runtime.researcher_prompt,
                        "reader_select": runtime.reader_select_prompt,
                        "reader_write": runtime.reader_write_prompt,
                        "finalizer": runtime.finalizer_prompt,
                    },
                    git_revision=runtime.git_revision,
                ),
                "finalizer_fallback_used": fallback_used,
                "terminal_reason": terminal_reason,
            },
        )
    return CaseRunResult(
        case.case_id,
        answer,
        packet,
        fallback_used,
        terminal_reason,
        trace_path,
    )


__all__ = [
    "BenchmarkCase",
    "CaseRunResult",
    "FinalAnswer",
    "Runtime",
    "run_case",
]
