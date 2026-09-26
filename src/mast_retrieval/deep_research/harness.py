"""Deep Agents graph with a persistent lead and isolated focused researchers."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, Protocol, cast

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from deepagents.middleware.subagents import CompiledSubAgent
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ContextEditingMiddleware,
    ModelCallLimitMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.agents.middleware.context_editing import ClearToolUsesEdit
from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import BaseModel, ConfigDict, Field

from mast_retrieval.deep_research.config import DeepResearchConfig


class StrictPacket(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResearchFinding(StrictPacket):
    statement: str
    document_ids: list[str] = Field(default_factory=list)
    excerpts: list[str] = Field(default_factory=list)
    inference: str | None = None
    uncertainty: str | None = None


class FocusedResearchReport(StrictPacket):
    objective: str
    findings: list[ResearchFinding] = Field(default_factory=list)
    attempted_queries: list[str] = Field(default_factory=list)
    attempted_documents: list[str] = Field(default_factory=list)
    remaining_gaps: list[str] = Field(default_factory=list)
    proposed_answer: str | None = None
    partial: bool = False


class LeadResearchPacket(StrictPacket):
    proposed_answer: str
    research_brief: str | None = None
    findings: list[ResearchFinding] = Field(default_factory=list)
    open_needs: list[str] = Field(default_factory=list)
    uncertainty: str | None = None
    attempted_paths: list[str] = Field(default_factory=list)


class Toolset(Protocol):
    async def search(self, query: str) -> object: ...

    async def read_document(
        self, document_id: str, focused_question: str
    ) -> object: ...


ToolsetFactory = Callable[[], Toolset]
EventSink = Callable[[str, dict[str, Any]], None]


class OneToolCallPerTurnMiddleware(AgentMiddleware[Any, Any, Any]):
    """Execute one model-selected tool action, then let the model reassess.

    Some providers do not accept the standard ``parallel_tool_calls`` request
    parameter.  Trimming the model response before LangGraph dispatches tools
    prevents a single speculative turn from consuming an entire search budget.
    """

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        response = await handler(request)
        result: list[BaseMessage] = []
        for message in response.result:
            if isinstance(message, AIMessage) and len(message.tool_calls) > 1:
                message = message.model_copy(
                    update={"tool_calls": message.tool_calls[:1]}
                )
            result.append(message)
        return ModelResponse(
            result=result,
            structured_response=response.structured_response,
        )


async def _safe_tool_call(
    tool_name: str,
    call: Callable[..., Any],
    *args: Any,
) -> object:
    """Turn a tool failure into a model-visible observation.

    A transient retrieval failure belongs inside the focused research loop.  It
    must not escape through LangGraph and terminate the lead's whole case.
    """

    try:
        return await call(*args)
    except Exception as exc:
        category = getattr(exc, "code", type(exc).__name__)
        return {
            "ok": False,
            "tool": tool_name,
            "error_category": str(category),
            "retryable": bool(getattr(exc, "retryable", False)),
            "stop_tool_use": not bool(getattr(exc, "retryable", False)),
            "message": str(exc),
        }


def _last_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        text = getattr(message, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()
        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            return content.strip()
    raise ValueError("research assignment has no objective")


def _researcher_runnable(
    *,
    original_question: str,
    config: DeepResearchConfig,
    model: BaseChatModel,
    prompt: str,
    toolset_factory: ToolsetFactory,
    semaphore: asyncio.Semaphore,
    event_sink: EventSink | None,
) -> Runnable[Any, Any]:
    """Create a runnable that constructs fresh tools and chat state per assignment."""

    async def invoke(state: dict[str, Any]) -> dict[str, Any]:
        objective = _last_text(state.get("messages", []))
        toolset = toolset_factory()

        async def search(query: str) -> object:
            """Search the corpus and return ranked document snippets."""

            return await _safe_tool_call("search", toolset.search, query)

        async def read_document(
            document_id: str, focused_question: str
        ) -> object:
            """Read one returned document for a focused evidence question."""

            return await _safe_tool_call(
                "read_document",
                toolset.read_document,
                document_id,
                focused_question,
            )

        system_prompt = (
            f"{prompt}\n\nOriginal source-language question (the tool preserves it "
            "for the case's first search):\n"
            f"{original_question}\n\nFocused objective:\n{objective}"
        )
        agent = create_agent(
            model=model,
            tools=[search, read_document],
            system_prompt=system_prompt,
            response_format=FocusedResearchReport,
            middleware=cast(
                Any,
                [
                    SummarizationMiddleware(
                        model=model,
                        trigger=(
                            "tokens",
                            config.researcher.compaction_trigger_tokens,
                        ),
                        keep=(
                            "messages",
                            config.researcher.compaction_keep_messages,
                        ),
                    ),
                    ContextEditingMiddleware(
                        edits=[
                            ClearToolUsesEdit(
                                trigger=(
                                    config.researcher.tool_context_trigger_tokens
                                ),
                                keep=config.researcher.tool_context_keep_results,
                            )
                        ]
                    ),
                    OneToolCallPerTurnMiddleware(),
                    ModelCallLimitMiddleware(
                        run_limit=config.researcher.max_model_turns,
                        exit_behavior="end",
                    ),
                ],
            ),
            name="focused-researcher",
        )
        async with semaphore:
            result = await agent.ainvoke(
                {"messages": state["messages"]},
                {"recursion_limit": config.researcher.max_model_turns * 3},
            )
        structured = result.get("structured_response")
        if not isinstance(structured, FocusedResearchReport):
            fallback = getattr(toolset, "fallback_report", None)
            if callable(fallback):
                structured = FocusedResearchReport.model_validate(fallback(objective))
                result["structured_response"] = structured
        if event_sink is not None:
            details = (
                structured.model_dump()
                if isinstance(structured, BaseModel)
                else {"structured_response": structured}
            )
            event_sink("researcher_report", details)
        return result

    return RunnableLambda(invoke)


def build_research_graph(
    *,
    original_question: str,
    config: DeepResearchConfig,
    lead_model: BaseChatModel,
    researcher_model: BaseChatModel,
    lead_prompt: str,
    researcher_prompt: str,
    toolset_factory: ToolsetFactory,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    event_sink: EventSink | None = None,
) -> Runnable[Any, Any]:
    """Build one case graph; each task call receives fresh tools and private state."""

    if not original_question.strip():
        raise ValueError("original question must be non-empty")
    semaphore = asyncio.Semaphore(config.global_budget.max_parallel_researchers)
    researcher = _researcher_runnable(
        original_question=original_question,
        config=config,
        model=researcher_model,
        prompt=researcher_prompt,
        toolset_factory=toolset_factory,
        semaphore=semaphore,
        event_sink=event_sink,
    )
    subagent: CompiledSubAgent = {
        # This reserved name prevents Deep Agents from adding a second,
        # unrestricted general-purpose subagent. Its actual role is explicit.
        "name": "general-purpose",
        "description": (
            "Isolated focused researcher. Give it the exact research objective, "
            "what is already known, and the remaining gap. It can search and read "
            "documents and returns a compact source-supported report."
        ),
        "runnable": researcher,
        "mode": "isolated",
    }
    system_prompt = (
        f"{lead_prompt}\n\nOriginal question:\n{original_question}\n\n"
        "Use at most the configured research capacity. Begin with one assignment; "
        "use concurrent assignments only for independent needs. Maintain "
        "/research/brief.md and remove resolved doubts from its open-needs section."
    )
    return create_deep_agent(
        model=lead_model,
        tools=[],
        system_prompt=system_prompt,
        subagents=[subagent],
        response_format=LeadResearchPacket,
        middleware=cast(
            Any,
            [
                ModelCallLimitMiddleware(
                    run_limit=config.global_budget.max_delegation_rounds + 2,
                    exit_behavior="end",
                ),
                ToolCallLimitMiddleware(
                    tool_name="task",
                    run_limit=(
                        config.global_budget.max_delegation_rounds
                        * config.global_budget.max_researchers_per_round
                    ),
                    exit_behavior="continue",
                ),
            ],
        ),
        backend=StateBackend(),
        checkpointer=checkpointer,
        name="research-lead",
    )


__all__ = [
    "FocusedResearchReport",
    "LeadResearchPacket",
    "OneToolCallPerTurnMiddleware",
    "ResearchFinding",
    "ToolsetFactory",
    "build_research_graph",
]
