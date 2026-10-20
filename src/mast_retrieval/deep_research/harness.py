"""Deep Agents graph with a persistent lead and isolated focused researchers."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, NotRequired, Protocol, cast

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from deepagents.middleware.subagents import CompiledSubAgent
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ContextEditingMiddleware,
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    hook_config,
)
from langchain.agents.middleware.context_editing import ClearToolUsesEdit
from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.runtime import Runtime
from pydantic import BaseModel, ConfigDict, Field

from mast_retrieval.deep_research.config import DeepResearchConfig
from mast_retrieval.deep_research.provider import retryable_provider_error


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


class ResearcherConclusion(StrictPacket):
    objective: str
    conclusion: str
    partial: bool


class LeadResearchPacket(StrictPacket):
    proposed_answer: str
    lead_conclusion: str | None = None
    research_brief: str | None = None
    findings: list[ResearchFinding] = Field(default_factory=list)
    researcher_conclusions: list[ResearcherConclusion] = Field(default_factory=list)
    open_needs: list[str] = Field(default_factory=list)
    uncertainty: str | None = None
    attempted_paths: list[str] = Field(default_factory=list)


class Toolset(Protocol):
    async def search(self, query: str) -> object: ...

    async def dismiss_search_results(self, reason: str) -> object: ...

    async def read_document(
        self, document_id: str, focused_question: str
    ) -> object: ...

    def fallback_report(self, objective: str) -> dict[str, object]: ...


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


class MalformedToolCallState(AgentState):
    malformed_tool_call_retries: NotRequired[Annotated[int, PrivateStateAttr]]


class MalformedToolCallRetryMiddleware(
    AgentMiddleware[MalformedToolCallState, Any, Any]
):
    """Keep the agent loop alive when a provider emits an unparseable tool call."""

    state_schema = MalformedToolCallState

    @hook_config(can_jump_to=["model"])
    def after_model(
        self, state: MalformedToolCallState, runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        del runtime
        messages = state.get("messages", [])
        last = messages[-1] if isinstance(messages, list) and messages else None
        if not isinstance(last, AIMessage) or last.tool_calls:
            return None
        if state.get("malformed_tool_call_retries", 0) >= 1:
            return None
        invalid = last.invalid_tool_calls
        if invalid:
            repairs: list[BaseMessage] = []
            for call in invalid:
                call_id = call.get("id")
                if not call_id:
                    continue
                repairs.append(
                    ToolMessage(
                        content=(
                            "The tool call arguments were malformed. Retry the call "
                            "with valid JSON, or finish with the best supported answer."
                        ),
                        name=call.get("name") or "unknown",
                        tool_call_id=call_id,
                        status="error",
                    )
                )
            if repairs:
                return {
                    "messages": repairs,
                    "jump_to": "model",
                    "malformed_tool_call_retries": 1,
                }
        if last.response_metadata.get("finish_reason") == "tool_calls":
            return {
                "messages": [
                    HumanMessage(
                        content=(
                            "Your tool call was not parseable. Retry it with valid "
                            "arguments, or finish with the best supported answer."
                        )
                    )
                ],
                "jump_to": "model",
                "malformed_tool_call_retries": 1,
            }
        return None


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


def _terminal_ai_text(messages: object) -> str | None:
    if not isinstance(messages, list) or not messages:
        return None
    message = messages[-1]
    if (
        not isinstance(message, AIMessage)
        or message.tool_calls
        or message.invalid_tool_calls
        or message.response_metadata.get("finish_reason") == "tool_calls"
    ):
        return None
    text = message.text.strip()
    if text.startswith("Model call limits exceeded:"):
        return None
    return text or None


def _researcher_conclusion(messages: object) -> tuple[str | None, bool]:
    text = _terminal_ai_text(messages)
    if text is None:
        return None, False
    lines = text.splitlines()
    status = lines[0].strip().strip("*_`").strip().casefold()
    if status not in {"status: complete", "status: partial"}:
        return text, False
    conclusion = "\n".join(lines[1:]).strip()
    finish_reason = None
    if isinstance(messages, list) and isinstance(messages[-1], AIMessage):
        finish_reason = messages[-1].response_metadata.get("finish_reason")
    complete = status == "status: complete" and finish_reason not in {
        "length",
        "content_filter",
    }
    return conclusion or None, complete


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

        async def dismiss_search_results(reason: str) -> object:
            """Dismiss one irrelevant result set with a concise reason."""

            return await _safe_tool_call(
                "dismiss_search_results",
                toolset.dismiss_search_results,
                reason,
            )

        system_prompt = (
            f"{prompt}\n\nOriginal source-language question (the tool preserves it "
            "for the case's first search):\n"
            f"{original_question}\n\nFocused objective:\n{objective}"
        )
        agent = create_agent(
            model=model,
            tools=[search, read_document, dismiss_search_results],
            system_prompt=system_prompt,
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
                        trim_tokens_to_summarize=None,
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
                    MalformedToolCallRetryMiddleware(),
                    ModelRetryMiddleware(
                        max_retries=1,
                        retry_on=retryable_provider_error,
                        on_failure="error",
                    ),
                    ModelCallLimitMiddleware(
                        run_limit=config.researcher.max_model_turns,
                        exit_behavior="error",
                    ),
                ],
            ),
            name="focused-researcher",
        )
        try:
            async with semaphore:
                result = await agent.ainvoke(
                    {"messages": state["messages"]},
                    {"recursion_limit": config.researcher.max_model_turns * 8 + 4},
                )
        except asyncio.CancelledError:
            details = toolset.fallback_report(objective)
            details["remaining_gaps"] = [
                *cast(list[str], details.get("remaining_gaps", [])),
                "focused research was cancelled after in-flight work settled",
            ]
            structured = FocusedResearchReport.model_validate(details)
            if event_sink is not None:
                event_sink("researcher_cancelled", {})
                event_sink("researcher_report", structured.model_dump())
            raise
        except Exception as exc:
            details = toolset.fallback_report(objective)
            details["remaining_gaps"] = [
                *cast(list[str], details.get("remaining_gaps", [])),
                f"focused research stopped after {type(exc).__name__}",
            ]
            structured = FocusedResearchReport.model_validate(details)
            if event_sink is not None:
                event_sink("researcher_failure", {"error_type": type(exc).__name__})
                event_sink("researcher_report", structured.model_dump())
            if "case model-" in str(exc) and "budget exhausted" in str(exc):
                raise
            return {
                "messages": [AIMessage(content=structured.model_dump_json())],
                "structured_response": structured,
            }
        details = toolset.fallback_report(objective)
        conclusion, completed = _researcher_conclusion(result.get("messages"))
        if conclusion:
            details["proposed_answer"] = conclusion
            grounded_completion = completed and bool(details.get("findings"))
            details["remaining_gaps"] = [] if grounded_completion else [
                f"{objective}: {conclusion}"
            ]
            details["partial"] = not grounded_completion
        structured = FocusedResearchReport.model_validate(details)
        result["structured_response"] = structured
        messages = result.get("messages")
        if isinstance(messages, list):
            result["messages"] = [
                *messages,
                AIMessage(content=structured.model_dump_json()),
            ]
        if event_sink is not None:
            event_sink("researcher_report", structured.model_dump())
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
        "use concurrent assignments only for independent needs. Use at most "
        f"{config.global_budget.max_researcher_assignments} focused researcher "
        "assignments in total. Maintain "
        "/research/brief.md and remove resolved doubts from its open-needs section."
    )
    return create_deep_agent(
        model=lead_model,
        tools=[],
        system_prompt=system_prompt,
        subagents=[subagent],
        middleware=cast(
            Any,
            [
                MalformedToolCallRetryMiddleware(),
                ModelRetryMiddleware(
                    max_retries=1,
                    retry_on=retryable_provider_error,
                    on_failure="error",
                ),
                ModelCallLimitMiddleware(
                    run_limit=(
                        config.global_budget.max_researcher_assignments * 3
                    ),
                    exit_behavior="error",
                ),
                ToolCallLimitMiddleware(
                    tool_name="task",
                    run_limit=config.global_budget.max_researcher_assignments,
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
    "MalformedToolCallRetryMiddleware",
    "OneToolCallPerTurnMiddleware",
    "ResearchFinding",
    "ResearcherConclusion",
    "ToolsetFactory",
    "build_research_graph",
]
