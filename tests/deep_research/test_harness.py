import asyncio
from pathlib import Path
from typing import Any

import pytest
from langchain.agents.middleware import SummarizationMiddleware
from langchain.agents.middleware.types import ModelResponse
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from mast_retrieval.deep_research.config import load_deep_research_config, load_prompt
from mast_retrieval.deep_research.harness import (
    LeadResearchPacket,
    MalformedToolCallRetryMiddleware,
    OneToolCallPerTurnMiddleware,
    _researcher_conclusion,
    _researcher_runnable,
    _safe_tool_call,
    build_research_graph,
)


def test_researcher_executes_one_tool_call_before_reassessment() -> None:
    async def run() -> ModelResponse[Any]:
        middleware = OneToolCallPerTurnMiddleware()

        async def handler(_request: Any) -> ModelResponse[Any]:
            return ModelResponse(
                result=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "search", "args": {"query": "one"}, "id": "1"},
                            {"name": "search", "args": {"query": "two"}, "id": "2"},
                        ],
                    )
                ]
            )

        return await middleware.awrap_model_call(None, handler)

    response = asyncio.run(run())

    assert len(response.result[0].tool_calls) == 1
    assert response.result[0].tool_calls[0]["args"] == {"query": "one"}


def test_malformed_tool_call_gets_one_in_graph_repair() -> None:
    middleware = MalformedToolCallRetryMiddleware()
    message = AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": "task",
                "args": "{",
                "id": "call-1",
                "error": "invalid JSON",
            }
        ],
        response_metadata={"finish_reason": "tool_calls"},
    )

    first = middleware.after_model({"messages": [message]}, None)  # type: ignore[arg-type]
    assert first is not None
    assert first["jump_to"] == "model"
    assert first["malformed_tool_call_retries"] == 1

    second = middleware.after_model(
        {"messages": [message], "malformed_tool_call_retries": 1},  # type: ignore[typeddict-item]
        None,  # type: ignore[arg-type]
    )
    assert second is None


def test_researcher_does_not_accept_prose_attached_to_invalid_tool_call() -> None:
    conclusion, complete = _researcher_conclusion(
        [
            AIMessage(
                content="Status: complete\nCandidate A",
                invalid_tool_calls=[
                    {
                        "name": "search",
                        "args": "{",
                        "id": "call-1",
                        "error": "invalid JSON",
                    }
                ],
                response_metadata={"finish_reason": "tool_calls"},
            )
        ]
    )

    assert conclusion is None
    assert complete is False


class FakeToolset:
    async def search(self, query: str) -> object:
        return {"query": query}

    async def dismiss_search_results(self, reason: str) -> object:
        return {"reason": reason}

    async def read_document(self, document_id: str, focused_question: str) -> object:
        return {"document_id": document_id, "focused_question": focused_question}

    def fallback_report(self, objective: str) -> dict[str, object]:
        return {
            "objective": objective,
            "findings": [],
            "attempted_queries": [],
            "attempted_documents": [],
            "remaining_gaps": [],
            "proposed_answer": None,
            "partial": True,
        }


def test_lead_packet_is_generic_and_requires_best_effort_answer() -> None:
    packet = LeadResearchPacket(proposed_answer="1847")
    assert packet.proposed_answer == "1847"
    assert packet.findings == []


def test_graph_builds_with_only_the_isolated_researcher(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "mast_retrieval.deep_research.harness.create_deep_agent",
        fake_create_deep_agent,
    )
    config = load_deep_research_config(Path("configs/browsecomp-deep-agent.yaml"))
    model = FakeListChatModel(responses=["done"])
    graph = build_research_graph(
        original_question="मूल प्रश्न",
        config=config,
        lead_model=model,
        researcher_model=model,
        lead_prompt=load_prompt(config.prompts.lead),
        researcher_prompt=load_prompt(config.prompts.researcher),
        toolset_factory=FakeToolset,
    )
    assert graph is not None
    assert captured["name"] == "research-lead"
    assert captured["tools"] == []
    assert "response_format" not in captured
    assert len(captured["subagents"]) == 1
    assert captured["subagents"][0]["mode"] == "isolated"
    assert "मूल प्रश्न" in captured["system_prompt"]


def test_tool_failure_remains_inside_research_loop() -> None:
    async def fail(_query: str) -> object:
        raise RuntimeError("temporary backend failure")

    observation = asyncio.run(_safe_tool_call("search", fail, "query"))

    assert observation == {
        "ok": False,
        "tool": "search",
        "error_category": "RuntimeError",
        "retryable": False,
        "stop_tool_use": True,
        "message": "temporary backend failure",
    }


def test_focused_researcher_uses_plain_completion_and_host_report(
    monkeypatch: Any,
) -> None:
    captured: dict[str, Any] = {}

    class GroundedToolset(FakeToolset):
        def fallback_report(self, objective: str) -> dict[str, object]:
            report = super().fallback_report(objective)
            report["findings"] = [
                {"statement": "Award A", "document_ids": ["doc-7"]}
            ]
            return report

    class FakeAgent:
        async def ainvoke(self, _state: object, _config: object) -> dict[str, object]:
            return {"messages": [AIMessage(content="Status: complete\nAward A")]}

    def fake_create_agent(**kwargs: Any) -> FakeAgent:
        captured.update(kwargs)
        return FakeAgent()

    monkeypatch.setattr(
        "mast_retrieval.deep_research.harness.create_agent", fake_create_agent
    )
    config = load_deep_research_config(Path("configs/browsecomp-deep-agent.yaml"))
    runnable = _researcher_runnable(
        original_question="मूल प्रश्न",
        config=config,
        model=FakeListChatModel(responses=["unused"]),
        prompt="Research.",
        toolset_factory=GroundedToolset,
        semaphore=asyncio.Semaphore(1),
        event_sink=None,
    )
    result = asyncio.run(
        runnable.ainvoke({"messages": [HumanMessage(content="Find the award")]})
    )

    assert "response_format" not in captured
    summarizer = next(
        middleware
        for middleware in captured["middleware"]
        if isinstance(middleware, SummarizationMiddleware)
    )
    assert summarizer.trim_tokens_to_summarize is None
    assert result["structured_response"].proposed_answer == "Award A"
    assert result["structured_response"].partial is False
    assert result["structured_response"].remaining_gaps == []


def test_focused_researcher_preserves_explicit_partial_status(
    monkeypatch: Any,
) -> None:
    class FakeAgent:
        async def ainvoke(self, _state: object, _config: object) -> dict[str, object]:
            return {
                "messages": [
                    AIMessage(
                        content="Status: partial\nCandidate found; date unresolved."
                    )
                ]
            }

    monkeypatch.setattr(
        "mast_retrieval.deep_research.harness.create_agent",
        lambda **_kwargs: FakeAgent(),
    )
    config = load_deep_research_config(Path("configs/browsecomp-deep-agent.yaml"))
    runnable = _researcher_runnable(
        original_question="मूल प्रश्न",
        config=config,
        model=FakeListChatModel(responses=["unused"]),
        prompt="Research.",
        toolset_factory=FakeToolset,
        semaphore=asyncio.Semaphore(1),
        event_sink=None,
    )
    result = asyncio.run(
        runnable.ainvoke({"messages": [HumanMessage(content="Find the award")]})
    )

    report = result["structured_response"]
    assert report.partial is True
    assert report.proposed_answer == "Candidate found; date unresolved."
    assert report.remaining_gaps


def test_truncated_researcher_completion_remains_partial() -> None:
    conclusion, completed = _researcher_conclusion(
        [
            AIMessage(
                content="Status: complete\nCandidate found, but",
                response_metadata={"finish_reason": "length"},
            )
        ]
    )

    assert conclusion == "Candidate found, but"
    assert completed is False


def test_budget_failure_emits_host_observed_report_before_stopping(
    monkeypatch: Any,
) -> None:
    class BudgetAgent:
        async def ainvoke(self, _state: object, _config: object) -> dict[str, object]:
            raise RuntimeError("case model-call budget exhausted")

    class EvidenceToolset(FakeToolset):
        def fallback_report(self, objective: str) -> dict[str, object]:
            report = super().fallback_report(objective)
            report["findings"] = [
                {"statement": "Observed fact", "document_ids": ["doc-7"]}
            ]
            return report

    monkeypatch.setattr(
        "mast_retrieval.deep_research.harness.create_agent",
        lambda **_kwargs: BudgetAgent(),
    )
    emitted: list[tuple[str, dict[str, Any]]] = []
    config = load_deep_research_config(Path("configs/browsecomp-deep-agent.yaml"))
    runnable = _researcher_runnable(
        original_question="मूल प्रश्न",
        config=config,
        model=FakeListChatModel(responses=["unused"]),
        prompt="Research.",
        toolset_factory=EvidenceToolset,
        semaphore=asyncio.Semaphore(1),
        event_sink=lambda kind, details: emitted.append((kind, details)),
    )

    with pytest.raises(RuntimeError, match="model-call budget"):
        asyncio.run(
            runnable.ainvoke({"messages": [HumanMessage(content="Find the award")]})
        )

    report = next(details for kind, details in emitted if kind == "researcher_report")
    assert report["findings"][0]["document_ids"] == ["doc-7"]


def test_focused_researcher_treats_turn_limit_as_partial(
    monkeypatch: Any,
) -> None:
    class FakeAgent:
        async def ainvoke(self, _state: object, _config: object) -> dict[str, object]:
            return {
                "messages": [
                    AIMessage(
                        content="Model call limits exceeded: run limit (32/32)"
                    )
                ]
            }

    monkeypatch.setattr(
        "mast_retrieval.deep_research.harness.create_agent",
        lambda **_kwargs: FakeAgent(),
    )
    config = load_deep_research_config(Path("configs/browsecomp-deep-agent.yaml"))
    runnable = _researcher_runnable(
        original_question="मूल प्रश्न",
        config=config,
        model=FakeListChatModel(responses=["unused"]),
        prompt="Research.",
        toolset_factory=FakeToolset,
        semaphore=asyncio.Semaphore(1),
        event_sink=None,
    )
    result = asyncio.run(
        runnable.ainvoke({"messages": [HumanMessage(content="Find the award")]})
    )

    assert result["structured_response"].proposed_answer is None
    assert result["structured_response"].partial is True
