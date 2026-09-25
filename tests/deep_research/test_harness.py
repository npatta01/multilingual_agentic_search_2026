import asyncio
from pathlib import Path
from typing import Any

from langchain.agents.middleware.types import ModelResponse
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage

from mast_retrieval.deep_research.config import load_deep_research_config, load_prompt
from mast_retrieval.deep_research.harness import (
    LeadResearchPacket,
    OneToolCallPerTurnMiddleware,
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


class FakeToolset:
    async def search(self, query: str) -> object:
        return {"query": query}

    async def read_document(self, document_id: str, focused_question: str) -> object:
        return {"document_id": document_id, "focused_question": focused_question}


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
