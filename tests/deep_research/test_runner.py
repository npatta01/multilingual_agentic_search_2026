import asyncio
import json
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import LLMResult

from mast_retrieval.deep_research.harness import LeadResearchPacket, ResearchFinding
from mast_retrieval.deep_research.runner import FinalAnswer, _finalize
from mast_retrieval.deep_research.trace import TrajectoryRecorder


class FakeStructuredModel:
    def __init__(self, outputs: list[object]) -> None:
        self.outputs = outputs
        self.calls = 0

    def with_structured_output(self, schema: object) -> "FakeStructuredModel":
        del schema
        return self

    async def ainvoke(self, messages: object, config: object) -> object:
        del messages, config
        output = self.outputs[self.calls]
        self.calls += 1
        if isinstance(output, BaseException):
            raise output
        return output


def test_finalizer_is_tool_free_and_uses_structured_english_answer() -> None:
    async def run() -> tuple[FinalAnswer, bool, int]:
        model = FakeStructuredModel(
            [
                {
                    "exact_answer": "The catalog was published in 1847.",
                    "explanation": "The lead packet supports that date.",
                    "cited_document_ids": ["doc-7"],
                    "answer_language": "en",
                }
            ]
        )
        answer, fallback = await _finalize(
            question="कैटलॉग कब प्रकाशित हुआ?",
            packet=LeadResearchPacket(
                proposed_answer="1847",
                findings=[
                    ResearchFinding(
                        statement="Published in 1847",
                        document_ids=["doc-7"],
                    )
                ],
            ),
            model=cast(BaseChatModel, model),
            prompt="Answer in English with no tools.",
            callbacks=[TrajectoryRecorder()],
        )
        return answer, fallback, model.calls

    answer, fallback, calls = asyncio.run(run())
    assert answer.exact_answer == "The catalog was published in 1847."
    assert answer.answer_language == "en"
    assert fallback is False
    assert calls == 1


def test_invalid_finalizer_is_retried_once_then_preserves_lead_answer() -> None:
    async def run() -> tuple[FinalAnswer, bool, int]:
        model = FakeStructuredModel([ValueError("bad schema"), ValueError("bad again")])
        packet = LeadResearchPacket(
            proposed_answer="1847",
            findings=[
                ResearchFinding(statement="Published in 1847", document_ids=["doc-7"])
            ],
        )
        answer, fallback = await _finalize(
            question="When?",
            packet=packet,
            model=cast(BaseChatModel, model),
            prompt="Answer.",
            callbacks=[],
        )
        return answer, fallback, model.calls

    answer, fallback, calls = asyncio.run(run())
    assert answer.exact_answer == "1847"
    assert answer.cited_document_ids == ["doc-7"]
    assert fallback is True
    assert calls == 2


def test_trace_artifact_contains_metadata_but_not_payloads(tmp_path: Path) -> None:
    recorder = TrajectoryRecorder()
    path = tmp_path / "trace.json"
    recorder.write(path, metadata={"case_id": "case-1"})

    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == "mast-deep-research-trace-v1"
    assert payload["metadata"] == {"case_id": "case-1"}
    assert "question" not in payload


def test_trace_completion_keeps_role_from_start_event() -> None:
    recorder = TrajectoryRecorder()
    run_id = uuid4()
    recorder.on_chat_model_start(
        {},
        [[]],
        run_id=run_id,
        metadata={"lc_agent_name": "focused-researcher"},
    )

    recorder.on_llm_end(LLMResult(generations=[], llm_output={}), run_id=run_id)

    assert recorder.events[-1].kind == "model_end"
    assert recorder.events[-1].role == "focused-researcher"


def test_trace_enforces_research_call_reserve_for_finalizer() -> None:
    recorder = TrajectoryRecorder(max_model_calls=3, reserve_finalizer_calls=1)
    for index in range(2):
        recorder.on_chat_model_start(
            {},
            [[]],
            run_id=uuid4(),
            metadata={"lc_agent_name": "focused-researcher"},
        )

    with pytest.raises(RuntimeError, match="model-call budget"):
        recorder.on_chat_model_start(
            {},
            [[]],
            run_id=uuid4(),
            metadata={"lc_agent_name": "research-lead"},
        )

    recorder.on_chat_model_start(
        {},
        [[]],
        run_id=uuid4(),
        metadata={"lc_agent_name": "finalizer"},
    )


def test_trace_enforces_reported_cost_reserve_for_finalizer() -> None:
    recorder = TrajectoryRecorder(
        max_model_cost_usd=1.0,
        reserve_finalizer_cost_usd=0.25,
    )
    run_id = uuid4()
    recorder.on_chat_model_start(
        {},
        [[]],
        run_id=run_id,
        metadata={"lc_agent_name": "focused-researcher"},
    )
    recorder.on_llm_end(
        LLMResult(generations=[], llm_output={"usage": {"cost": 0.8}}),
        run_id=run_id,
    )

    with pytest.raises(RuntimeError, match="model-cost budget"):
        recorder.on_chat_model_start(
            {},
            [[]],
            run_id=uuid4(),
            metadata={"lc_agent_name": "research-lead"},
        )

    recorder.on_chat_model_start(
        {},
        [[]],
        run_id=uuid4(),
        metadata={"lc_agent_name": "finalizer"},
    )
