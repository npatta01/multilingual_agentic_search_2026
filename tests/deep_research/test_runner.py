import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import LLMResult
from langchain_core.runnables import RunnableLambda

from mast_retrieval.deep_research.harness import (
    FocusedResearchReport,
    LeadResearchPacket,
    ResearchFinding,
)
from mast_retrieval.deep_research.runner import (
    FinalAnswer,
    _build_lead_packet,
    _completed_research_reason,
    _finalize,
    _recovery_packet,
    _result_text,
    _run_identity,
    _terminal_reason,
)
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


def test_run_identity_changes_with_prompts_and_records_revision() -> None:
    first = _run_identity(
        config_json='{"version":1}',
        prompts={"lead": "lead prompt", "finalizer": "final prompt"},
        git_revision="a" * 40,
    )
    second = _run_identity(
        config_json='{"version":1}',
        prompts={"lead": "changed lead prompt", "finalizer": "final prompt"},
        git_revision="a" * 40,
    )

    assert first["git_revision"] == "a" * 40
    assert first["config_sha256"] == second["config_sha256"]
    assert first["prompt_sha256"]["lead"] != second["prompt_sha256"]["lead"]


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (RuntimeError("case model-call budget exhausted"), "budget_exhausted:calls"),
        (RuntimeError("case model-cost budget exhausted"), "budget_exhausted:cost"),
        (RuntimeError("recursion limit reached"), "task_limit"),
        (TimeoutError("provider stalled"), "research_failure:TimeoutError"),
    ],
)
def test_terminal_reason_classifies_incomplete_research(
    error: Exception, reason: str
) -> None:
    assert _terminal_reason(error) == reason


def test_completed_research_reason_rejects_truncated_lead() -> None:
    result = {
        "messages": [
            AIMessage(
                content="Answer: tentative",
                response_metadata={"finish_reason": "length"},
            )
        ]
    }
    assert _completed_research_reason(result) == "incomplete:lead_length"


def test_completed_research_reason_distinguishes_unparseable_tool_call() -> None:
    invalid = {
        "messages": [
            AIMessage(
                content="I will delegate.",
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
        ]
    }
    missing = {
        "messages": [
            AIMessage(
                content="",
                response_metadata={"finish_reason": "tool_calls"},
            )
        ]
    }

    assert _completed_research_reason(invalid) == "incomplete:lead_invalid_tool_calls"
    assert _completed_research_reason(missing) == "incomplete:lead_missing_tool_calls"


def test_finalizer_is_tool_free_and_uses_structured_english_answer() -> None:
    async def run() -> tuple[FinalAnswer, bool, int]:
        model = FakeStructuredModel(
            [
                {
                    "exact_answer": "The catalog was published in 1847.",
                    "explanation": "The lead packet supports that date.",
                    "cited_document_ids": ["doc-7"],
                    "answer_language": "en",
                    "support_status": "supported",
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


def test_invalid_finalizer_preserves_lead_answer_without_retry() -> None:
    async def run() -> tuple[FinalAnswer, bool, int]:
        model = FakeStructuredModel([ValueError("bad schema")])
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
    assert answer.cited_document_ids == []
    assert fallback is True
    assert calls == 1


def test_finalizer_accepts_supported_answer_with_non_latin_title() -> None:
    async def run() -> tuple[FinalAnswer, bool]:
        model = FakeStructuredModel(
            [
                {
                    "exact_answer": "Tokyo Tower (東京タワー)",
                    "explanation": "The cited source gives the title 東京タワー.",
                    "cited_document_ids": ["doc-7"],
                    "answer_language": "en",
                    "support_status": "supported",
                }
            ]
        )
        return await _finalize(
            question="Which work?",
            packet=LeadResearchPacket(
                proposed_answer="Tokyo Tower",
                findings=[
                    ResearchFinding(
                        statement="Title: 東京タワー", document_ids=["doc-7"]
                    )
                ],
            ),
            model=cast(BaseChatModel, model),
            prompt="Answer in English.",
            callbacks=[],
        )

    answer, fallback = asyncio.run(run())
    assert answer.exact_answer == "Tokyo Tower (東京タワー)"
    assert answer.cited_document_ids == ["doc-7"]
    assert fallback is False


def test_finalizer_drops_unknown_citation_without_losing_valid_answer() -> None:
    async def run() -> tuple[FinalAnswer, bool]:
        model = FakeStructuredModel(
            [
                {
                    "exact_answer": "1847",
                    "explanation": "The supported document states the date.",
                    "cited_document_ids": ["doc-7", "unknown"],
                    "answer_language": "en",
                    "support_status": "supported",
                }
            ]
        )
        return await _finalize(
            question="When?",
            packet=LeadResearchPacket(
                proposed_answer="1847",
                findings=[
                    ResearchFinding(
                        statement="Published in 1847", document_ids=["doc-7"]
                    )
                ],
            ),
            model=cast(BaseChatModel, model),
            prompt="Answer.",
            callbacks=[],
        )

    answer, fallback = asyncio.run(run())
    assert answer.exact_answer == "1847"
    assert answer.cited_document_ids == ["doc-7"]
    assert fallback is False


def test_finalizer_removes_citations_from_best_effort_hypothesis() -> None:
    async def run() -> tuple[FinalAnswer, bool]:
        model = FakeStructuredModel(
            [
                {
                    "exact_answer": "Candidate Name",
                    "explanation": "This is a plausible but unverified hypothesis.",
                    "cited_document_ids": ["doc-about-another-link"],
                    "answer_language": "en",
                    "support_status": "best_effort_hypothesis",
                }
            ]
        )
        return await _finalize(
            question="Who?",
            packet=LeadResearchPacket(
                proposed_answer="Unable to determine from the available research.",
                findings=[
                    ResearchFinding(
                        statement="A different company was acquired.",
                        document_ids=["doc-about-another-link"],
                    )
                ],
            ),
            model=cast(BaseChatModel, model),
            prompt="Return the best answer and classify its support.",
            callbacks=[],
        )

    answer, fallback = asyncio.run(run())
    assert answer.exact_answer == "Candidate Name"
    assert answer.support_status == "best_effort_hypothesis"
    assert answer.cited_document_ids == []
    assert fallback is False


def test_lead_packet_is_built_deterministically_from_compact_reports() -> None:
    packet = _build_lead_packet(
        {
            "messages": [AIMessage(content="Answer: Award A\nSupported by doc-7.")],
            "files": {"/research/brief.md": {"content": "Resolved from doc-7."}},
        },
        [
            FocusedResearchReport(
                objective="Identify the award",
                findings=[
                    ResearchFinding(
                        statement="The funding award is Award A.",
                        document_ids=["doc-7"],
                        excerpts=["Funding: Award A"],
                    )
                ],
                attempted_queries=["award paper funding"],
                remaining_gaps=[],
                proposed_answer="Award A",
            )
        ],
    )
    assert packet.proposed_answer == "Award A"
    assert packet.findings[0].document_ids == ["doc-7"]
    assert packet.researcher_conclusions[0].conclusion == "Award A"
    assert packet.attempted_paths == ["award paper funding"]
    assert packet.research_brief == "Resolved from doc-7."


def test_lead_packet_keeps_all_host_validated_findings() -> None:
    packet = _build_lead_packet(
        {"messages": [AIMessage(content="Answer: Award A\nSupported by doc-7.")]},
        [
            FocusedResearchReport(
                objective="Identify the award",
                findings=[
                    ResearchFinding(statement="Award A", document_ids=["doc-7"]),
                    ResearchFinding(statement="Unrelated", document_ids=["doc-9"]),
                ],
                proposed_answer="Award A",
            )
        ],
    )
    assert [finding.document_ids for finding in packet.findings] == [
        ["doc-7"],
        ["doc-9"],
    ]


def test_lead_packet_does_not_use_free_form_prose_as_exact_answer() -> None:
    packet = _build_lead_packet(
        {"messages": [AIMessage(content="The evidence probably supports Award A.")]},
        [],
    )
    assert packet.proposed_answer == "Unable to determine from the available research."


def test_graph_recovery_preserves_reports_and_ignores_tool_call_prose() -> None:
    class FakeGraph:
        async def aget_state(self, _config: object) -> object:
            return SimpleNamespace(
                values={
                    "messages": [
                        AIMessage(content="Earlier conclusion"),
                        AIMessage(
                            content="Still looking",
                            tool_calls=[
                                {"name": "task", "args": {}, "id": "call-1"}
                            ],
                        ),
                    ]
                }
            )

    report = FocusedResearchReport(
        objective="Identify the award",
        findings=[
            ResearchFinding(statement="Award A", document_ids=["doc-7"])
        ],
        proposed_answer="Award A",
    )
    packet = asyncio.run(
        _recovery_packet(FakeGraph(), {}, RuntimeError("stopped"), [report])
    )
    assert packet.proposed_answer == "Unable to determine from the available research."
    assert packet.findings[0].document_ids == ["doc-7"]
    assert "Still looking" not in packet.proposed_answer


def test_result_text_uses_only_terminal_tool_free_lead_message() -> None:
    result = {
        "messages": [
            AIMessage(content="Earlier delegation prose"),
            AIMessage(
                content="",
                tool_calls=[{"name": "task", "args": {}, "id": "call-1"}],
            ),
        ]
    }
    assert _result_text(result) == ""


def test_result_text_rejects_model_limit_control_message() -> None:
    result = {
        "messages": [
            AIMessage(content="Model call limits exceeded: run limit (32/32)")
        ]
    }
    assert _result_text(result) == ""


def test_truncated_lead_is_context_but_not_exact_answer() -> None:
    result = {
        "messages": [
            AIMessage(
                content="Answer: Award A\nThe evidence is incomplete because",
                response_metadata={"finish_reason": "length"},
            )
        ]
    }

    packet = _build_lead_packet(result, [])
    assert _result_text(result) == ""
    assert packet.proposed_answer == "Unable to determine from the available research."
    assert packet.lead_conclusion == result["messages"][0].text


def test_trace_artifact_contains_metadata_but_not_payloads(tmp_path: Path) -> None:
    recorder = TrajectoryRecorder()
    path = tmp_path / "trace.json"
    recorder.write(path, metadata={"case_id": "case-1"})

    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == "mast-deep-research-trace-v2"
    assert payload["metadata"] == {"case_id": "case-1"}
    assert "question" not in payload


def test_live_trace_is_durable_before_final_artifact(tmp_path: Path) -> None:
    path = tmp_path / "trajectory.events.jsonl"
    recorder = TrajectoryRecorder(live_event_path=path)
    recorder.record("research_started", role="research-lead")

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]["kind"] == "research_started"
    assert rows[0]["role"] == "research-lead"


def test_trace_completion_keeps_role_from_start_event() -> None:
    recorder = TrajectoryRecorder()
    run_id = uuid4()
    parent_run_id = uuid4()
    recorder.on_chat_model_start(
        {},
        [[]],
        run_id=run_id,
        parent_run_id=parent_run_id,
        metadata={
            "lc_agent_name": "focused-researcher",
            "lc_source": "summarization",
        },
    )

    recorder.on_llm_end(
        LLMResult(generations=[], llm_output={}),
        run_id=run_id,
        parent_run_id=parent_run_id,
    )

    assert recorder.events[-1].kind == "model_end"
    assert recorder.events[-1].role == "focused-researcher"
    assert recorder.events[-1].run_id == str(run_id)
    assert recorder.events[-1].parent_run_id == str(parent_run_id)
    assert recorder.events[-2].details == {"source": "summarization"}
    assert recorder.events[-1].details["source"] == "summarization"


def test_trace_records_chain_nodes_needed_for_parent_lineage() -> None:
    recorder = TrajectoryRecorder()
    chain_run_id = uuid4()
    parent_run_id = uuid4()
    recorder.on_chain_start(
        {"name": "focused-researcher"},
        {"private": "not recorded"},
        run_id=chain_run_id,
        parent_run_id=parent_run_id,
        metadata={"lc_agent_name": "focused-researcher"},
    )
    recorder.on_chain_end(
        {"private": "not recorded"},
        run_id=chain_run_id,
        parent_run_id=parent_run_id,
    )

    assert [event.kind for event in recorder.events] == ["chain_start", "chain_end"]
    assert recorder.events[0].run_id == str(chain_run_id)
    assert recorder.events[0].parent_run_id == str(parent_run_id)
    assert recorder.events[0].details is None
    assert recorder.events[1].latency_seconds is not None


def test_trace_parent_ids_resolve_in_real_nested_runnable() -> None:
    recorder = TrajectoryRecorder()
    pipeline = RunnableLambda(lambda value: value + 1) | RunnableLambda(
        lambda value: value * 2
    )

    assert pipeline.invoke(2, config={"callbacks": [recorder]}) == 6

    events = recorder.events
    recorded_ids = {event.run_id for event in events if event.run_id is not None}
    child_events = [event for event in events if event.parent_run_id is not None]
    assert child_events
    assert all(event.parent_run_id in recorded_ids for event in child_events)


def test_trace_enforces_research_call_reserve_for_finalizer() -> None:
    recorder = TrajectoryRecorder(max_model_calls=3, reserve_finalizer_calls=1)
    for _index in range(2):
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
