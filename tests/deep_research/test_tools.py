from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest

from mast_retrieval.deep_research.tools import (
    BudgetState,
    CaseSearchState,
    ResearchToolset,
    ToolError,
)

ORIGINAL_QUESTION = "Which award funded the identified paper?"


@dataclass
class FakeBackend:
    results: list[dict[str, object]]
    search_calls: list[str]
    read_calls: int = 0

    def search(self, query: str) -> list[dict[str, object]]:
        self.search_calls.append(query)
        return list(self.results)

    def get_document(self, document_id: str) -> dict[str, object]:
        self.read_calls += 1
        return {"docid": document_id, "text": "private full document"}


@dataclass(frozen=True)
class CompactRead:
    document_id: str

    def model_visible_payload(self) -> dict[str, object]:
        return {
            "status": "complete",
            "document_id": self.document_id,
            "findings": ({"statement": "The source supports the claim."},),
            "coverage": {"is_partial": False, "covered_ranges": ((0, 12),)},
        }


class FakeReader:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def read(self, document_id: str, focused_question: str) -> CompactRead:
        self.calls.append((document_id, focused_question))
        return CompactRead(document_id)


def make_toolset(
    *,
    results: list[dict[str, object]] | None = None,
    global_budget: BudgetState | None = None,
    max_searches: int = 4,
    max_document_reads: int = 10,
    case_search_state: CaseSearchState | None = None,
) -> tuple[ResearchToolset, FakeBackend, FakeReader]:
    backend = FakeBackend(
        results
        or [
            {"docid": f"doc-{index}", "text": f"snippet {index}"} for index in range(10)
        ],
        [],
    )
    reader = FakeReader()
    toolset = ResearchToolset(
        backend,
        reader,
        original_question=ORIGINAL_QUESTION,
        max_searches=max_searches,
        max_document_reads=max_document_reads,
        global_budget=global_budget,
        case_search_state=case_search_state,
    )
    return toolset, backend, reader


def test_first_search_is_canonicalized_to_original_question_before_dispatch() -> None:
    asyncio.run(_test_first_search_is_canonicalized())


async def _test_first_search_is_canonicalized() -> None:
    toolset, backend, _reader = make_toolset()

    results = await toolset.search("rewritten question")

    assert len(results) == 10
    assert backend.search_calls == [ORIGINAL_QUESTION]
    assert toolset.usage.searches == 1


def test_one_search_can_read_any_of_all_ten_returned_documents() -> None:
    asyncio.run(_test_one_search_can_read_any_of_all_ten_returned_documents())


async def _test_one_search_can_read_any_of_all_ten_returned_documents() -> None:
    toolset, backend, reader = make_toolset()

    results = await toolset.search(ORIGINAL_QUESTION)
    reads = await asyncio.gather(
        *[toolset.read_document(row["docid"], "Check this source") for row in results]
    )

    assert len(results) == 10
    assert len(reads) == 10
    assert toolset.usage.searches == 1
    assert toolset.usage.document_reads == 10
    assert backend.search_calls == [ORIGINAL_QUESTION]
    assert backend.read_calls == 0
    assert {call[0] for call in reader.calls} == {f"doc-{index}" for index in range(10)}


def test_unknown_document_is_rejected_without_reader_or_backend_call() -> None:
    asyncio.run(_test_unknown_document_is_rejected_without_reader_or_backend_call())


async def _test_unknown_document_is_rejected_without_reader_or_backend_call() -> None:
    toolset, backend, reader = make_toolset()
    await toolset.search(ORIGINAL_QUESTION)

    with pytest.raises(ToolError, match="not returned by search"):
        await toolset.read_document("unknown", "Check it")

    assert toolset.usage.document_reads == 0
    assert backend.read_calls == 0
    assert reader.calls == []


def test_reader_result_is_compact_and_has_coverage() -> None:
    asyncio.run(_test_reader_result_is_compact_and_has_coverage())


async def _test_reader_result_is_compact_and_has_coverage() -> None:
    toolset, _backend, _reader = make_toolset(
        results=[{"docid": "doc-7", "text": "snippet"}]
    )
    await toolset.search(ORIGINAL_QUESTION)

    result = await toolset.read_document("doc-7", "Check this source")

    assert result["status"] == "complete"
    assert result["findings"]
    assert result["coverage"]["is_partial"] is False
    assert "private full document" not in repr(result)


def test_local_search_and_read_budgets_are_hard_limits() -> None:
    asyncio.run(_test_local_search_and_read_budgets_are_hard_limits())


async def _test_local_search_and_read_budgets_are_hard_limits() -> None:
    toolset, backend, reader = make_toolset(max_searches=1, max_document_reads=1)
    await toolset.search(ORIGINAL_QUESTION)

    with pytest.raises(ToolError, match="search budget"):
        await toolset.search("a later focused query")
    await toolset.read_document("doc-0", "Check this source")
    with pytest.raises(ToolError, match="document read budget"):
        await toolset.read_document("doc-1", "Check this source")

    assert backend.search_calls == [ORIGINAL_QUESTION]
    assert reader.calls == [("doc-0", "Check this source")]


def test_global_search_and_read_budgets_are_shared_by_toolsets() -> None:
    asyncio.run(_test_global_search_and_read_budgets_are_shared_by_toolsets())


async def _test_global_search_and_read_budgets_are_shared_by_toolsets() -> None:
    global_budget = BudgetState(max_searches=2, max_document_reads=1)
    first, first_backend, _first_reader = make_toolset(global_budget=global_budget)
    second, second_backend, _second_reader = make_toolset(global_budget=global_budget)
    third, third_backend, _third_reader = make_toolset(global_budget=global_budget)

    await first.search(ORIGINAL_QUESTION)
    await second.search(ORIGINAL_QUESTION)
    with pytest.raises(ToolError, match="global search budget"):
        await third.search(ORIGINAL_QUESTION)
    await first.read_document("doc-0", "Check this source")
    with pytest.raises(ToolError, match="global document read budget"):
        await second.read_document("doc-0", "Check this source")

    assert first_backend.search_calls == [ORIGINAL_QUESTION]
    assert second_backend.search_calls == [ORIGINAL_QUESTION]
    assert third_backend.search_calls == []
    assert global_budget.searches == 2
    assert global_budget.document_reads == 1


def test_only_first_successful_search_in_case_must_be_original() -> None:
    async def run() -> tuple[list[str], list[str]]:
        shared = CaseSearchState(ORIGINAL_QUESTION)
        first, first_backend, _ = make_toolset(case_search_state=shared)
        later, later_backend, _ = make_toolset(case_search_state=shared)
        await first.search(ORIGINAL_QUESTION)
        await later.search("focused follow-up after the original search")
        return first_backend.search_calls, later_backend.search_calls

    first_calls, later_calls = asyncio.run(run())
    assert first_calls == [ORIGINAL_QUESTION]
    assert later_calls == ["focused follow-up after the original search"]


def test_exact_search_is_dispatched_once_across_researchers() -> None:
    async def run() -> tuple[list[str], list[str], int]:
        shared = CaseSearchState(ORIGINAL_QUESTION)
        budget = BudgetState(max_searches=4, max_document_reads=4)
        first, first_backend, _ = make_toolset(
            case_search_state=shared, global_budget=budget
        )
        second, second_backend, _ = make_toolset(
            case_search_state=shared, global_budget=budget
        )
        await first.search(ORIGINAL_QUESTION)
        cached = await second.search(f"  {ORIGINAL_QUESTION.upper()}  ")
        return first_backend.search_calls, second_backend.search_calls, len(cached)

    first_calls, second_calls, result_count = asyncio.run(run())
    assert first_calls == [ORIGINAL_QUESTION]
    assert second_calls == []
    assert result_count == 10


def test_exact_document_read_is_reused_across_researchers() -> None:
    async def run() -> tuple[int, int, int]:
        shared = CaseSearchState(ORIGINAL_QUESTION)
        budget = BudgetState(max_searches=4, max_document_reads=4)
        first, _first_backend, first_reader = make_toolset(
            case_search_state=shared, global_budget=budget
        )
        second, _second_backend, second_reader = make_toolset(
            case_search_state=shared, global_budget=budget
        )
        await first.search(ORIGINAL_QUESTION)
        await first.read_document("doc-0", "Verify the award")
        await second.search(ORIGINAL_QUESTION)
        await second.read_document("doc-0", "  verify THE award  ")
        return len(first_reader.calls), len(second_reader.calls), budget.document_reads

    first_calls, second_calls, charged_reads = asyncio.run(run())
    assert first_calls == 1
    assert second_calls == 0
    assert charged_reads == 1


def test_host_fallback_report_preserves_executed_work_and_findings() -> None:
    async def run() -> dict[str, object]:
        toolset, _backend, _reader = make_toolset()
        await toolset.search(ORIGINAL_QUESTION)
        await toolset.read_document("doc-0", "Verify the award")
        return toolset.fallback_report("Identify the award")

    report = asyncio.run(run())
    assert report["objective"] == "Identify the award"
    assert report["attempted_queries"] == [ORIGINAL_QUESTION]
    assert report["attempted_documents"] == ["doc-0"]
    assert report["findings"] == [
        {
            "statement": "The source supports the claim.",
            "document_ids": ["doc-0"],
            "excerpts": [],
            "inference": None,
            "uncertainty": None,
        }
    ]
    assert report["partial"] is True
