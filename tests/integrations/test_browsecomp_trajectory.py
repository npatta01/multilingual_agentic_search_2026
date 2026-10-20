from __future__ import annotations

import asyncio
import json
from typing import Any

from mast_retrieval.integrations.browsecomp_mcp import create_mcp


class _TrajectoryAdapter:
    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []

    def search(self, query: str) -> list[dict[str, object]]:
        self.events.append(("search", query))
        return [{"docid": "doc-1", "text": f"evidence for {query}"}]

    def get_document(self, docid: str) -> dict[str, object] | None:
        self.events.append(("get_document", docid))
        return {"docid": docid, "text": "complete source"}


class _Tokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[str]:
        assert add_special_tokens is False
        return text.split()

    def decode(self, tokens: list[str], *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens is True
        return " ".join(tokens)


def _call(tool: Any, arguments: dict[str, object]) -> str:
    result = asyncio.run(tool.run(arguments))
    return result.content[0].text


def test_browsecomp_trajectory_preserves_queries_and_document_ids() -> None:
    adapter = _TrajectoryAdapter()
    tools = asyncio.run(
        create_mcp(
            adapter,
            snippet_max_tokens=512,
            tokenizer=_Tokenizer(),
            include_get_document=True,
        ).get_tools()
    )

    records = [
        {
            "type": "tool_call",
            "tool_name": "search",
            "arguments": json.dumps(
                {"query": "ursprüngliche mehrsprachige Frage"},
                ensure_ascii=False,
            ),
            "output": _call(
                tools["search"],
                {"query": "ursprüngliche mehrsprachige Frage"},
            ),
        },
        {
            "type": "tool_call",
            "tool_name": "get_document",
            "arguments": json.dumps({"docid": "doc-1"}),
            "output": _call(tools["get_document"], {"docid": "doc-1"}),
        },
        {
            "type": "tool_call",
            "tool_name": "search",
            "arguments": json.dumps(
                {"query": "gezielte Anschlussfrage"},
                ensure_ascii=False,
            ),
            "output": _call(
                tools["search"],
                {"query": "gezielte Anschlussfrage"},
            ),
        },
    ]

    assert [record["tool_name"] for record in records] == [
        "search",
        "get_document",
        "search",
    ]
    assert json.loads(records[0]["output"])[0]["docid"] == "doc-1"
    assert json.loads(records[1]["output"]) == {
        "docid": "doc-1",
        "text": "complete source",
    }
    assert adapter.events == [
        ("search", "ursprüngliche mehrsprachige Frage"),
        ("get_document", "doc-1"),
        ("search", "gezielte Anschlussfrage"),
    ]
