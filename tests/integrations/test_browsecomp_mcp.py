from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from mast_retrieval.integrations.browsecomp_mcp import (
    _backend_api_key,
    _parser,
    create_mcp,
)


class _FakeAdapter:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.docids: list[str] = []

    def search(self, query: str) -> list[dict[str, object]]:
        self.queries.append(query)
        return [{"docid": "doc-1", "text": "one two three four"}]

    def get_document(self, docid: str) -> dict[str, object] | None:
        self.docids.append(docid)
        return {"docid": docid, "text": "complete document"}


class _WordTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[str]:
        assert add_special_tokens is False
        return text.split()

    def decode(self, tokens: list[str], *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens is True
        return " ".join(tokens)


def _call(tool: Any, arguments: dict[str, object]) -> object:
    result = asyncio.run(tool.run(arguments))
    return json.loads(result.content[0].text)


def test_mcp_tools_match_browsecomp_contract_and_truncate_snippets() -> None:
    adapter = _FakeAdapter()
    mcp = create_mcp(
        adapter,
        snippet_max_tokens=3,
        tokenizer=_WordTokenizer(),
        include_get_document=True,
    )

    tools = asyncio.run(mcp.get_tools())

    assert set(tools) == {"search", "get_document"}
    assert tools["search"].parameters == {
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "type": "object",
    }
    assert tools["get_document"].parameters == {
        "properties": {"docid": {"type": "string"}},
        "required": ["docid"],
        "type": "object",
    }
    assert _call(tools["search"], {"query": "ursprüngliche Frage"}) == [
        {"docid": "doc-1", "snippet": "one two three"}
    ]
    assert adapter.queries == ["ursprüngliche Frage"]
    assert _call(tools["get_document"], {"docid": "doc-1"}) == {
        "docid": "doc-1",
        "text": "complete document",
    }
    assert adapter.docids == ["doc-1"]


def test_mcp_can_disable_document_reads() -> None:
    mcp = create_mcp(
        _FakeAdapter(),
        snippet_max_tokens=512,
        tokenizer=_WordTokenizer(),
        include_get_document=False,
    )

    assert set(asyncio.run(mcp.get_tools())) == {"search"}


def test_negative_snippet_limit_preserves_all_text() -> None:
    mcp = create_mcp(
        _FakeAdapter(),
        snippet_max_tokens=-1,
        tokenizer=_WordTokenizer(),
        include_get_document=False,
    )
    search = asyncio.run(mcp.get_tools())["search"]

    assert _call(search, {"query": "question"}) == [
        {"docid": "doc-1", "snippet": "one two three four"}
    ]


def test_concurrent_search_tools_do_not_block_each_other() -> None:
    class SlowAdapter(_FakeAdapter):
        def search(self, query: str) -> list[dict[str, object]]:
            time.sleep(0.2)
            return super().search(query)

    mcp = create_mcp(
        SlowAdapter(),
        snippet_max_tokens=512,
        tokenizer=_WordTokenizer(),
        include_get_document=False,
    )
    search = asyncio.run(mcp.get_tools())["search"]

    async def run_both() -> None:
        await asyncio.gather(
            search.run({"query": "one"}),
            search.run({"query": "two"}),
        )

    started = time.monotonic()
    asyncio.run(run_both())

    assert time.monotonic() - started < 0.35


def test_http_mcp_can_require_a_separate_bearer_token() -> None:
    mcp = create_mcp(
        _FakeAdapter(),
        snippet_max_tokens=512,
        tokenizer=_WordTokenizer(),
        include_get_document=False,
        auth_token="adapter-secret",
    )

    assert mcp.auth is not None
    assert asyncio.run(mcp.auth.verify_token("adapter-secret")) is not None
    assert asyncio.run(mcp.auth.verify_token("wrong")) is None


def test_pod_proxy_backend_can_explicitly_disable_bearer_auth() -> None:
    args = _parser().parse_args(["--backend-auth", "none"])

    assert args.backend_auth == "none"
    assert args.tokenizer_revision == "c1899de289a04d12100db370d81485cdf75e47ca"
    assert _backend_api_key(args.backend_auth, {}) is None


def test_runpod_backend_auth_requires_api_key() -> None:
    try:
        _backend_api_key("runpod", {})
    except ValueError as error:
        assert str(error) == "RUNPOD_API_KEY is required for runpod backend auth"
    else:
        raise AssertionError("missing RunPod key must be rejected")
