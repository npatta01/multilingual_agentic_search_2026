"""MCP tools matching the BrowseComp-Plus search interface."""

from __future__ import annotations

import argparse
import asyncio
import os
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, cast

from fastmcp import FastMCP
from fastmcp.server.auth import StaticTokenVerifier

from mast_retrieval.integrations.browsecomp_plus import (
    BrowseCompConfig,
    BrowseCompRetrievalAdapter,
)

_TOKENIZER_MODEL = "Qwen/Qwen3-0.6B"
_TOKENIZER_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


class _Adapter(Protocol):
    def search(self, query: str) -> list[dict[str, object]]: ...

    def get_document(self, docid: str) -> dict[str, object] | None: ...


class _Tokenizer(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool) -> list[Any]: ...

    def decode(
        self,
        tokens: Sequence[Any],
        *,
        skip_special_tokens: bool,
    ) -> str: ...


def create_mcp(
    adapter: _Adapter,
    *,
    snippet_max_tokens: int,
    tokenizer: _Tokenizer,
    include_get_document: bool,
    auth_token: str | None = None,
) -> FastMCP:
    """Create an MCP server with the model-visible BrowseComp-Plus tools."""
    auth = None
    if auth_token is not None:
        auth = StaticTokenVerifier(
            {
                auth_token: {
                    "client_id": "browsecomp-plus-agent",
                    "scopes": [],
                }
            }
        )
    mcp = FastMCP(name="search-server", auth=auth)

    @mcp.tool(
        name="search",
        description=(
            "Perform a search on a knowledge source. Returns ranked hits with "
            "docid and snippet."
        ),
    )
    async def search(query: str) -> list[dict[str, object]]:
        results: list[dict[str, object]] = []
        candidates = await asyncio.to_thread(adapter.search, query)
        for candidate in candidates:
            docid = candidate.get("docid")
            text = candidate.get("text")
            if not isinstance(docid, str) or not isinstance(text, str):
                raise ValueError("adapter returned an invalid search result")
            results.append(
                {
                    "docid": docid,
                    "snippet": _truncate(text, snippet_max_tokens, tokenizer),
                }
            )
        return results

    if include_get_document:

        @mcp.tool(
            name="get_document",
            description="Retrieve a full document by its docid.",
        )
        async def get_document(docid: str) -> dict[str, object] | None:
            return await asyncio.to_thread(adapter.get_document, docid)

    return mcp


def _truncate(text: str, max_tokens: int, tokenizer: _Tokenizer) -> str:
    if max_tokens <= 0:
        return text
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return text
    return tokenizer.decode(tokens[:max_tokens], skip_special_tokens=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Expose MAST retrieval as BrowseComp-Plus MCP tools",
    )
    parser.add_argument(
        "--endpoint-base",
        default=os.environ.get("MAST_RETRIEVAL_ENDPOINT_BASE", ""),
    )
    parser.add_argument("--profile", default="interactive")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--snippet-max-tokens", type=int, default=512)
    parser.add_argument("--tokenizer-model", default=_TOKENIZER_MODEL)
    parser.add_argument("--tokenizer-revision", default=_TOKENIZER_REVISION)
    parser.add_argument("--get-document", action="store_true")
    parser.add_argument(
        "--backend-auth",
        choices=("runpod", "none"),
        default=os.environ.get("MAST_RETRIEVAL_BACKEND_AUTH", "runpod"),
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "http", "streamable-http", "sse"),
        default="streamable-http",
    )
    parser.add_argument("--port", type=int, default=8000)
    return parser


def _backend_api_key(mode: str, environ: Mapping[str, str]) -> str | None:
    if mode == "none":
        return None
    api_key = environ.get("RUNPOD_API_KEY", "")
    if not api_key:
        raise ValueError("RUNPOD_API_KEY is required for runpod backend auth")
    return api_key


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if not args.endpoint_base:
        raise SystemExit(
            "--endpoint-base or MAST_RETRIEVAL_ENDPOINT_BASE is required"
        )
    try:
        api_key = _backend_api_key(args.backend_auth, os.environ)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    auth_token = os.environ.get("MAST_BROWSECOMP_MCP_TOKEN", "")
    if args.transport != "stdio" and not auth_token:
        raise SystemExit("MAST_BROWSECOMP_MCP_TOKEN is required for HTTP transports")

    from transformers import AutoTokenizer

    tokenizer = cast(
        _Tokenizer,
        AutoTokenizer.from_pretrained(
            args.tokenizer_model,
            revision=args.tokenizer_revision,
        ),
    )
    adapter = BrowseCompRetrievalAdapter(
        BrowseCompConfig(
            endpoint_base=args.endpoint_base,
            api_key=api_key,
            profile=args.profile,
            result_documents=args.k,
        )
    )
    mcp = create_mcp(
        adapter,
        snippet_max_tokens=args.snippet_max_tokens,
        tokenizer=tokenizer,
        include_get_document=args.get_document,
        auth_token=auth_token or None,
    )
    try:
        if args.transport == "stdio":
            mcp.run(transport="stdio")
        else:
            mcp.run(
                transport=args.transport,
                host="0.0.0.0",
                port=args.port,
                path="/mcp",
            )
    finally:
        adapter.close()


__all__ = ["create_mcp", "main"]


if __name__ == "__main__":
    main()
