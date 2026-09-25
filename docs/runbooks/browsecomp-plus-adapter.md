# BrowseComp-Plus adapter

This adapter lets the agents and evaluation harness in
[`texttron/BrowseComp-Plus`](https://github.com/texttron/BrowseComp-Plus)
use the MAST retrieval service without changing their prompts or agent loops.
Experiments pin upstream revision
`046949032b0328319cc9a02663a759ec601d9402`.

The model-visible boundary stays small:

```text
BrowseComp-Plus agent
    search(query) / get_document(docid)
                    |
              FastMCP adapter
                    |
          POST /search / POST /read
                    |
 dense + BM25 -> passage dedupe -> Qwen rerank -> documents
```

The adapter sends the query to `/search` unchanged. The service retrieves and
reranks passages, groups them by document, and returns up to three passages per
document. The adapter preserves the original document ID and exposes joined
passages as a snippet. `get_document` uses the immutable release and document
hash from a preceding search to request complete source text.

## Install and verify

FastMCP is an optional dependency so the GPU serving image does not install an
MCP stack. This repository pins FastMCP 2.14.7 because the upstream benchmark's
older 2.9.2 pin is incompatible with this project's Pydantic 2.12 runtime.

```bash
uv sync --frozen --extra browsecomp-plus
PYTHONDONTWRITEBYTECODE=1 uv run --frozen --extra browsecomp-plus \
  pytest -q -p no:cacheprovider tests/integrations tests/serving
```

## Benchmark-faithful search-only mode

BrowseComp-Plus's main comparison uses five documents and a 512-token snippet
limit. Start the MCP adapter with the same controls:

```bash
export MAST_RETRIEVAL_ENDPOINT_BASE=https://ENDPOINT_ID.api.runpod.ai
export RUNPOD_API_KEY=replace-at-runtime
export MAST_BROWSECOMP_MCP_TOKEN=generate-a-separate-long-random-token

uv run --frozen --extra browsecomp-plus mast-browsecomp-plus \
  --endpoint-base "${MAST_RETRIEVAL_ENDPOINT_BASE}" \
  --profile interactive \
  --k 5 \
  --snippet-max-tokens 512 \
  --transport streamable-http \
  --port 8000
```

The MCP URL is `http://HOST:8000/mcp`. HTTP transports require clients to send
`Authorization: Bearer ${MAST_BROWSECOMP_MCP_TOKEN}`. Use a separate random
adapter token; never expose or reuse `RUNPOD_API_KEY`. OpenAI's remote MCP
client requires a reachable HTTPS URL, so expose this inexpensive authenticated
adapter through the approved HTTPS gateway or tunnel. Local clients may use
`--transport stdio`, which does not need MCP bearer authentication.

For a temporary direct Pod proxy, disable backend bearer authentication
explicitly; the separate MCP client token is still required for HTTP transport:

```bash
export MAST_RETRIEVAL_ENDPOINT_BASE=https://POD_ID-8000.proxy.runpod.net
export MAST_RETRIEVAL_BACKEND_AUTH=none

uv run --frozen --extra browsecomp-plus mast-browsecomp-plus \
  --endpoint-base "${MAST_RETRIEVAL_ENDPOINT_BASE}" \
  --backend-auth none \
  --get-document \
  --transport streamable-http
```

The default `--backend-auth runpod` remains mandatory for the load-balanced
serverless endpoint and reads `RUNPOD_API_KEY` at runtime.

Point any unchanged BrowseComp-Plus client at that MCP URL. For example, its
OpenAI client accepts `--mcp-url` and `--mcp-name`:

```bash
python search_agent/openai_client_with_mcp.py \
  --model MODEL \
  --mcp-url https://ADAPTER_HOST/mcp \
  --mcp-name browsecomp-plus \
  --query-template QUERY_TEMPLATE_NO_GET_DOCUMENT \
  --output-dir runs/mast-search-only
```

The pinned upstream client does not add an authorization header to remote MCP
requests. Use an authenticated gateway that injects the private adapter token,
or use a client such as OpenAI Agents SDK or LangChain that supports MCP request
headers. Do not publish an unauthenticated adapter to preserve the unchanged
upstream command.

## Search plus complete-document reads

Enable the second BrowseComp-Plus tool when the experimental agent should be
able to inspect complete documents:

```bash
uv run --frozen --extra browsecomp-plus mast-browsecomp-plus \
  --endpoint-base "${MAST_RETRIEVAL_ENDPOINT_BASE}" \
  --profile interactive \
  --k 5 \
  --snippet-max-tokens 512 \
  --get-document \
  --transport streamable-http \
  --port 8000
```

Use BrowseComp-Plus's `QUERY_TEMPLATE` in this mode. A document can be read
only after the same adapter process returned it from search. This preserves the
service's release and hash checks while keeping the benchmark's original
`docid` visible for evaluation.

## Experiment record

Record these values with every run:

- BrowseComp-Plus upstream revision;
- MAST adapter and retrieval image revisions;
- retrieval profile and returned config fingerprint;
- fixed result count and snippet-token limit;
- whether `get_document` was enabled;
- model, reasoning setting, maximum output tokens, and prompt revision;
- search and document tool-call counts;
- prompt, cached, completion, and reasoning tokens;
- model cost, endpoint latency, service timings, and final run status.

Keep raw questions, source documents, tool outputs, trajectories, provider
responses, and credentials outside Git. The adapter never logs the bearer
token or response bodies when validation fails.
