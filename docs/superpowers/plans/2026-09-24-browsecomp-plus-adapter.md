# BrowseComp-Plus Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let unmodified BrowseComp-Plus agents use the MAST RunPod retrieval and document service through the benchmark's existing `search` and `get_document` MCP tools.

**Architecture:** A typed adapter calls the existing MAST `/search` and `/read` HTTP endpoints, converts responses into BrowseComp-Plus tool results, and retains immutable document identity between search and read. A thin FastMCP entry point exposes the two upstream-compatible tools; controller prompts and agent implementations remain in BrowseComp-Plus.

**Tech Stack:** Python 3.12, `httpx`, Pydantic, Transformers tokenizer, FastMCP 2.9.2, pytest

**Spec:** `docs/superpowers/specs/2026-09-24-stable-evidence-backend-design.md`

## Global Constraints

- Start from `origin/main` after PR #33 (`5fd85a8`).
- Preserve the original source-language query exactly; the adapter never translates or rewrites it.
- Preserve original corpus document IDs because BrowseComp-Plus evaluates retrieved IDs.
- The default benchmark configuration returns five documents and limits every snippet to 512 Qwen tokenizer tokens.
- Only `/search` and `/read` know MAST serving contracts; model agents see only `search(query)` and optional `get_document(docid)`.
- Credentials come from `RUNPOD_API_KEY`, are sent only in the authorization header, and never enter traces or errors.
- Plaintext questions, source documents, and tool results remain outside Git.
- No paid provider or GPU call is required for implementation acceptance.

## Review Focus

- A `get_document` call for an ID not returned by this adapter instance must return `None` without making a request.
- A later search that returns the same document ID with a conflicting release or hash must fail instead of replacing trusted identity.
- Malformed successful HTTP responses must fail typed validation instead of reaching the agent.
- Only explicitly retryable service failures and transient transport/status failures may consume the bounded retry schedule.
- Snippet truncation must count tokenizer tokens across the joined reranked passages and preserve their returned order.

---

### Task 1: Typed BrowseComp-Plus HTTP adapter

**Files:**
- Create: `src/mast_retrieval/integrations/__init__.py`
- Create: `src/mast_retrieval/integrations/browsecomp_plus.py`
- Create: `tests/integrations/__init__.py`
- Create: `tests/integrations/test_browsecomp_plus.py`

**Interfaces:**
- Consumes: `SearchRequest`, `SearchResponse`, `ReadRequest`, `ReadResponse`, and `ErrorResponse` from `mast_retrieval.serving.contracts`.
- Produces: `BrowseCompConfig`, `BrowseCompServiceError`, and `BrowseCompRetrievalAdapter.search(query)` / `.get_document(docid)`.

- [ ] **Step 1: Write the failing search test**

Use `httpx.MockTransport` to assert this request:

```python
{
    "query": "ursprüngliche Frage",
    "profile": "interactive",
    "options": {"result_documents": 5},
}
```

Return two documents with ordered passages and assert:

```python
assert adapter.search("ursprüngliche Frage") == [
    {"docid": "doc-1", "text": "first passage\n\nsecond passage"},
    {"docid": "doc-2", "text": "third passage"},
]
```

Also assert `Authorization: Bearer test-key` and exact preservation of the query.

- [ ] **Step 2: Verify the test fails for the missing module**

Run:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --frozen pytest -q -p no:cacheprovider \
  tests/integrations/test_browsecomp_plus.py::test_search_preserves_query_and_converts_ranked_documents
```

Expected: import failure for `mast_retrieval.integrations.browsecomp_plus`.

- [ ] **Step 3: Implement the smallest search adapter**

Add these public shapes:

```python
@dataclass(frozen=True, slots=True)
class BrowseCompConfig:
    endpoint_base: str
    api_key: str
    profile: str = "interactive"
    result_documents: int = 5
    timeout_seconds: float = 180.0
    retry_delays_seconds: tuple[float, ...] = (5.0, 10.0, 20.0)


class BrowseCompServiceError(RuntimeError):
    def __init__(self, code: str, message: str, *, retryable: bool) -> None: ...


class BrowseCompRetrievalAdapter:
    def __init__(
        self,
        config: BrowseCompConfig,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None: ...

    def search(self, query: str) -> list[dict[str, object]]: ...
    def get_document(self, docid: str) -> dict[str, object] | None: ...
```

`search` validates `SearchResponse`, joins each document's passages with two newlines, records `(corpus_release, document_id, document_hash)`, and omits a fabricated score.

- [ ] **Step 4: Verify the focused search test passes**

Run the command from Step 2. Expected: one passing test.

- [ ] **Step 5: Write failing immutable-read tests**

Prove that an unknown ID returns `None` without a request. After search, prove `get_document("doc-1")` posts `mode="full"` with the captured release, ID, and hash and returns:

```python
{"docid": "doc-1", "text": "complete original document"}
```

Return the same document ID with a different release or hash in a later search and assert `BrowseCompServiceError.code == "DOCUMENT_IDENTITY_CONFLICT"`.

- [ ] **Step 6: Verify immutable-read tests fail for missing behavior**

Run:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --frozen pytest -q -p no:cacheprovider \
  tests/integrations/test_browsecomp_plus.py -k 'document or identity'
```

Expected: failures for full reads and conflict rejection.

- [ ] **Step 7: Implement immutable full-document reads**

Store identity by original `docid`. Reject conflicts. Parse every successful `/read` body as `ReadResponse` and additionally require its release, ID, and hash to equal the requested identity.

- [ ] **Step 8: Write failing error and retry tests**

Use `MockTransport` sequences to prove:

- non-retryable service errors make one request;
- retryable `503` then success records only injected delay `5.0`;
- four retryable failures make four attempts and raise the last typed error;
- malformed HTTP 200 JSON raises `INVALID_SERVICE_RESPONSE`;
- exception text never contains the API key.

- [ ] **Step 9: Implement bounded retry and typed validation**

Create one private `_post(path, body, response_type)`. Retry transport errors, HTTP 429/502/503/504, and service bodies explicitly marked retryable. Never retry other 4xx responses or invalid successful responses.

- [ ] **Step 10: Run adapter checks and commit**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --frozen pytest -q -p no:cacheprovider \
  tests/integrations/test_browsecomp_plus.py
uv run --frozen ruff check src/mast_retrieval/integrations tests/integrations
git add src/mast_retrieval/integrations tests/integrations
git commit -m "feat: adapt MAST retrieval for BrowseComp Plus"
```

### Task 2: BrowseComp-Plus MCP tools and CLI

**Files:**
- Create: `src/mast_retrieval/integrations/browsecomp_mcp.py`
- Create: `tests/integrations/test_browsecomp_mcp.py`
- Modify: `pyproject.toml`
- Modify: `uv.lock`

**Interfaces:**
- Consumes: `BrowseCompConfig` and `BrowseCompRetrievalAdapter` from Task 1.
- Produces: `create_mcp(adapter, *, snippet_max_tokens, tokenizer, include_get_document) -> FastMCP` and console script `mast-browsecomp-plus`.

- [ ] **Step 1: Write failing MCP contract tests**

Inject a fake adapter and tokenizer. Assert tool names are `search` and optional `get_document`; their only arguments are `query` and `docid`; results expose `docid` and `snippet` without release/hash fields; and disabling reads registers only `search`.

- [ ] **Step 2: Verify MCP tests fail for the missing module**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --frozen pytest -q -p no:cacheprovider \
  tests/integrations/test_browsecomp_mcp.py
```

Expected: import failure for `browsecomp_mcp`.

- [ ] **Step 3: Add the pinned optional dependency**

Add:

```toml
[project.optional-dependencies]
browsecomp-plus = ["fastmcp==2.9.2"]

[project.scripts]
mast-retrieval = "mast_retrieval.cli:app"
mast-browsecomp-plus = "mast_retrieval.integrations.browsecomp_mcp:main"
```

Regenerate `uv.lock` with `uv lock`.

- [ ] **Step 4: Implement tools, truncation, and CLI**

`create_mcp` registers synchronous functions matching upstream. Tokenize once across joined text, keep the configured prefix, decode it, and expose `snippet`.

The CLI accepts:

```text
--endpoint-base URL
--profile interactive
--k 5
--snippet-max-tokens 512
--get-document
--transport stdio|streamable-http|sse
--port 8000
```

It reads the bearer token only from `RUNPOD_API_KEY` and never accepts or prints a token argument.

- [ ] **Step 5: Add truncation tests**

Use a fake tokenizer mapping one word to one token. Assert the first configured tokens are returned in passage order and `-1` preserves all joined text.

- [ ] **Step 6: Run focused verification**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --frozen --extra browsecomp-plus \
  pytest -q -p no:cacheprovider tests/integrations/test_browsecomp_mcp.py
uv run --frozen --extra browsecomp-plus ruff check \
  src/mast_retrieval/integrations tests/integrations
uv run --frozen --extra browsecomp-plus mypy src/mast_retrieval/integrations
```

- [ ] **Step 7: Commit the MCP boundary**

```bash
git add pyproject.toml uv.lock \
  src/mast_retrieval/integrations/browsecomp_mcp.py \
  tests/integrations/test_browsecomp_mcp.py
git commit -m "feat: expose BrowseComp Plus MCP tools"
```

### Task 3: Offline trajectory compatibility and documentation

**Files:**
- Create: `tests/integrations/test_browsecomp_trajectory.py`
- Create: `docs/runbooks/browsecomp-plus-adapter.md`
- Modify: `.env.example`

**Interfaces:**
- Consumes: the console script and MCP tools from Task 2.
- Produces: a documented way to point an unmodified BrowseComp-Plus agent at MAST retrieval.

- [ ] **Step 1: Write a failing offline trajectory test**

Replay without network or models:

```text
search({"query": "original multilingual question"})
get_document({"docid": "doc-1"})
search({"query": "follow-up native-language query"})
```

Assert normalized tool records use BrowseComp-Plus's tool names, argument JSON, output keys, and original document IDs.

- [ ] **Step 2: Verify the replay exposes any contract mismatch**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --frozen --extra browsecomp-plus \
  pytest -q -p no:cacheprovider tests/integrations/test_browsecomp_trajectory.py
```

Expected: fail until the upstream-shaped replay consumes the MCP output exactly.

- [ ] **Step 3: Complete compatibility without importing agent code**

Keep records shaped as:

```python
{
    "type": "tool_call",
    "tool_name": "search",
    "arguments": '{"query":"..."}',
    "output": '[{"docid":"doc-1","snippet":"..."}]',
}
```

Adjust only the adapter boundary if replay reveals a mismatch.

- [ ] **Step 4: Document benchmark-faithful and exploratory modes**

Pin upstream revision `046949032b0328319cc9a02663a759ec601d9402` and document:

```bash
uv run --frozen --extra browsecomp-plus mast-browsecomp-plus \
  --endpoint-base https://ENDPOINT_ID.api.runpod.ai \
  --k 5 --snippet-max-tokens 512 \
  --transport streamable-http --port 8000
```

Document the same command with `--get-document`. Explain that OpenAI remote MCP requires a reachable HTTPS URL, while local clients may use stdio/local HTTP. Record upstream revision, adapter revision, profile, `k`, snippet limit, read setting, config fingerprint, and tool-call counts.

- [ ] **Step 5: Add the endpoint placeholder**

Add `MAST_RETRIEVAL_ENDPOINT_BASE=` to `.env.example`. Retain the existing empty `RUNPOD_API_KEY=`.

- [ ] **Step 6: Run all cheap verification**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --frozen --extra browsecomp-plus \
  pytest -q -p no:cacheprovider tests/integrations tests/serving
uv run --frozen --extra browsecomp-plus ruff check src tests
uv run --frozen --extra browsecomp-plus mypy src/mast_retrieval/integrations
git diff --check
```

Expected: integration and serving tests pass, static checks pass, and no whitespace errors appear.

- [ ] **Step 7: Commit documentation and replay**

```bash
git add .env.example docs/runbooks/browsecomp-plus-adapter.md \
  tests/integrations/test_browsecomp_trajectory.py
git commit -m "docs: add BrowseComp Plus adapter workflow"
```

- [ ] **Step 8: Inspect the branch before external work**

```bash
git diff --stat origin/main...HEAD
git log --oneline origin/main..HEAD
git grep -nE 'rpa_[A-Za-z0-9]+|Bearer [A-Za-z0-9._-]{20,}|hf_[A-Za-z0-9]+' \
  origin/main..HEAD -- . ':!*.sops.*'
```

Expected: only adapter code, targeted tests, dependency metadata, runbook, and design records changed; credential scan returns no matches.

No live RunPod or paid model call belongs to this plan. A separate bounded experiment may follow after branch review.

