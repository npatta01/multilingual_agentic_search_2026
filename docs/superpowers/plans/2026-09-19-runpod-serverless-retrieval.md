# RunPod Serverless Retrieval Service Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a scale-to-zero RunPod load-balanced service that loads one immutable BrowseComp-Plus corpus release once and exposes fast `/search` and paginated `/read` operations.

**Architecture:** Add one small `mast_retrieval.serving` package. An offline builder converts the already validated corpus, passage, embedding, and BM25 inputs into an immutable serving release; a single-process FastAPI worker validates and loads that release in the background, keeps models and indexes resident, serializes GPU execution, and serves stateless release-bound reads.

**Tech Stack:** Python 3.12, NumPy, PyArrow, bm25s 0.3.11, msgspec, Pydantic 2, FastAPI 0.141.x, Uvicorn 0.52.x, PyTorch/Transformers, pytest, Ruff, mypy, Docker, RunPod Serverless load balancing.

**Spec:** `docs/superpowers/specs/2026-09-19-runpod-serverless-retrieval-design.md`

## Global Constraints

- Keep the first implementation limited to BrowseComp-Plus and one corpus release per deployment.
- Expose only `POST /search`, `POST /read`, `GET /live`, `GET /ping`, and `GET /ready`.
- Use `workers_min=0`, configurable `workers_max=8`, application search admission capacity 2, one GPU execution slot, request-count scaling target 1, 600-second idle timeout, and FlashBoot enabled in the documented initial deployment.
- Load and validate the release, mappings, query encoder, and reranker once per worker; no request may rebuild global mappings or reread vector batches from the Network Volume.
- Keep complete stored passages; never silently truncate one to fit the response.
- Use two initial profiles only: `interactive` and `dense_baseline`.
- Allow requests to override only bounded numeric stage depths; corpus, artifacts, adapters, model IDs, and revisions are startup-only.
- Bind every search result and read cursor to the corpus release and document hash.
- Keep query, passage, and document plaintext out of logs, Git, reports, and error messages.
- Do not silently fall back from a configured retriever or reranker.
- Keep the private Hugging Face cache-aside behavior for query embeddings; failed or partial values are never cache hits.
- Do not push an image, create a volume or endpoint, upload a corpus release, or spend on RunPod without a separate explicit authorization at Task 7.
- The `interactive` acceptance targets are warm `/search` p95 at or below 5 seconds and warm `/read` p95 at or below 250 milliseconds under the declared test concurrency.

## Review Focus

- A request names an unknown retriever, exceeds a ceiling, or asks the reranker for more passages than retrieval can supply: reject with a stable `400` error before model work (Task 1).
- A release has mismatched passage/vector rows, changed file bytes, duplicate IDs, or a missing BM25 member: startup fails before readiness and no partial release is promoted (Task 2).
- Dense and lexical rankings contain ties or several passages from one document: fusion and pool selection remain deterministic and allocate one passage per fused document before a second (Task 3).
- A read cursor is changed, replayed against another release/document, or lands inside Unicode text: reject the mismatch or return the exact half-open source slice without corrupting characters (Task 4).
- Searches saturate admission or hold the GPU while probes and reads arrive: excess searches receive `429`, while `/live`, `/ping`, and `/read` remain responsive and plaintext-free (Task 5).

## File Structure

- Modify `pyproject.toml` and `uv.lock`: add the maintained HTTP serving dependencies.
- Create `src/mast_retrieval/serving/__init__.py`: export only the supported builder, loader, service, and app factory.
- Create `src/mast_retrieval/serving/contracts.py`: strict HTTP request/response records and sanitized error envelope.
- Create `src/mast_retrieval/serving/config.py`: strict TOML configuration, profile resolution, hard-limit validation, and configuration fingerprinting.
- Create `src/mast_retrieval/serving/release.py`: immutable serving-release manifest, atomic offline build, checksum validation, document store, and startup loader.
- Modify `src/mast_retrieval/lexical.py`: persist and mmap-load the existing BM25 index without rebuilding it on worker startup.
- Create `src/mast_retrieval/serving/retrievers.py`: cached query encoding, resident exact-vector retrieval, BM25 document retrieval, document-level RRF, and fair passage-pool selection.
- Create `src/mast_retrieval/serving/service.py`: profile-driven search/rerank/materialization, response budgeting, canonical read pagination, and HMAC cursor codec.
- Create `src/mast_retrieval/serving/app.py`: background worker initialization, health state, admission/GPU gates, HTTP routes, error mapping, and privacy-safe timing logs.
- Modify `src/mast_retrieval/cli.py`: add a thin `serve build-release` command.
- Create `configs/serverless/browsecomp-plus.toml`: the first corpus, model, profile, limit, and deployment defaults.
- Create `containers/Dockerfile.serverless` and `scripts/runpod_serverless.sh`: one non-root Uvicorn process using the pinned project environment.
- Modify `.dockerignore` and `.env.example`: include the serverless image and document required runtime variables without secrets.
- Create `docs/runbooks/runpod-serverless-retrieval.md`: local build/smoke, private release placement, RunPod settings, external checks, cost guard, and teardown.
- Create `tests/serving/`: focused config, release, retrieval, service, HTTP, and container tests.

---

### Task 1: Strict Serving Configuration and HTTP Contracts

**Files:**
- Modify: `pyproject.toml`
- Modify: `uv.lock`
- Create: `src/mast_retrieval/serving/__init__.py`
- Create: `src/mast_retrieval/serving/contracts.py`
- Create: `src/mast_retrieval/serving/config.py`
- Create: `tests/serving/__init__.py`
- Create: `tests/serving/test_config.py`

**Interfaces:**
- Produces: `SearchOptionsRequest`, `SearchRequest`, `ReadRequest`, `PassageHit`, `DocumentHit`, `SearchResponse`, `ReadResponse`, `ErrorBody`, and `ErrorResponse`.
- Produces: `StageDepths`, `SearchProfile`, `ServingLimits`, `DeploymentConfig`, `ServingConfig`, and `ResolvedSearchOptions`.
- Produces: `load_serving_config(path: Path) -> ServingConfig`.
- Produces: `resolve_search_options(config: ServingConfig, request: SearchRequest) -> ResolvedSearchOptions`.

- [ ] **Step 1: Write failing strict-config and request-contract tests**

Create table-driven tests that load a minimal valid TOML fixture and assert:

```python
def test_interactive_defaults_and_request_override_are_resolved(tmp_path: Path) -> None:
    config = load_serving_config(_write_config(tmp_path))
    request = SearchRequest(
        query="who discovered the object?",
        profile="interactive",
        options=SearchOptionsRequest(result_documents=5),
    )

    resolved = resolve_search_options(config, request)

    assert resolved.candidate_documents == {
        "semantic_primary": 64,
        "lexical_primary": 64,
    }
    assert resolved.candidate_passages_for_ranking == 32
    assert resolved.result_documents == 5
    assert len(resolved.fingerprint()) == 64
```

Add tests for an unknown profile, unknown retriever, boolean passed as an
integer, query above the byte limit, `result_passages_per_document` above its
ceiling, and `candidate_passages_for_ranking` above the total retrievable
passage budget. Assert unknown TOML fields fail closed. Pin query/request byte
overflow as `413`; invalid profile, retriever, and stage relationships remain
`400`.

- [ ] **Step 2: Run the focused tests and confirm the serving package is absent**

Run:

```bash
uv run --frozen pytest tests/serving/test_config.py -q
```

Expected: collection fails because `mast_retrieval.serving` does not exist.

- [ ] **Step 3: Add maintained HTTP dependencies and refresh the lock**

Run:

```bash
uv add "fastapi>=0.141,<0.142" "pydantic>=2.12,<3" "uvicorn>=0.52,<0.53"
```

Confirm `pyproject.toml` and `uv.lock` contain the resolved packages and still
require Python `>=3.12,<3.13`.

- [ ] **Step 4: Implement strict request and response records**

Use frozen Pydantic models with unknown fields forbidden:

```python
class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SearchOptionsRequest(StrictModel):
    candidate_documents: dict[str, int] | None = None
    passages_per_candidate_document: int | None = None
    candidate_passages_for_ranking: int | None = None
    result_documents: int | None = None
    result_passages_per_document: int | None = None


class SearchRequest(StrictModel):
    query: str
    profile: str = "interactive"
    options: SearchOptionsRequest = Field(default_factory=SearchOptionsRequest)


class ReadRequest(StrictModel):
    corpus_release: str
    document_id: str
    document_hash: str
    cursor: str | None = None
    max_tokens: int = 4096
```

Define response records with exactly the fields in the approved spec. Keep
`title: str | None` because the current corpus does not guarantee a title.

- [ ] **Step 5: Implement strict TOML parsing, precedence, and joint validation**

Use frozen dataclasses and `tomllib`. Resolve defaults, selected profile, and
request overrides, then validate against hard ceilings without clamping.
Fingerprint canonical JSON containing the profile name and every effective
stage depth:

```python
def resolve_search_options(
    config: ServingConfig,
    request: SearchRequest,
) -> ResolvedSearchOptions:
    profile = config.profiles.get(request.profile)
    if profile is None:
        raise ConfigError("UNKNOWN_PROFILE", f"unknown profile: {request.profile}")
    resolved = ResolvedSearchOptions.from_profile(profile).with_overrides(
        request.options
    )
    config.limits.validate(resolved)
    return resolved
```

Keep model IDs, revisions, release paths, retriever adapters, and fusion
settings outside `SearchOptionsRequest` so they cannot be overridden.

- [ ] **Step 6: Run focused tests and static checks**

Run:

```bash
uv run --frozen pytest tests/serving/test_config.py -q
uv run --frozen ruff check src/mast_retrieval/serving tests/serving/test_config.py
uv run --frozen mypy
```

Expected: all pass.

- [ ] **Step 7: Commit configuration and contracts**

```bash
git add pyproject.toml uv.lock src/mast_retrieval/serving tests/serving
git commit -m "feat: define retrieval serving contracts"
```

---

### Task 2: Immutable Serving Release

**Files:**
- Create: `src/mast_retrieval/serving/release.py`
- Modify: `src/mast_retrieval/lexical.py`
- Modify: `src/mast_retrieval/cli.py`
- Create: `tests/serving/test_release.py`
- Modify: `tests/test_lexical.py`
- Modify: `tests/research/test_cli.py`

**Interfaces:**
- Consumes: `load_shard_index_inputs`, `build_full_index_manifest`, `iter_embedding_batches`, `load_validated_passages`, `iter_documents`, and `BM25Index`.
- Produces: `ReleaseFile` and `ServingReleaseManifest` msgspec records.
- Produces: `build_serving_release(*, config: ServingConfig, index_inputs: Sequence[ShardIndexInput], documents: Iterable[Document], output_dir: Path, expected_documents_by_shard: Mapping[str, int]) -> ServingReleaseManifest`.
- Produces: `load_serving_release(root: Path) -> LoadedServingRelease`.
- Produces: `BM25Index.save(path: Path) -> None` and `BM25Index.load(path: Path, passages: Sequence[Passage], *, mmap: bool = True) -> BM25Index`.

- [ ] **Step 1: Write failing BM25 persistence tests**

Build a four-passage fixture, save it, reload it with mmap, and assert the same
ordered passage IDs and scores for several queries. Add a negative test that
changes the passage order and expects a passage-identity mismatch.

```python
def test_bm25_round_trip_preserves_passage_order(tmp_path: Path) -> None:
    passages = _passages()
    original = BM25Index(passages)
    original.save(tmp_path / "bm25")

    restored = BM25Index.load(tmp_path / "bm25", passages, mmap=True)

    assert restored.search("rare token", 3) == original.search("rare token", 3)
```

- [ ] **Step 2: Implement the thin bm25s persistence adapter**

Persist the bm25s arrays with `self._retriever.save(path, show_progress=False)`
and a small metadata JSON containing bm25s version, `k1`, `b`, ordered passage
ID hash, and passage count. Load through
`bm25s.BM25.load(path, mmap=mmap, load_corpus=False)` and validate the supplied
passage order before assigning the retriever to a `BM25Index` instance.

- [ ] **Step 3: Write failing serving-release tests**

Use two synthetic shards, three documents, Unicode text, and small normalized
vectors. Assert the builder creates this immutable layout:

```text
release-manifest.json
documents.parquet
passages.parquet
semantic-primary/vectors.npy
lexical-primary/
```

Assert:

```python
loaded = load_serving_release(release_root)
assert loaded.manifest.total_documents == 3
assert loaded.manifest.total_passages == 4
assert loaded.vectors.shape == (4, 2)
assert loaded.documents["doc-unicode"].text == "naïve 東京"
assert loaded.passages[0].text == documents["doc-1"].text[
    loaded.passages[0].start_char : loaded.passages[0].end_char
]
```

Add corruption tests for one changed vector byte, a duplicate document ID,
mismatched passage/vector rows, a missing BM25 file, and an existing output
directory. Assert no `release-manifest.json` is promoted after failure.

- [ ] **Step 4: Implement atomic serving-release construction**

Validate existing shard inputs through `build_full_index_manifest`. Stream
documents and passages into deterministic Parquet files. Use
`numpy.lib.format.open_memmap` to concatenate validated vector batches without
holding a second complete matrix in RAM. Build and save `BM25Index` once
offline. Hash every declared file, compute the release digest from canonical
manifest content, write into a same-filesystem staging directory, and rename
the completed directory atomically.

The manifest must bind:

```python
class ServingReleaseManifest(msgspec.Struct, frozen=True):
    schema: str
    release_sha256: str
    corpus_id: str
    corpus_revision: str
    embedding_model_id: str
    embedding_model_revision: str
    embedding_config_sha256: str
    reranker_model_id: str
    reranker_model_revision: str
    lexical_config_sha256: str
    tokenizer_revision: str
    passage_manifest_sha256: str
    total_documents: int
    total_passages: int
    vector_dimension: int
    files: tuple[ReleaseFile, ...]
```

Compute `release_sha256` from the canonical identity payload with the
`release_sha256` field itself omitted. This binds the release to the pinned
embedding, reranker, lexical, tokenizer, and corpus identities without a
self-referential digest.

`load_serving_release` verifies all declared sizes and hashes before loading
documents/passages, opens the vector file with `mmap_mode="r"`, and mmap-loads
the saved BM25 index. It performs no model load and no remote access.

- [ ] **Step 5: Add the thin offline CLI command**

Add `serve_app = typer.Typer(...)` and `app.add_typer(serve_app, name="serve")`.
The command uses the existing experiment config to load the validated document
source, separately loads `ServingConfig`, passes both resolved inputs to
`build_serving_release`, and accepts the already private index-input manifest:

```bash
mast-retrieval serve build-release \
  --experiment-config configs/pilot.toml \
  --serving-config configs/serverless/browsecomp-plus.toml \
  --index-inputs artifacts/private/research-input/index-inputs.json \
  --output-dir artifacts/private/serving/browsecomp-plus-v1
```

Print only release digest, counts, vector dimension, and byte totals. Never
print document paths containing private roots or corpus text.

- [ ] **Step 6: Run focused verification**

Run:

```bash
uv run --frozen pytest tests/test_lexical.py tests/serving/test_release.py tests/research/test_cli.py -q
uv run --frozen ruff check src/mast_retrieval/lexical.py src/mast_retrieval/serving/release.py src/mast_retrieval/cli.py tests/serving/test_release.py tests/test_lexical.py tests/research/test_cli.py
uv run --frozen mypy
```

Expected: all pass.

- [ ] **Step 7: Commit the release builder**

```bash
git add src/mast_retrieval/lexical.py src/mast_retrieval/serving/release.py src/mast_retrieval/cli.py tests/test_lexical.py tests/serving/test_release.py tests/research/test_cli.py
git commit -m "feat: build immutable retrieval serving releases"
```

---

### Task 3: Resident Retrieval, Fusion, and Reranking Pool

**Files:**
- Create: `src/mast_retrieval/serving/retrievers.py`
- Create: `tests/serving/test_retrievers.py`

**Interfaces:**
- Consumes: `LoadedServingRelease`, `QueryEmbeddingCache`, `HFEmbeddingModel`, `BM25Index`, `Passage`, `ScoredPassage`, and `RankedDocument`.
- Produces: `CachedQueryEncoder.encode(query: str) -> np.ndarray`.
- Produces: `ResidentExactRetriever.search(query: str, *, documents: int, passages_per_document: int) -> tuple[RankedDocument, ...]`.
- Produces: `LexicalDocumentRetriever.search(query: str, *, documents: int, passages_per_document: int) -> tuple[RankedDocument, ...]`.
- Produces: `FusedDocument(docid: str, score: float, passages: tuple[ScoredPassage, ...])`.
- Produces: `rrf_fuse_documents(rankings: Mapping[str, Sequence[RankedDocument]], *, rank_constant: int) -> tuple[FusedDocument, ...]`.
- Produces: `select_rerank_pool(fused: Sequence[FusedDocument], *, limit: int) -> tuple[Passage, ...]`.

- [ ] **Step 1: Write failing resident-index and no-reread tests**

Construct a loaded synthetic release and a fake query encoder. After the
retriever is constructed, replace the offline vector-batch iterator with a
trap. Search twice and assert deterministic document/passages and one encoder
invocation per cache miss:

```python
monkeypatch.setattr(
    release_module,
    "iter_embedding_batches",
    lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("request reread vector batches")
    ),
)

first = retriever.search("alpha", documents=2, passages_per_document=2)
second = retriever.search("alpha", documents=2, passages_per_document=2)

assert first == second
assert [row.docid for row in first] == ["doc-a", "doc-b"]
```

Add a normalized-vector domain test and a dimension-mismatch failure before
matrix multiplication.

- [ ] **Step 2: Implement cached query encoding and the resident exact index**

Create the existing `QueryEmbeddingIdentity` from the configured pinned model
and query SHA-256. Read `QueryEmbeddingCache` before inference, tolerate a
bounded remote-cache failure by using the resident model, validate the vector,
and cache only the complete result.

At construction, precompute ordered document IDs, passage-to-document indexes,
and passage indexes per document once. Move the immutable float32 vector matrix
to the configured CUDA device when selected; CPU tests retain NumPy. Search
performs one matrix multiplication and deterministic maximum-passage document
aggregation without rebuilding mappings.

- [ ] **Step 3: Write failing hybrid-fusion fairness tests**

Cover:

- semantic and lexical document ties;
- one document appearing in both lists;
- a long document with three retained passages;
- a rerank limit smaller than the number of fused documents; and
- repeat execution producing byte-for-byte identical IDs.

Pin the required fair pool behavior:

```python
pool = select_rerank_pool(fused, limit=4)
assert [row.docid for row in pool] == ["a", "b", "c", "a"]
```

The first round takes one passage per fused document; later rounds may take a
second passage. RRF scores documents as `1 / (rank_constant + one_based_rank)`,
sorts score descending, then `docid` ascending.

- [ ] **Step 4: Implement the lexical adapter, document-level RRF, and pool selector**

Wrap the mmap-loaded `BM25Index.search_documents` and remove its historical
two-passage special case so arbitrary validated passage budgets preserve all
requested candidates. Keep fusion score spaces separate from dense/BM25 raw
scores. Store each retriever's retained passages on `FusedDocument` so pool
selection can deduplicate identical passage IDs.

- [ ] **Step 5: Run focused and adjacent retrieval tests**

Run:

```bash
uv run --frozen pytest tests/serving/test_retrievers.py tests/test_lexical.py tests/test_quick_screen.py tests/research/test_raw_retrieval.py -q
uv run --frozen ruff check src/mast_retrieval/serving/retrievers.py tests/serving/test_retrievers.py
uv run --frozen mypy
```

Expected: all pass, including existing dense baseline tests.

- [ ] **Step 6: Commit resident retrieval**

```bash
git add src/mast_retrieval/serving/retrievers.py src/mast_retrieval/lexical.py tests/serving/test_retrievers.py tests/test_lexical.py
git commit -m "feat: add resident hybrid retrieval"
```

---

### Task 4: Search Service and Stateless Reads

**Files:**
- Create: `src/mast_retrieval/serving/service.py`
- Create: `tests/serving/test_service.py`

**Interfaces:**
- Consumes: Task 1 contracts/config resolution, Task 2 loaded release, Task 3 retrievers, and a `PassageReranker.score_pairs` adapter.
- Produces: `CursorPayload` containing cursor schema, release digest, document ID/hash, and next code-point offset.
- Produces: `CursorCodec.encode(CursorPayload) -> str` and `CursorCodec.decode(str) -> CursorPayload`.
- Produces: `RetrievalService.search(request: SearchRequest) -> SearchResponse`.
- Produces: `RetrievalService.read(request: ReadRequest) -> ReadResponse`.
- Produces: `ServiceError(status: int, code: str, message: str, retryable: bool)`.

- [ ] **Step 1: Write failing dense and hybrid search tests with fake adapters**

Use deterministic fake retrievers and reranker. Assert `interactive` calls
semantic and lexical retrieval, document-level RRF, a 32-passage-or-smaller
rerank, and returns complete passages. Assert `dense_baseline` never calls the
lexical adapter and preserves the expected dense candidate/passage order.

Also assert the response contains release digest, document hash, effective
options, configuration fingerprint, and per-stage timings while never echoing
the query text.

- [ ] **Step 2: Implement profile-driven search**

Run enabled retrievers concurrently through a worker-owned executor so CPU
lexical search overlaps query encoding/vector search. Fuse only when the
profile declares RRF. Select the bounded passage pool, score every selected
query/passage pair once, rank documents by their maximum reranker score, and
return the configured number of documents/passages with stable ties.

Materialize complete passage objects until the configured response-byte budget
would be exceeded. Return fewer whole results with `underfilled=true` and
`underfill_reason="response_budget"`. Raise `413` only when the first complete
result cannot fit.

- [ ] **Step 3: Write failing cursor, release, and Unicode pagination tests**

Use a document containing ASCII, combining marks, and non-BMP characters.
Assert:

```python
first = service.read(ReadRequest(
    corpus_release=release,
    document_id="unicode",
    document_hash=document_hash,
    max_tokens=3,
))
second = service.read(ReadRequest(
    corpus_release=release,
    document_id="unicode",
    document_hash=document_hash,
    cursor=first.next_cursor,
    max_tokens=3,
))

assert first.content + second.content == original_text
assert original_text[first.start_char:first.end_char] == first.content
```

Add tests that flip one cursor byte, change release, change document/hash,
request an unknown document, exceed `maximum_page_tokens`, and replay a cursor
against a second service instance holding the same release and secret.

- [ ] **Step 4: Implement HMAC cursor encoding and canonical reads**

Use standard-library `hmac`, SHA-256, msgspec JSON, and URL-safe base64. The
signed payload contains cursor schema, release digest, document ID/hash, and
next code-point offset. Compare signatures with `hmac.compare_digest` and
validate every decoded field against the loaded release.

Use the release tokenizer without truncation to find the largest prefix within
`max_tokens`, return the exact source slice and half-open code-point offsets,
and set `next_cursor=None` at the end. Never reconstruct documents from
overlapping passages.

- [ ] **Step 5: Add failure and privacy tests**

Assert invalid options fail before retriever calls; retriever/reranker errors
produce one `ServiceError` without fallback; an oversized query is `413`; logs
and exception strings omit query/document/passage text; and a response-budget
underfill never truncates a passage.

- [ ] **Step 6: Run focused tests and static checks**

Run:

```bash
uv run --frozen pytest tests/serving/test_service.py tests/serving/test_retrievers.py -q
uv run --frozen ruff check src/mast_retrieval/serving/service.py tests/serving/test_service.py
uv run --frozen mypy
```

Expected: all pass.

- [ ] **Step 7: Commit the service core**

```bash
git add src/mast_retrieval/serving/service.py tests/serving/test_service.py
git commit -m "feat: add retrieval search and read service"
```

---

### Task 5: Load-Balanced FastAPI Worker

**Files:**
- Create: `src/mast_retrieval/serving/app.py`
- Modify: `src/mast_retrieval/serving/__init__.py`
- Create: `tests/serving/test_app.py`

**Interfaces:**
- Consumes: `RetrievalService` and `load_service_from_env() -> RetrievalService`.
- Produces: `WorkerRuntime.initialize()` with states `initializing`, `ready`, and `failed`.
- Produces: `create_app(*, loader: Callable[[], RetrievalService] = load_service_from_env) -> FastAPI`.
- Produces: `create_app_from_env() -> FastAPI` for Uvicorn.

- [ ] **Step 1: Write failing health-transition tests**

Use a blocking fake loader and FastAPI `TestClient`. Assert `/live` is `200`,
`/ping` is `204`, and `/ready` is `503` while loading. Release the loader and
assert `/ping` and `/ready` become `200`. A loader exception must make `/ping`
unhealthy and `/ready` return a sanitized `503` without exception text.

- [ ] **Step 2: Implement non-blocking background initialization**

The FastAPI lifespan schedules `WorkerRuntime.initialize` and yields
immediately so Uvicorn can answer `/ping` with `204` during model/index loading.
Publish the service reference only after loading and warmup complete. Cancel
and await the initialization task during shutdown.

- [ ] **Step 3: Write failing route and error-mapping tests**

Assert:

- `POST /search` and `POST /read` match the Task 1 schemas;
- a direct request before readiness receives `503 NOT_READY`;
- malformed/unknown fields receive `400` rather than a plaintext-rich default;
- `ServiceError` statuses/codes map to the common error envelope;
- configured search/read deadline expiry returns retryable `504 DEADLINE_EXCEEDED`;
- response bodies never contain loader exception details; and
- each response carries a request ID.

- [ ] **Step 4: Implement routes and sanitized error handlers**

Convert FastAPI/Pydantic validation errors to the common `400` envelope. Map
`ServiceError` directly. Map unexpected exceptions to `500 INTERNAL_ERROR`,
log only request ID, exception class, state, release/config fingerprints, and
stage timings, and never log request bodies.

Pass the configured internal deadlines into the gate-safe blocking runner from
Step 8; translate expiry to retryable `504 DEADLINE_EXCEEDED` before the RunPod
platform timeout. On every completed request, emit one structured record
containing request ID, release/config fingerprints, effective stage counts,
cache hit/miss status, underfill reason, and per-stage timings, never plaintext.

- [ ] **Step 5: Write failing one-time environment-loader tests**

Use fake release, model, and cache adapters. Call `load_service_from_env` and
assert exactly one release, one query encoder, one reranker, and one BM25 index
are loaded. Assert missing required environment variables fail closed, a
release/config identity mismatch fails before readiness, and warmup completes
before the function returns.

- [ ] **Step 6: Implement the one-time service loader**

Require `MAST_SERVING_CONFIG`, `MAST_SERVING_RELEASE_DIR`, and
`MAST_CURSOR_SECRET`. Load and cross-check the serving config and release,
construct the existing `ArtifactStore`/`QueryEmbeddingCache`, load the pinned
embedding and reranker models once, construct resident retrievers, and warm a
non-sensitive synthetic query/passage before returning the service. Startup
must never download or build corpus artifacts.

- [ ] **Step 7: Write failing admission and responsiveness tests**

Hold one fake search on the GPU gate, admit one waiter, then send a third search
and assert `429` with `Retry-After`. While the gate is held, assert `/live` and
`/ping` complete immediately and `/read` succeeds through the fake service.

- [ ] **Step 8: Implement separate admission and GPU gates**

Use an application search-admission semaphore of two and a GPU semaphore of
one. Bound acquisition by the configured admission timeout. Apply neither gate
to health routes. Apply only the lightweight CPU/read limit to `/read`. Offload
blocking model and document work with `asyncio.to_thread` so the event loop
continues serving probes. Await the worker task through `asyncio.shield` with
the internal deadline; if the HTTP request times out, return `504` but keep its
GPU/CPU gate held until the uncancellable worker thread actually exits.

- [ ] **Step 9: Run focused HTTP and adjacent tests**

Run:

```bash
uv run --frozen pytest tests/serving/test_app.py tests/serving/test_service.py -q
uv run --frozen ruff check src/mast_retrieval/serving/app.py tests/serving/test_app.py
uv run --frozen mypy
```

Expected: all pass.

- [ ] **Step 10: Commit the HTTP worker**

```bash
git add src/mast_retrieval/serving/app.py src/mast_retrieval/serving/__init__.py tests/serving/test_app.py
git commit -m "feat: expose load-balanced retrieval API"
```

---

### Task 6: Serverless Image, Defaults, and Runbook

**Files:**
- Create: `configs/serverless/browsecomp-plus.toml`
- Create: `containers/Dockerfile.serverless`
- Create: `scripts/runpod_serverless.sh`
- Modify: `.dockerignore`
- Modify: `.env.example`
- Create: `docs/runbooks/runpod-serverless-retrieval.md`
- Create: `tests/serving/test_container.py`

**Interfaces:**
- Consumes: `create_app_from_env`, the Task 2 serving release, and RunPod's
  `PORT`/`PORT_HEALTH`/`HEALTH_CHECK_PATH` contract.
- Produces: a single-process non-root image and an exact operator runbook.

- [ ] **Step 1: Write failing config and container-contract tests**

Pin the checked-in defaults:

```python
assert config.deployment.workers_min == 0
assert config.deployment.workers_max == 8
assert config.deployment.max_http_concurrency == 2
assert config.deployment.gpu_execution_slots == 1
assert config.deployment.idle_timeout_seconds == 600
assert config.profiles["interactive"].candidate_passages_for_ranking == 32
assert config.profiles["interactive"].result_documents == 8
```

Statically assert the serverless Dockerfile uses the same digest-pinned
Python/CUDA base, installs from `uv.lock`, runs as non-root, includes the nested
serverless config, and enters through `scripts/runpod_serverless.sh`. Assert the
entrypoint starts exactly one Uvicorn process on `PORT` and requires
`PORT_HEALTH` to equal `PORT`.

- [ ] **Step 2: Add the concrete BrowseComp-Plus configuration**

Define `semantic_primary`, `lexical_primary`, document-level RRF, pinned
`qwen3_8b`/`qwen3_0_6b` models, `interactive` defaults
`64/64/2/32/8/1`, request/response/token ceilings, 4096/8192 read page
defaults/maximums, admission timeout, internal search/read deadlines below the
RunPod platform timeout, and the deployment values from the spec.
Point the release directory at
`/runpod-volume/releases/browsecomp-plus-v1`.

Define `dense_baseline` exactly as 500 semantic candidate documents, eight
passages per candidate document, 500 reranked passages, eight result documents,
and one returned passage per document, with lexical retrieval and RRF disabled.
Treat the internal ranked-passage audit as the baseline-equivalence boundary;
the grouped HTTP output is the browser-facing view of those results.

- [ ] **Step 3: Build the dedicated non-root serverless image**

Reuse the pinned base and system-site-packages pattern from
`containers/Dockerfile.gpu`, but do not change the batch image or its tests.
Copy `configs/serverless` and the serving entrypoint. Verify imports at build
time:

```dockerfile
RUN uv sync --frozen --no-dev --no-managed-python --no-python-downloads \
    && python -c 'import fastapi, torch, transformers, uvicorn' \
    && chmod 0755 /opt/mast-retrieval/scripts/runpod_serverless.sh

USER 1000
ENTRYPOINT ["/opt/mast-retrieval/scripts/runpod_serverless.sh"]
```

The script requires `MAST_SERVING_CONFIG`, `MAST_SERVING_RELEASE_DIR`, and
`MAST_CURSOR_SECRET`; checks that `PORT_HEALTH` equals `PORT`; and executes:

```bash
exec uvicorn mast_retrieval.serving.app:create_app_from_env \
  --factory --host 0.0.0.0 --port "$PORT" --workers 1 --no-access-log
```

- [ ] **Step 4: Update ignored build context and environment documentation**

Allow `containers/Dockerfile.serverless` and nested serverless configs through
`.dockerignore`. Add blank/example entries to `.env.example` only:

```dotenv
MAST_SERVING_CONFIG=configs/serverless/browsecomp-plus.toml
MAST_SERVING_RELEASE_DIR=
MAST_CURSOR_SECRET=
```

Do not commit a cursor secret or any corpus/model artifact.

- [ ] **Step 5: Write the local and RunPod runbook**

Include exact local commands for focused tests, release construction, image
build, a container smoke with a synthetic release, `/ping` transition, one
`/search`, one continued `/read`, and teardown. Record the intended RunPod
settings from the config, the Network Volume mount `/runpod-volume`,
`HEALTH_CHECK_PATH=/ping`, one deployment per corpus, external invocation with
the RunPod bearer token, bounded retry behavior, log/privacy checks, and a
cost guard.

Label image push, volume upload, and endpoint creation as unexecuted until
Task 7 authorization. Do not claim FlashBoot or cold-start performance before
the remote canary.

- [ ] **Step 6: Run config/container verification**

Run:

```bash
uv run --frozen pytest tests/serving/test_config.py tests/serving/test_container.py tests/test_container_contract.py -q
uv run --frozen ruff check tests/serving/test_container.py
bash -n scripts/runpod_serverless.sh
git diff --check
```

Expected: all pass; existing batch-container assertions remain unchanged.

- [ ] **Step 7: Commit deployment assets**

```bash
git add configs/serverless/browsecomp-plus.toml containers/Dockerfile.serverless scripts/runpod_serverless.sh .dockerignore .env.example docs/runbooks/runpod-serverless-retrieval.md tests/serving/test_container.py
git commit -m "feat: package RunPod retrieval worker"
```

---

### Task 7: Full Local Verification and Authorized RunPod Canary

**Files:**
- Modify only if failures expose defects: files owned by Tasks 1-6 and their
  matching tests.
- Create after remote authorization:
  `reports/experiments/mast-serverless-retrieval-canary-v1/manifest.yaml`
- Create after remote authorization:
  `reports/experiments/mast-serverless-retrieval-canary-v1/notes.md`

**Interfaces:**
- Consumes: the complete local service, serverless image, private serving
  release, RunPod API key, private registry credentials, and one authorized
  Network Volume/endpoint.
- Produces: local verification evidence and, only after approval, a bounded
  remote retain/reject record.

- [ ] **Step 1: Run the complete local quality gate**

Run:

```bash
uv run --frozen pytest -q
uv run --frozen ruff check src tests
uv run --frozen mypy
git diff --check
```

Expected: all pass.

- [ ] **Step 2: Run the representative local end-to-end smoke**

Build a small synthetic serving release, start the app through
`scripts/runpod_serverless.sh`, and verify from a separate process:

```bash
curl --fail --silent http://127.0.0.1:8080/live
curl --fail --silent http://127.0.0.1:8080/ping
curl --fail --silent \
  --header 'Content-Type: application/json' \
  --data '{"query":"unicode fact","profile":"interactive"}' \
  http://127.0.0.1:8080/search
```

Issue `/read` with the returned release/document identity and continue until
`next_cursor` is null. Assert concatenated content equals the fixture document.
Repeat `/search` and prove the runtime counters report zero vector-batch reads,
zero mapping rebuilds, and zero model reloads.

- [ ] **Step 3: Benchmark local admission and warm latency**

Send one request at a time and then a two-request burst. Record search/read
p50/p95, per-stage timings, GPU memory when available, underfills, and failures.
Do not treat CPU synthetic timings as proof of the RunPod latency gate.

- [ ] **Step 4: Stop and request explicit external authorization**

Before any image push, artifact upload, volume creation, endpoint creation, or
paid request, report:

- the exact image reference to publish;
- private release source and byte size;
- intended RunPod data center, GPU priority list, and Network Volume;
- `workers_min=0`, `workers_max=8`, one-GPU workers, request-count scaler target
  1, 600-second idle timeout, and FlashBoot enabled;
- expected requests: one cold search, one continued read, one warm search, and
  a bounded two-worker burst;
- maximum canary duration, estimated spend, and teardown action; and
- private report destination.

Do not continue until the user explicitly authorizes those external effects
and cost.

- [ ] **Step 5: After authorization, deploy and test the smallest remote canary**

Use the authenticated RunPod control-plane lane selected at execution time.
Build and push the digest-pinned image, upload the validated release privately
to the authorized Network Volume, create one load-balanced endpoint with the
documented settings, and invoke it from outside RunPod.

Verify in order:

1. `/ping` returns `204` during initialization and `200` only after readiness.
2. The first search and read return the expected release/config fingerprints.
3. A warm repeated search performs no release reread/model reload.
4. A two-request burst scales to a second worker or returns the documented
   bounded overload response without corrupting results.
5. Warm `/search` p95 is at most 5 seconds and warm `/read` p95 is at most
   250 milliseconds for the declared sample.
6. Logs and committed evidence contain no query, passage, document, token, or
   credential plaintext.

- [ ] **Step 6: Record evidence and tear down billable resources**

Write the pinned image digest, endpoint settings, corpus release digest, model
revisions, request counts, cold/FlashBoot/warm timings, memory, failures,
underfills, billed seconds, cost, and retain/reject decision to the private-safe
experiment record. Scale the endpoint to zero and remove temporary canary
resources named in the authorization; do not remove the shared private release
or volume unless the user explicitly included that deletion.

- [ ] **Step 7: Run the final repository check and commit sanitized evidence**

Run:

```bash
uv run --frozen pytest -q
uv run --frozen ruff check src tests
uv run --frozen mypy
git diff --check
git status --short
```

Review every staged report for plaintext and credentials, then commit only the
sanitized aggregate evidence:

```bash
git add reports/experiments/mast-serverless-retrieval-canary-v1
git commit -m "docs: record serverless retrieval canary"
```
