# MAST Retrieval Pilot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a reproducible, leakage-controlled multilingual retrieval and reranking pilot that screens passage sizes and models on shard `0000`, then confirms one final system on the full 100K corpus and untouched query-ID holdout.

**Architecture:** A small Python package owns immutable domain records, private data loading, deterministic chunking, model adapters, exact passage search, document aggregation, reranking, metrics, and manifests. CLI commands produce content-addressed artifacts so local and Runpod batch jobs use the same code. Selection is staged: synthetic fixtures, representative performance sample, shard development screening, full-corpus development confirmation, and one final holdout evaluation.

**Tech Stack:** Python 3.12, `uv`, PyTorch, Hugging Face Transformers/Datasets/Hub, PyArrow, NumPy, Typer, BM25S, pytest, Ruff, MyPy, OCI containers, and Runpod pods.

## Global Constraints

- Treat this repository as an experiment: prefer the smallest runnable decision test while preserving metric validity, leakage control, reproducibility, privacy, and cost evidence.
- Pin the corpus, queries, and qrels to the revisions in `docs/plans/2026-08-15-retrieval-pilot-design.md`.
- Split the 50 underlying numeric query IDs into 30 development and 20 holdout IDs by sorting `SHA256("mast-2026-pilot-v1:" + decimal_qid)`; never split language variants independently.
- Do not inspect holdout metrics until one full-corpus final configuration has been selected.
- Keep decrypted queries, translated plaintext, corpus data, embeddings, indexes, model caches, and raw logs private and untracked.
- Retain every embedding model's full vector dimensionality. Do not silently truncate model inputs or passages.
- Use exact passage search during shard screening and fixed unique-document candidate budgets across chunk sizes.
- Use native macro evidence Recall@10/50/100 as the primary selection signal; treat `oracle_en` as diagnostic only.
- Pin model/tokenizer revisions and preserve each model card's instruction, prefix, pooling, and normalization behavior.
- Do not provision paid GPUs until fixture tests and a representative performance sample pass.
- Cap the initial Runpod spend at $12 and configure automatic pod termination.
- Do not publish or expose any service.

---

## File map

| Path | Responsibility |
| --- | --- |
| `pyproject.toml`, `uv.lock` | Reproducible local and GPU dependencies and CLI entrypoint |
| `.gitignore` | Exclude private/large artifacts and tool caches |
| `configs/pilot.toml` | Dataset revisions, split seed, chunk grid, candidate budgets, and artifact root |
| `configs/models.toml` | Model IDs and behavior required by each adapter |
| `src/mast_retrieval/types.py` | Immutable records shared across modules |
| `src/mast_retrieval/config.py` | Strict TOML parsing and validation |
| `src/mast_retrieval/privacy.py` | Canary-compatible in-memory decryption and safe hashing/logging |
| `src/mast_retrieval/data.py` | Revision-pinned source download, validation, qrels, and streaming corpus access |
| `src/mast_retrieval/queries.py` | Query deduplication, paired conditions, and deterministic qid split |
| `src/mast_retrieval/chunking.py` | Deterministic package-backed semantic passage spans |
| `src/mast_retrieval/metrics.py` | Evidence/gold metrics and qid-cluster bootstrap |
| `src/mast_retrieval/retrieval.py` | Exact search, adaptive unique-document collection, and document aggregation |
| `src/mast_retrieval/models/base.py` | Embedding and reranker protocols |
| `src/mast_retrieval/models/hf_embedding.py` | Revision-pinned Hugging Face embedding adapters |
| `src/mast_retrieval/models/qwen_reranker.py` | Qwen3 reranker adapter and input-limit checks |
| `src/mast_retrieval/embedding.py` | Batched/resumable passage and query embedding artifacts |
| `src/mast_retrieval/translation.py` | Frozen NLLB translation condition and obfuscated-at-rest output |
| `src/mast_retrieval/lexical.py` | English/MT-English BM25 controls |
| `src/mast_retrieval/reranking.py` | Fixed candidate-set reranking and document score aggregation |
| `src/mast_retrieval/manifest.py` | Immutable run manifests, hashes, timings, hardware, and cost |
| `src/mast_retrieval/experiment.py` | Stage gates, dominance rules, and holdout lock |
| `src/mast_retrieval/reporting.py` | Sanitized aggregate tables and Markdown report |
| `src/mast_retrieval/cli.py` | Terminal-facing commands for every stage |
| `tests/` | Unit and integration fixtures mirroring package modules |
| `containers/Dockerfile.gpu` | Reproducible CUDA batch image using the lock file |
| `scripts/runpod_job.sh` | One-stage pod entrypoint with failure-safe artifact copy and teardown marker |

## Task 1: Bootstrap the package, strict configuration, and core records

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `configs/pilot.toml`
- Create: `configs/models.toml`
- Create: `src/mast_retrieval/__init__.py`
- Create: `src/mast_retrieval/types.py`
- Create: `src/mast_retrieval/config.py`
- Create: `src/mast_retrieval/cli.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `ExperimentConfig`, `load_config(path: Path) -> ExperimentConfig`, `Document`, `QueryRecord`, `Passage`, `ScoredPassage`, `RankedDocument`, and the `mast-retrieval` CLI.
- Consumes: no earlier application code.

- [ ] **Step 1: Write failing configuration tests**

```python
def test_load_config_rejects_holdout_access_during_screening(tmp_path: Path) -> None:
    path = write_config(tmp_path, stage="shard_screen", allow_holdout=True)
    with pytest.raises(ValueError, match="holdout is locked"):
        load_config(path)


def test_candidate_budgets_are_ordered(tmp_path: Path) -> None:
    path = write_config(tmp_path, candidate_docs=100, retrieved_docs=50)
    with pytest.raises(ValueError, match="retrieved_docs"):
        load_config(path)
```

- [ ] **Step 2: Run the tests and confirm the package is absent**

Run: `uv run pytest tests/test_config.py -v`  
Expected: FAIL because `mast_retrieval.config` does not exist.

- [ ] **Step 3: Add the package metadata and locked dependency groups**

Define Python `>=3.12,<3.13`, the `mast-retrieval = "mast_retrieval.cli:app"` entrypoint, runtime dependencies, and `dev` dependencies for pytest, Ruff, and MyPy. Run `uv lock` and commit `uv.lock`.

- [ ] **Step 4: Add immutable shared records**

```python
@dataclass(frozen=True, slots=True)
class Document:
    docid: str
    text: str
    url: str


@dataclass(frozen=True, slots=True)
class QueryRecord:
    qid: str
    source_qid: str
    language: str
    condition: Literal["native", "mt_en", "oracle_en"]
    text: str
    text_sha256: str


@dataclass(frozen=True, slots=True)
class Passage:
    passage_id: str
    docid: str
    ordinal: int
    start_char: int
    end_char: int
    text: str
    text_sha256: str


@dataclass(frozen=True, slots=True)
class ScoredPassage:
    passage: Passage
    score: float


@dataclass(frozen=True, slots=True)
class RankedDocument:
    docid: str
    score: float
    passages: tuple[ScoredPassage, ...]
```

- [ ] **Step 5: Implement strict TOML loading and cross-field validation**

Reject unknown fields, invalid revision hashes, duplicate chunk sizes, non-12.5% overlaps, candidate budgets below reranking budgets, and holdout access outside the `final_holdout` stage.

- [ ] **Step 6: Add safe defaults to configuration files**

Set `artifact_root = "artifacts/private"`, `retrieved_unique_docs = 200`, `rerank_unique_docs = 100`, `passages_per_document = 2`, chunk pairs `[[512,64],[1024,128],[2048,256],[4096,512]]`, and the five pinned source revisions from the design.

- [ ] **Step 7: Run static and unit checks**

Run: `uv run ruff check . && uv run mypy src && uv run pytest tests/test_config.py -v`  
Expected: all checks pass.

- [ ] **Step 8: Commit the independently usable skeleton**

```bash
git add pyproject.toml uv.lock .gitignore configs src/mast_retrieval tests/test_config.py
git commit -m "build: bootstrap retrieval experiment package"
```

## Task 2: Acquire and validate pinned data without leaking plaintext

**Files:**
- Create: `src/mast_retrieval/privacy.py`
- Create: `src/mast_retrieval/data.py`
- Create: `tests/test_privacy.py`
- Create: `tests/test_data.py`
- Modify: `src/mast_retrieval/cli.py`

**Interfaces:**
- Consumes: `ExperimentConfig` from Task 1.
- Produces: `decrypt_string(ciphertext_b64: str, canary: str) -> str`, `safe_sha256(text: str) -> str`, `prepare_sources(config) -> SourceManifest`, `iter_documents(manifest) -> Iterator[Document]`, and `load_qrels(manifest, kind) -> dict[str, frozenset[str]]`.

- [ ] **Step 1: Write failing privacy tests using synthetic ciphertext only**

```python
def test_decrypt_round_trip_does_not_log_plaintext(caplog: pytest.LogCaptureFixture) -> None:
    ciphertext = encrypt_for_test("secret query", "test-canary")
    assert decrypt_string(ciphertext, "test-canary") == "secret query"
    assert "secret query" not in caplog.text
```

- [ ] **Step 2: Write failing source-validation tests**

Test rejection of a wrong Hub revision, wrong shard SHA-256, duplicate `docid`, malformed four-column qrels, and qrels referencing a missing query ID.

- [ ] **Step 3: Confirm tests fail for missing modules**

Run: `uv run pytest tests/test_privacy.py tests/test_data.py -v`  
Expected: FAIL on missing imports.

- [ ] **Step 4: Implement canary-compatible XOR decryption and safe logging**

Return plaintext only to the caller; logs and manifests may contain ciphertext hashes, plaintext hashes, lengths, language, and qid but never plaintext.

- [ ] **Step 5: Implement revision-pinned downloads and validation**

Use `huggingface_hub.snapshot_download(..., revision=...)` and a commit-pinned GitHub raw URL. Validate path, byte count, SHA-256, schema, row count, unique IDs, and qrel coverage before writing `source-manifest.json`.

- [ ] **Step 6: Add the data preparation command**

Run contract:

```bash
mast-retrieval prepare-sources --config configs/pilot.toml
```

Expected output contains only counts, revision hashes, artifact paths, and validation status.

- [ ] **Step 7: Run tests and a metadata-only live smoke check**

Run: `uv run pytest tests/test_privacy.py tests/test_data.py -v` and then `uv run mast-retrieval prepare-sources --config configs/pilot.toml --metadata-only`  
Expected: tests pass; live check resolves exactly the pinned revisions without downloading model weights.

- [ ] **Step 8: Commit data preparation**

```bash
git add src/mast_retrieval/privacy.py src/mast_retrieval/data.py src/mast_retrieval/cli.py tests/test_privacy.py tests/test_data.py
git commit -m "feat: validate pinned benchmark sources"
```

## Task 3: Build paired query conditions and freeze the qid split

**Files:**
- Create: `src/mast_retrieval/queries.py`
- Create: `tests/test_queries.py`
- Modify: `src/mast_retrieval/cli.py`

**Interfaces:**
- Consumes: encrypted query rows and `decrypt_string` from Task 2.
- Produces: `qid_partition(qids, seed) -> QueryPartition`, `build_query_catalog(...) -> QueryCatalog`, and `QueryCatalog.iter_condition(condition, partition) -> Iterator[QueryRecord]`.

- [ ] **Step 1: Write the deterministic split tests**

```python
def test_split_is_by_qid_and_keeps_languages_together() -> None:
    catalog = synthetic_catalog(qids=range(50), languages=("en", "de", "hi"))
    partition = qid_partition(catalog.qids, "mast-2026-pilot-v1")
    assert len(partition.development) == 30
    assert len(partition.holdout) == 20
    assert partition.development.isdisjoint(partition.holdout)
    assert all(catalog.rows_for(qid) for qid in partition.development)
```

- [ ] **Step 2: Write tests for cross-track deduplication and oracle isolation**

Require identical Bengali/Hindi/Tamil duplicates to collapse, conflicting duplicates to fail, 1,050 unique records from the live metadata fixture, and an exception when `oracle_en` is requested as native text.

- [ ] **Step 3: Run the tests to establish failure**

Run: `uv run pytest tests/test_queries.py -v`  
Expected: FAIL because `mast_retrieval.queries` is absent.

- [ ] **Step 4: Implement the hash-sorted qid partition**

```python
ordered = sorted(qids, key=lambda qid: sha256(f"{seed}:{qid}".encode()).digest())
return QueryPartition(frozenset(ordered[:30]), frozenset(ordered[30:]))
```

- [ ] **Step 5: Implement the in-memory paired catalog**

Decrypt only when yielding a model input. Store language, numeric qid, source dataset, ciphertext hash, plaintext hash, and condition provenance. Refuse to serialize a `QueryRecord.text` field.

- [ ] **Step 6: Add `prepare-queries` and persist the locked split**

Run: `uv run mast-retrieval prepare-queries --config configs/pilot.toml`  
Expected: write `query-manifest.json` and `qid-partition.json` without plaintext.

- [ ] **Step 7: Run tests and verify no plaintext enters git-visible output**

Run: `uv run pytest tests/test_queries.py -v && ! rg -n '"(text|plaintext|query_text)"\s*:' artifacts/private/query-manifest.json`  
Expected: tests pass and the untracked manifest contains no plaintext-bearing field.

- [ ] **Step 8: Commit query handling**

```bash
git add src/mast_retrieval/queries.py src/mast_retrieval/cli.py tests/test_queries.py
git commit -m "feat: freeze paired multilingual query splits"
```

## Task 4: Implement canonical package-backed semantic passage construction

**Files:**
- Create: `src/mast_retrieval/chunking.py`
- Create: `tests/test_chunking.py`
- Modify: `src/mast_retrieval/cli.py`

**Interfaces:**
- Consumes: `Document`, `Passage`, and the revision-pinned Qwen3 tokenizer.
- Produces: `chunk_document(document, tokenizer, spec) -> tuple[Passage, ...]`, `validate_passage_coverage(document, passages) -> None`, and a passage Parquet manifest.

- [ ] **Step 1: Write boundary, capacity, and coverage tests**

Cover empty text, one short paragraph, oversized paragraphs, mixed newlines, Unicode scripts, repeated paragraphs, and a passage exactly at the token limit.

```python
def test_long_paragraph_has_overlap_and_complete_coverage(tokenizer: FakeTokenizer) -> None:
    doc = Document("d1", "one two three four five six seven eight", "u")
    passages = chunk_document(doc, tokenizer, ChunkSpec(tokens=4, overlap=1))
    validate_passage_coverage(doc, passages)
    assert [(p.start_char, p.end_char) for p in passages] == [(0, 18), (14, 33), (28, 39)]
```

- [ ] **Step 2: Run the tests and confirm failure**

Run: `uv run pytest tests/test_chunking.py -v`  
Expected: FAIL on missing chunking functions.

- [ ] **Step 3: Implement deterministic canonical spans**

Pin `semantic-text-splitter==0.32.0` and construct it from Qwen3's Hugging Face tokenizer. Use sequential `chunk_indices()` calls so the chunking process does not create the package's parallel batch thread pool. The library owns paragraph, Unicode sentence, word, grapheme, and hard-boundary selection. Passage IDs are `SHA256(docid + start_char + end_char + text_sha256)`.

- [ ] **Step 4: Add invariant checks**

Assert monotonic offsets, no uncovered non-whitespace source region, stable output across repeated runs, and no passage above the target before model-specific prefixes. Configured overlap is a semantic maximum target rather than an exact postcondition; persist the realized overlap distribution.

- [ ] **Step 5: Add the chunk CLI**

```bash
mast-retrieval chunk --config configs/pilot.toml --shard 0000 --tokens 1024
```

Write Parquet with passage metadata and text only under `artifacts/private`; the tracked manifest contains hashes and counts only.

- [ ] **Step 6: Run unit tests and a 20-document deterministic smoke test**

Run the command twice and compare passage-manifest hashes.  
Expected: identical hashes and zero truncation/coverage failures.

- [ ] **Step 7: Commit passage construction**

```bash
git add src/mast_retrieval/chunking.py src/mast_retrieval/cli.py tests/test_chunking.py
git commit -m "feat: add deterministic passage construction"
```

## Task 5: Implement qrels, document aggregation, and trustworthy metrics

**Files:**
- Create: `src/mast_retrieval/metrics.py`
- Create: `src/mast_retrieval/retrieval.py`
- Create: `tests/test_metrics.py`
- Create: `tests/test_retrieval.py`

**Interfaces:**
- Consumes: `ScoredPassage`, `RankedDocument`, evidence/gold qrels.
- Produces: `collect_unique_documents(search_more, target)`, `aggregate_documents(passages, max_passages)`, `recall_at_k`, `ndcg_at_k`, and `cluster_bootstrap`.

- [ ] **Step 1: Write failing adaptive-candidate tests**

```python
def test_retrieval_expands_until_unique_document_budget() -> None:
    pages = [[sp("d1", 9), sp("d1", 8)], [sp("d2", 7), sp("d3", 6)]]
    result = collect_unique_documents(iter(pages).__next__, target=3)
    assert [d.docid for d in result] == ["d1", "d2", "d3"]
```

Also test maximum passage scoring, top-two retained passages, deterministic `docid` ties, exhaustion below budget, and no fixed passage cutoff.

- [ ] **Step 2: Write failing metric tests with hand-calculated answers**

Use fixtures where Recall@2 is `2/3`, nDCG@3 has a known binary value, a query has no labels, and evidence/gold qrels differ. Test bootstrap resampling by qid cluster rather than language row.

- [ ] **Step 3: Run tests and confirm failure**

Run: `uv run pytest tests/test_retrieval.py tests/test_metrics.py -v`  
Expected: FAIL on missing modules.

- [ ] **Step 4: Implement pure document aggregation and metrics**

Define zero-positive queries as excluded with an explicit coverage counter, not as zero recall. For this benchmark, assert all evaluated qids have positives.

- [ ] **Step 5: Implement deterministic qid-cluster bootstrap**

Use a configured seed, sample qids with replacement, include all language rows belonging to each sampled qid, and report percentile 95% intervals with the replicate count in output.

- [ ] **Step 6: Run tests plus mutation-oriented edge cases**

Run: `uv run pytest tests/test_retrieval.py tests/test_metrics.py -v`  
Expected: all tests pass, including a test that would fail if fixed top-200 passages replaced fixed unique documents.

- [ ] **Step 7: Commit the evaluation kernel**

```bash
git add src/mast_retrieval/metrics.py src/mast_retrieval/retrieval.py tests/test_metrics.py tests/test_retrieval.py
git commit -m "feat: add fair document retrieval metrics"
```

## Task 6: Add revision-pinned embedding adapters and resumable exact search

**Files:**
- Create: `src/mast_retrieval/models/__init__.py`
- Create: `src/mast_retrieval/models/base.py`
- Create: `src/mast_retrieval/models/hf_embedding.py`
- Create: `src/mast_retrieval/embedding.py`
- Create: `tests/models/test_hf_embedding.py`
- Create: `tests/test_embedding.py`
- Modify: `src/mast_retrieval/cli.py`

**Interfaces:**
- Consumes: passage Parquet, in-memory `QueryRecord`, and model definitions from `configs/models.toml`.
- Produces: `EmbeddingModel.embed_queries`, `EmbeddingModel.embed_passages`, `embed_shards(...) -> EmbeddingManifest`, and `exact_search(...) -> Iterator[ScoredPassage]`.

- [ ] **Step 1: Write protocol and fake-adapter tests**

```python
FloatArray: TypeAlias = NDArray[np.float32]


class EmbeddingModel(Protocol):
    dimension: int
    max_input_tokens: int
    def embed_queries(self, texts: Sequence[str]) -> FloatArray: ...
    def embed_passages(self, texts: Sequence[str]) -> FloatArray: ...
```

Test separate query/document formatting, full configured dimension, normalization, finite values, stable row order, and rejection when formatted input exceeds context.

- [ ] **Step 2: Write resumability tests**

Simulate interruption after two batches, verify atomic batch files, resume without recomputing finished batches, and reject resume when model revision or passage-manifest hash differs.

- [ ] **Step 3: Run tests and confirm failure**

Run: `uv run pytest tests/models/test_hf_embedding.py tests/test_embedding.py -v`  
Expected: FAIL on missing model modules.

- [ ] **Step 4: Implement the generic Hugging Face adapter**

Read model behavior from the registry, pass `revision=` to tokenizer/model loading, apply the declared prompt/prefix and pooling, assert post-format token length, and return full-dimensional float32 NumPy arrays.

- [ ] **Step 5: Implement batched atomic embedding artifacts**

Write each batch to a temporary file, fsync, rename atomically, then update a manifest containing row range, vector shape, dtype, checksum, elapsed time, peak memory, and device.

- [ ] **Step 6: Implement batched exact inner-product search**

Stream vector batches, compute scores with Torch, retain a growing top-k heap per query, and support increasing depth for `collect_unique_documents`. Validate normalized vectors before interpreting inner product as cosine.

- [ ] **Step 7: Add model smoke and embed commands**

```bash
mast-retrieval model-smoke --config configs/pilot.toml --model qwen3-embedding-8b
mast-retrieval embed --config configs/pilot.toml --model qwen3-embedding-8b --tokens 1024 --shard 0000
```

- [ ] **Step 8: Run fake-model integration tests**

Run: `uv run pytest tests/models/test_hf_embedding.py tests/test_embedding.py -v`  
Expected: exact retrieval returns the known relevant document and all truncation/resume guards pass.

- [ ] **Step 9: Commit embedding and exact search**

```bash
git add configs/models.toml src/mast_retrieval/models src/mast_retrieval/embedding.py src/mast_retrieval/cli.py tests/models tests/test_embedding.py
git commit -m "feat: add pinned embedding and exact search pipeline"
```

## Task 7: Add frozen translation and lexical controls

**Files:**
- Create: `src/mast_retrieval/translation.py`
- Create: `src/mast_retrieval/lexical.py`
- Create: `tests/test_translation.py`
- Create: `tests/test_lexical.py`
- Modify: `src/mast_retrieval/queries.py`
- Modify: `src/mast_retrieval/cli.py`

**Interfaces:**
- Consumes: native `QueryRecord`, passage text, qid partition.
- Produces: `translate_catalog(...) -> TranslationManifest`, `iter_mt_queries(...)`, and `BM25Index.search(query, k) -> tuple[ScoredPassage, ...]`.

- [ ] **Step 1: Write translation provenance and isolation tests**

Require an explicit source language code for every language, deterministic decoding, obfuscated-at-rest output, hashes in the manifest, no plaintext logs, and failure rather than oracle fallback.

- [ ] **Step 2: Write BM25 tests**

Test English tokenization, deterministic scores, document aggregation through the same retrieval kernel, and condition labeling for `mt_en`, `oracle_en`, and weak `native` controls.

- [ ] **Step 3: Run tests and confirm failure**

Run: `uv run pytest tests/test_translation.py tests/test_lexical.py -v`  
Expected: FAIL on missing modules.

- [ ] **Step 4: Implement the revision-pinned NLLB adapter**

Use deterministic beam decoding, an explicit 21-language mapping, a maximum output guard, and the same reversible canary-compatible obfuscation for private cached translations. Persist only hashes and metadata in tracked reports.

- [ ] **Step 5: Implement BM25S indexing and shared document aggregation**

Index canonical passages, adaptively collect fixed unique-document budgets, and reuse `aggregate_documents` and the metric functions rather than maintaining a second evaluation path.

- [ ] **Step 6: Add commands and run tests**

```bash
mast-retrieval translate --config configs/pilot.toml --partition development
mast-retrieval bm25 --config configs/pilot.toml --condition mt_en --partition development
```

Expected: tests pass and CLI output contains no query plaintext.

- [ ] **Step 7: Commit translation and lexical controls**

```bash
git add src/mast_retrieval/translation.py src/mast_retrieval/lexical.py src/mast_retrieval/queries.py src/mast_retrieval/cli.py tests/test_translation.py tests/test_lexical.py
git commit -m "feat: add translation and lexical baselines"
```

## Task 8: Add staged cross-encoder-style reranking

**Files:**
- Create: `src/mast_retrieval/models/qwen_reranker.py`
- Create: `src/mast_retrieval/reranking.py`
- Create: `tests/models/test_qwen_reranker.py`
- Create: `tests/test_reranking.py`
- Modify: `src/mast_retrieval/cli.py`

**Interfaces:**
- Consumes: top 100 `RankedDocument` candidates with at most two passages and the exact retrieval query condition.
- Produces: `Reranker.score_pairs(query, passages) -> FloatArray` and `rerank_documents(...) -> tuple[RankedDocument, ...]`.

- [ ] **Step 1: Write query-condition and token-limit tests**

Test that native candidates receive native text, MT candidates receive the cached translation, oracle runs remain diagnostic, and formatted inputs exceeding the model limit fail before inference.

- [ ] **Step 2: Write aggregation and metric-ceiling tests**

```python
def test_reranking_changes_order_not_candidate_recall() -> None:
    before = candidate_fixture()
    after = rerank_documents(before, FakeReranker())
    assert {d.docid for d in before} == {d.docid for d in after}
    assert recall_at_k(before, QRELS, 100) == recall_at_k(after, QRELS, 100)
```

- [ ] **Step 3: Run tests and confirm failure**

Run: `uv run pytest tests/models/test_qwen_reranker.py tests/test_reranking.py -v`  
Expected: FAIL on missing reranker modules.

- [ ] **Step 4: Implement Qwen3 reranker adapters**

Support the 0.6B and 4B model registry entries, pin revisions, reproduce official prompt formatting, score batches, and record actual input-token distributions and throughput.

- [ ] **Step 5: Implement max-passage document reranking**

Score no more than two passages for each of exactly 100 candidate documents, choose the maximum passage score, and break score ties by `docid`.

- [ ] **Step 6: Add and test the rerank command**

```bash
mast-retrieval rerank --config configs/pilot.toml --run-id RUN_ID --model qwen3-reranker-0.6b
```

Expected: the fixture changes Recall@10/nDCG@10 while candidate Recall@100 remains identical.

- [ ] **Step 7: Commit reranking**

```bash
git add src/mast_retrieval/models/qwen_reranker.py src/mast_retrieval/reranking.py src/mast_retrieval/cli.py tests/models/test_qwen_reranker.py tests/test_reranking.py
git commit -m "feat: add fixed-candidate reranking"
```

## Task 9: Add immutable manifests, stage gates, and sanitized reporting

**Files:**
- Create: `src/mast_retrieval/manifest.py`
- Create: `src/mast_retrieval/experiment.py`
- Create: `src/mast_retrieval/reporting.py`
- Create: `tests/test_manifest.py`
- Create: `tests/test_experiment.py`
- Create: `tests/test_reporting.py`
- Modify: `src/mast_retrieval/cli.py`

**Interfaces:**
- Consumes: source, query, passage, embedding, retrieval, reranking, timing, hardware, and cost records.
- Produces: content-addressed `RunManifest`, `select_non_dominated(runs)`, holdout lock enforcement, aggregate Parquet/JSON, and sanitized Markdown.

- [ ] **Step 1: Write manifest immutability and privacy tests**

Verify canonical JSON hashing, rejection of a changed upstream hash on resume, required model/container/hardware fields, and a recursive plaintext-field denylist.

- [ ] **Step 2: Write stage-gate and dominance tests**

Require fixture and performance-sample success before `shard_screen`; prevent holdout access before `final_holdout`; retain statistically overlapping configurations; reject a final holdout run with more than one selected configuration.

- [ ] **Step 3: Write reporting tests**

Check per-query then per-language aggregation, resource-tier grouping, qid-cluster intervals, native/MT/oracle labels, shard-screen watermark, full-corpus distinction, and absence of plaintext/corpus fields.

- [ ] **Step 4: Run tests and confirm failure**

Run: `uv run pytest tests/test_manifest.py tests/test_experiment.py tests/test_reporting.py -v`  
Expected: FAIL on missing modules.

- [ ] **Step 5: Implement content-addressed manifests and locks**

Use exclusive file creation for holdout access, store the selected final run ID in the lock, and fail if an existing holdout result is present. Record command, git commit, dirty status, config hash, dependency lock hash, source/model revisions, seeds, timings, GPU-hours, and cost.

- [ ] **Step 6: Implement stage selection and reporting**

Select only on native development evidence recall plus measured cost/latency. Produce aggregate tables without decrypted text and include bootstrap intervals, coverage, candidate ceiling, and limitations.

- [ ] **Step 7: Add orchestration commands**

```bash
mast-retrieval run-stage --config configs/pilot.toml --stage fixture
mast-retrieval report --config configs/pilot.toml --stage shard_screen
```

- [ ] **Step 8: Run all local checks**

Run: `uv run ruff check . && uv run mypy src && uv run pytest -q`  
Expected: all checks pass.

- [ ] **Step 9: Commit orchestration and reporting**

```bash
git add src/mast_retrieval/manifest.py src/mast_retrieval/experiment.py src/mast_retrieval/reporting.py src/mast_retrieval/cli.py tests/test_manifest.py tests/test_experiment.py tests/test_reporting.py
git commit -m "feat: enforce experiment stages and reporting"
```

## Task 10: Package and verify local/Runpod batch execution

**Files:**
- Create: `containers/Dockerfile.gpu`
- Create: `scripts/runpod_job.sh`
- Create: `tests/test_container_contract.py`
- Create: `docs/runbooks/runpod-retrieval.md`

**Interfaces:**
- Consumes: locked package, `mast-retrieval run-stage`, public pinned datasets/models, and private artifact destination.
- Produces: one reproducible batch image and a terminal-friendly pod command with automatic termination.

- [ ] **Step 1: Write the container contract test**

Assert the image runs as a non-root user, installs from `uv.lock --frozen`, accepts only an explicit stage/config/run ID, writes a final manifest checksum, traps termination, and never launches a network listener.

- [ ] **Step 2: Run the contract test and confirm failure**

Run: `uv run pytest tests/test_container_contract.py -v`  
Expected: FAIL because the container files are absent.

- [ ] **Step 3: Create the GPU batch image**

Use a CUDA/PyTorch base selected from the live Runpod-compatible catalog, record its immutable digest in the build manifest, copy `pyproject.toml` and `uv.lock` before source files for cache efficiency, and install with `uv sync --frozen --no-dev`.

- [ ] **Step 4: Implement failure-safe batch execution**

```bash
#!/usr/bin/env bash
set -euo pipefail
trap 'touch "${RUN_ARTIFACT_DIR}/FAILED_OR_INTERRUPTED"' ERR INT TERM
uv run mast-retrieval run-stage --config "${PILOT_CONFIG}" --stage "${PILOT_STAGE}" --run-id "${PILOT_RUN_ID}"
sha256sum "${RUN_ARTIFACT_DIR}/run-manifest.json" > "${RUN_ARTIFACT_DIR}/VERIFIED.sha256"
```

Use task-specific environment names and validate every required path before execution.

- [ ] **Step 5: Verify Runpod authentication and live GPU price/availability read-only**

Run: `runpodctl user` and `runpodctl gpu list`  
Expected: authenticated account details and current 48GB GPU offerings. If authentication fails, stop with the single required login command.

- [ ] **Step 6: Build and test the container locally without a GPU run**

Run the fixture stage inside the image, inspect the manifest, and scan the image/run logs for decrypted query text, credentials, listeners, and unexpected tracked artifacts.

- [ ] **Step 7: Run a Framework ROCm container smoke benchmark when compatible**

Verify GPU access first, then run only the fake-model fixture and one small real-model batch. Record measured compatibility and throughput; do not install system packages or pull additional unusually large models without explicit authorization.

- [ ] **Step 8: Provision one automatically terminating Runpod smoke pod**

Choose the cheapest available suitable 48GB GPU, set a short terminate-after timestamp, run a real multilingual query/passage batch, copy back and verify the manifest, then remove the pod. Do not proceed to parallel jobs if the real request fails or the projected run exceeds $12.

- [ ] **Step 9: Document exact verified commands and teardown**

The runbook must include image digest, pod command, artifact transfer, manifest verification, live price, projected cost, actual smoke cost, and removal command.

- [ ] **Step 10: Commit deployment assets**

```bash
git add containers/Dockerfile.gpu scripts/runpod_job.sh tests/test_container_contract.py docs/runbooks/runpod-retrieval.md
git commit -m "build: add reproducible GPU batch execution"
```

## Task 11: Execute the staged experiment and record the decision

**Files:**
- Create: `reports/retrieval-pilot-results.md`
- Create: `reports/retrieval-pilot-results.json`
- Create: `reports/manifests/`
- Modify: `docs/plans/2026-08-15-retrieval-pilot-design.md`

**Interfaces:**
- Consumes: all commands and gates from Tasks 1–10.
- Produces: sanitized aggregate evidence, selected final configuration, full-corpus holdout result, measured latency/cost, and explicit limitations.

- [ ] **Step 1: Run the complete local verification gate**

Run: `uv run ruff check . && uv run mypy src && uv run pytest -q`  
Expected: all checks pass before any paid compute.

- [ ] **Step 2: Run and review the representative performance sample**

Sample 100–500 documents stratified across short, median, long, extreme-length, positive, and distractor cases. Record token counts, passage counts, embedding throughput, reranking pairs/sec, peak memory, projected GPU-hours, and projected dollars.

- [ ] **Step 3: Enforce the $12 cost gate**

If the sum of projected paid jobs exceeds $12, stop and present the measured projection for approval. Otherwise create automatically terminating independent single-GPU jobs for the approved shard stages.

- [ ] **Step 4: Run the Qwen3 chunk sweep on 30 development qids**

Execute 512/64, 1,024/128, 2,048/256, and 4,096/512. Confirm identical canonical source spans across models, full vector dimensions, zero truncation, fixed unique-document budgets, and shard-screen watermarks.

- [ ] **Step 5: Select two non-dominated chunk sizes**

Use native macro evidence recall with qid-cluster intervals plus measured time/index/latency. Persist the selection input and deterministic decision in a content-addressed run manifest.

- [ ] **Step 6: Run the embedding-model sweep**

Run Qwen3-Embedding-8B, Harrier-OSS-v1-0.6B, Octen-Embedding-8B, and the Indic-only qwen-indic-v1 scope on the two selected sizes. If Octen fails its preflight, record the evidence and replace it with `codefuse-ai/F2LLM-v2-8B` only after verifying that model's multilingual coverage, license, model card, and exact Hub revision.

- [ ] **Step 7: Run translation and lexical comparisons**

Compare `native`, frozen `mt_en`, diagnostic `oracle_en`, and labeled BM25 controls without using oracle text in native/MT runs.

- [ ] **Step 8: Rerank only the retrieval finalists**

Run Qwen3-Reranker-0.6B and 4B on exactly 100 unique documents and at most two passages per document. Verify candidate Recall@100 is unchanged and report Recall@10/50 and nDCG@10 deltas.

- [ ] **Step 9: Confirm finalists on the full 100K corpus development set**

Re-embed the full corpus for finalists, restore all distractors, compare development metrics, and select exactly one final system without reading holdout results.

- [ ] **Step 10: Evaluate the holdout exactly once**

Create the exclusive holdout lock, run the selected full-corpus configuration on the 20 holdout qids and all language variants, and preserve the immutable manifest and aggregate metrics.

- [ ] **Step 11: Produce and verify the sanitized report**

The report must separate shard screening from full-corpus holdout, identify verified facts/inferences/unknowns, report confidence intervals and search efficiency, show the quality/cost frontier, and contain no decrypted queries, corpus passages, credentials, or raw logs.

- [ ] **Step 12: Mark the design status and commit results**

```bash
git add reports docs/plans/2026-08-15-retrieval-pilot-design.md
git commit -m "exp: report multilingual retrieval pilot"
```

Do not add private artifacts or model/index files.

## Final verification checklist

- [ ] `uv run ruff check .`, `uv run mypy src`, and `uv run pytest -q` pass from a clean checkout.
- [ ] Every source/model/container revision and artifact checksum appears in manifests.
- [ ] No plaintext benchmark query or corpus passage appears in tracked files or sanitized logs.
- [ ] The 30/20 qid partition was frozen before relevance-aware work and holdout was opened once.
- [ ] All chunk/model comparisons use fixed unique-document budgets.
- [ ] Shard results are labeled as positive-enriched screening results.
- [ ] Final metrics come from the complete corpus and untouched holdout.
- [ ] Runpod resources are terminated and actual cost is recorded.
- [ ] `git status --short` contains no unexpected files.

## Spec coverage self-review

- Dataset pinning, identity, privacy, and qrel validation: Tasks 2–3.
- Leakage-resistant qid split and oracle isolation: Tasks 3 and 9.
- Four chunk sizes, canonical boundaries, overlap, no truncation/dimension reduction: Tasks 4 and 6.
- General, efficient, leaderboard, and Indic model screening: Tasks 6 and 11.
- Native, MT-English, oracle-English, and BM25 conditions: Task 7.
- Adaptive unique-document candidates and document-level metrics: Task 5.
- Separate 0.6B/4B reranking on finalists: Task 8.
- Clustered intervals, efficiency, cost, and sanitized reporting: Task 9.
- Local/Runpod portability, real-request verification, cap, and teardown: Task 10.
- Shard screening, full-corpus confirmation, and one holdout evaluation: Task 11.
