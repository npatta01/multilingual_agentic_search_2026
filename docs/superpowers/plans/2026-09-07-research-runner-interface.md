# Research Runner Interface Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace direct use of raw-RAG experiment scripts with one supported, language-agnostic `ResearchRunner` package interface and matching `mast-retrieval research` CLI.

**Architecture:** Add a `mast_retrieval.research` deep module whose public surface is `ResearchRunner`, `ResearchPreflight`, and `ResearchRunResult`. Internally, strict configuration/query selection, a lazy full-corpus retrieval adapter, cached grounded answer generation, and immutable private artifacts stay behind that interface. The first milestone implements only `mode = "raw_rag"`; historical scripts remain reproducibility artifacts and are never imported by the package.

**Tech Stack:** Python 3.12, `msgspec`, `tomllib`, Typer, NumPy, Transformers, existing Qwen retrieval/reranking adapters, existing `ArtifactStore`/LLM cache, pytest, Ruff, mypy.

**Spec:** `docs/superpowers/specs/2026-09-07-research-runner-interface-design.md`

## Global Constraints

- Search every selected untouched original query at least once.
- The initial implementation supports only `mode = "raw_rag"`.
- Select queries by exactly one of `queries.language` or `queries.qids`.
- Use the pinned Qwen3-Embedding-8B and Qwen3-Reranker-0.6B revisions from the spec.
- Retrieve 500 distinct documents, retain at most 8 passages per document, rerank 500 passages, and expose the best 100 passages to generation.
- Generate English answers with pinned `openai/gpt-5.6-sol-20260709`, using only supplied corpus evidence and validated passage handles.
- Do not add researcher models to the raw-RAG configuration. The later document-recovery mode will expose separate `main_researcher` and `subresearcher` fields, initially pinning both to `openai/gpt-5.6-luna-20260709`; Sol remains the final-answer model.
- Do not add parametric knowledge, live web, translation, BM25, lexical fusion, or agentic follow-up.
- Keep query text, raw passages, generated answers, provider responses, and traces in ignored private locations only.
- Do not add `max_model_cost_usd` or another spend-limit field to the research TOML. Preflight computes and records the conservative bound; run uses that bound internally.
- Preserve unrelated untracked dstack configurations and transport-probe artifacts.

---

### Task 1: Strict research configuration

**Files:**
- Create: `src/mast_retrieval/research/__init__.py`
- Create: `src/mast_retrieval/research/config.py`
- Create: `configs/research/native-control.toml`
- Create: `tests/research/test_config.py`

**Interfaces:**
- Produces: `QuerySelector(language: str | None, qids: tuple[str, ...])`
- Produces: `ResearchConfig` with `mode`, `queries`, retrieval/model/reranking/answer/artifact records.
- Produces: `load_research_config(path: Path) -> ResearchConfig`.
- Consumes later: every later task imports this validated immutable configuration; no later module parses TOML directly.

- [ ] **Step 1: Write failing tests for the retained configuration**

```python
def test_native_control_config_has_frozen_raw_rag_policy() -> None:
    config = load_research_config(Path("configs/research/native-control.toml"))

    assert config.mode == "raw_rag"
    assert config.queries.language == "en"
    assert config.queries.qids == ()
    assert config.retrieval.original_query_required is True
    assert config.retrieval.candidate_documents == 500
    assert config.retrieval.passages_per_document == 8
    assert config.reranking.candidate_passages == 500
    assert config.reranking.answer_passages == 100
    assert config.models.answer == "openai/gpt-5.6-sol-20260709"
    assert config.answer.allow_live_web is False
    assert config.answer.allow_parametric_knowledge is False
```

- [ ] **Step 2: Run the retained-config test and verify RED**

Run: `uv run pytest -q tests/research/test_config.py::test_native_control_config_has_frozen_raw_rag_policy`

Expected: FAIL because `mast_retrieval.research.config` does not exist.

- [ ] **Step 3: Add selector and fail-closed validation tests**

Use a test helper that writes the complete literal TOML from the spec. Add separate tests proving:

```python
@pytest.mark.parametrize(
    "query_table, message",
    [
        ('language = "en"\nqids = ["en-1"]', "exactly one query selector"),
        ("", "exactly one query selector"),
        ('qids = ["en-1", "en-1"]', "duplicate query ID"),
    ],
)
def test_query_selector_fails_closed(
    tmp_path: Path, query_table: str, message: str
) -> None:
    path = write_research_config(tmp_path, query_table=query_table)
    with pytest.raises(ValueError, match=message):
        load_research_config(path)
```

Also test unknown keys, `mode = "document_recovery"`, mutable model aliases without revisions, `private = false`, `allow_live_web = true`, `allow_parametric_knowledge = true`, and any `max_model_cost_usd` key.

- [ ] **Step 4: Implement immutable configuration records and parser**

In `config.py`, use frozen slotted dataclasses and `tomllib`. Maintain an allowlist for every table and reject unknown/missing fields. Validate qids against `^[a-z]{2,3}-[^\s]+$`, revisions against `^[0-9a-f]{40}$`, positive integer depths with consistent ordering, and the pinned model IDs/revisions. Resolve `artifacts.index_inputs` relative to the repository working directory but do not require it to exist during pure config loading.

Expose only `ResearchConfig` and `load_research_config` from `research/__init__.py` at this stage.

- [ ] **Step 5: Create the canonical config without a spend-limit field**

Write `configs/research/native-control.toml` exactly from the approved spec, including:

```toml
[artifacts]
private = true
index_inputs = "artifacts/private/research-input/index-inputs.json"
```

- [ ] **Step 6: Run Task 1 tests and static checks**

Run:

```bash
uv run pytest -q tests/research/test_config.py
uv run ruff check src/mast_retrieval/research tests/research/test_config.py
uv run mypy src/mast_retrieval/research
```

Expected: all pass.

- [ ] **Step 7: Commit Task 1**

```bash
git add src/mast_retrieval/research configs/research/native-control.toml tests/research/test_config.py
git commit -m "feat: add strict research runner config"
```

---

### Task 2: Query selection and result contracts

**Files:**
- Create: `src/mast_retrieval/research/contracts.py`
- Create: `src/mast_retrieval/research/queries.py`
- Create: `tests/research/test_queries.py`
- Create: `tests/research/test_contracts.py`
- Modify: `src/mast_retrieval/research/__init__.py`

**Interfaces:**
- Consumes: `QuerySelector` from Task 1.
- Produces: `SelectedQuery(qid, language, text, text_sha256)`.
- Produces: `load_selected_queries(path, selector) -> tuple[SelectedQuery, ...]`.
- Produces: `ResearchUsage`, `SearchAudit`, `DocumentAudit`, `ResearchCaseResult`, `ResearchPreflight`, and `ResearchRunResult` as frozen `msgspec.Struct` records.

- [ ] **Step 1: Write failing selection tests**

Create a JSONL fixture with `en-2`, `hi-1`, and `en-1` in that physical order. Assert literal outcomes:

```python
def test_language_selection_preserves_source_order(tmp_path: Path) -> None:
    source = write_queries(tmp_path)
    rows = load_selected_queries(source, QuerySelector(language="en", qids=()))
    assert tuple(row.qid for row in rows) == ("en-2", "en-1")
    assert tuple(row.language for row in rows) == ("en", "en")


def test_explicit_qids_follow_configured_order(tmp_path: Path) -> None:
    source = write_queries(tmp_path)
    rows = load_selected_queries(
        source, QuerySelector(language=None, qids=("en-1", "hi-1"))
    )
    assert tuple(row.qid for row in rows) == ("en-1", "hi-1")
```

Add independent tests for duplicate source qids, missing requested qids, empty text, malformed JSON, and a qid whose prefix cannot produce a language.

- [ ] **Step 2: Run selection tests and verify RED**

Run: `uv run pytest -q tests/research/test_queries.py`

Expected: FAIL because the query module and records do not exist.

- [ ] **Step 3: Implement private query loading and deterministic selection**

Parse one JSON object per nonblank line with exactly `qid` and `query`. Derive `language` from the qid prefix, compute SHA-256 over the untouched UTF-8 query, and never normalize or strip the stored query text. Whitespace-only text is invalid. For language selection preserve source order; for explicit qids preserve configured order.

- [ ] **Step 4: Write failing serialization tests for result contracts**

Construct a literal one-case result, round-trip it with `msgspec.json.encode/decode`, and assert that usage includes:

```python
ResearchUsage(
    provider_calls=1,
    cache_hits=0,
    prompt_tokens=100,
    completion_tokens=10,
    latency_ms=250,
    cost_usd=0.01,
    searches=1,
    documents=5,
)
```

Assert that `ResearchCaseResult` requires nonempty qid/answer, unique citations, and a valid evidence status through one exported `validate_case_result` function.

- [ ] **Step 5: Implement and export contracts**

Use `msgspec.Struct(frozen=True)` for serialized records. Keep query text out of every result contract. Export `ResearchRunner` later; for now export the result records and selector types from `research/__init__.py`.

- [ ] **Step 6: Run Task 2 checks and commit**

```bash
uv run pytest -q tests/research/test_queries.py tests/research/test_contracts.py
uv run ruff check src/mast_retrieval/research tests/research
uv run mypy src/mast_retrieval/research
git add src/mast_retrieval/research tests/research
git commit -m "feat: add research query and result contracts"
```

---

### Task 3: Full-corpus raw retrieval adapter

**Files:**
- Create: `src/mast_retrieval/research/raw_retrieval.py`
- Create: `tests/research/test_raw_retrieval.py`

**Interfaces:**
- Consumes: `SelectedQuery`, retrieval/reranking settings, and private `index_inputs`.
- Produces: `RankedEvidence(qid, question_sha256, retrieved_docids, passages, search_audit)`.
- Produces: `FullCorpusRawRetriever.search(query: SelectedQuery) -> RankedEvidence`.
- Preserves: existing query-embedding cache and Qwen Transformers runtime behavior.

- [ ] **Step 1: Write failing pure ranking tests**

Build literal `ScoredPassage` fixtures spanning six documents, including multiple passages in one document. Test an internal pure function through its consumer-visible `RankedEvidence`:

```python
def test_build_ranked_evidence_enforces_document_and_passage_caps() -> None:
    result = rank_evidence(
        query=QUERY,
        dense_candidates=CANDIDATES,
        reranker=FixedScores(...),
        candidate_documents=3,
        passages_per_document=2,
        candidate_passages=4,
        answer_passages=3,
    )
    assert result.retrieved_docids == ("d1", "d2", "d3")
    assert tuple(row.passage.docid for row in result.passages) == (
        "d2", "d1", "d3"
    )
```

Add tests proving the untouched query text is passed byte-for-byte to dense retrieval, passage ties are deterministic, duplicate passage IDs fail, and insufficient candidate depth fails rather than silently shrinking the configured boundary.

- [ ] **Step 2: Run raw-retrieval tests and verify RED**

Run: `uv run pytest -q tests/research/test_raw_retrieval.py`

Expected: FAIL because `raw_retrieval` does not exist.

- [ ] **Step 3: Implement the lazy full-corpus runtime behind the new interface**

Use the existing package-level embedding, model-runtime, and reranking helpers
to reproduce the behavior currently recorded by `LocalFullCorpusRuntime` in
`scripts/run_fixed500_english_regression.py` inside `FullCorpusRawRetriever`:

- validate the seven-shard index-input manifest;
- lazily load passages and embedding matrices;
- load/query the existing `QueryEmbeddingCache`;
- resolve `auto`, CPU, CUDA, ROCm-through-PyTorch, and MPS using existing runtime helpers;
- execute exact normalized dense scoring;
- group the top distinct documents with the configured passage cap;
- rerank the configured passage boundary with `QwenReranker`; and
- return a typed `RankedEvidence` plus measured retrieval/reranking latency.

Do not copy BM25 or staged candidate-policy code into this adapter.
Do not modify or import the historical runner; its code hash remains part of
the recorded experiment identity.

- [ ] **Step 4: Add parity fixtures for the historical retrieval boundary**

Add literal scored-passage fixtures that reproduce the document grouping,
passage caps, tie ordering, and answer-passage boundary exercised by the
historical fixed-500 tests. Assert the new package adapter produces the same
ordered identifiers without sharing implementation helpers with the historical
runner.

- [ ] **Step 5: Run retrieval and historical regression tests**

```bash
uv run pytest -q tests/research/test_raw_retrieval.py tests/test_fixed500_english_regression.py tests/test_agentic_search.py
uv run ruff check src/mast_retrieval/research/raw_retrieval.py tests/research/test_raw_retrieval.py
uv run mypy src/mast_retrieval/research/raw_retrieval.py
```

Expected: all pass and the historical runner's serialized fixtures remain unchanged.

- [ ] **Step 6: Commit Task 3**

```bash
git add src/mast_retrieval/research/raw_retrieval.py tests/research/test_raw_retrieval.py
git commit -m "refactor: extract full corpus raw retriever"
```

---

### Task 4: Deep `ResearchRunner` orchestration

**Files:**
- Create: `src/mast_retrieval/research/runner.py`
- Create: `tests/research/test_runner.py`
- Modify: `src/mast_retrieval/research/__init__.py`

**Interfaces:**
- Consumes: `ResearchConfig`, selected queries, `FullCorpusRawRetriever`, existing `build_evidence_bundle`, `generate_cached_answer`, `ArtifactStore`, and `LLMResponseCache`.
- Produces: `ResearchRunner.from_config(path)`.
- Produces: `ResearchRunner.preflight(query_source, run_dir) -> ResearchPreflight`.
- Produces: `ResearchRunner.run(query_source, run_dir) -> ResearchRunResult`.
- Internal test seam: `ResearchRunner._with_adapters(config, retriever, answerer, cache_identity)`.

- [ ] **Step 1: Write a failing end-to-end interface test with real orchestration**

Use tiny in-process retrieval and answer adapters, but exercise the real runner, query parser, validators, and artifact writer:

```python
def test_runner_searches_original_query_and_returns_validated_result(
    tmp_path: Path,
) -> None:
    retriever = RecordingRetriever(RANKED_EVIDENCE)
    runner = ResearchRunner._with_adapters(CONFIG, retriever, grounded_answerer)
    run_dir = ignored_run_dir(tmp_path)

    preflight = runner.preflight(query_source=QUERY_FILE, run_dir=run_dir)
    result = runner.run(query_source=QUERY_FILE, run_dir=run_dir)

    assert retriever.queries == ("  untouched query?  ",)
    assert preflight.query_count == 1
    assert result.cases[0].answer == "Exact answer"
    assert result.cases[0].citations == ("DOC_001",)
    assert result.cases[0].searches[0].original_query is True
```

The fake adapters must accept and return the complete production records; assertions target runner behavior, not mock call counts alone.

- [ ] **Step 2: Run the interface test and verify RED**

Run: `uv run pytest -q tests/research/test_runner.py::test_runner_searches_original_query_and_returns_validated_result`

Expected: FAIL because `ResearchRunner` does not exist.

- [ ] **Step 3: Add preflight identity and privacy tests**

Add tests proving:

- query-source byte changes alter the frozen identity;
- model/retrieval/config changes alter the identity;
- `run` rejects a missing or mismatched preflight;
- non-ignored and symlink-escaped run directories fail before adapters execute;
- preflight and tracked-safe summaries contain query hashes but not query text;
- a cited handle absent from the 100 supplied passages is rejected; and
- configuration selects only the requested language/qids.

- [ ] **Step 4: Add immutable resume tests**

Run two qids, make the second answer adapter raise a controlled provider error,
then resume with a working adapter. Assert the first validated case hash is
unchanged and the first answer adapter is not reinvoked. Corrupt the first case
artifact and assert it is rejected rather than treated as complete.

- [ ] **Step 5: Implement preflight and raw-RAG run orchestration**

`from_config` builds production adapters lazily. `preflight`:

1. validates the ignored private paths and index-input manifest;
2. selects queries;
3. freezes config, query-source, qid, corpus/index, model, prompt, schema, cache,
   and code identities;
4. calculates the maximum two-attempt generation reservation from the selected
   query count and current pinned pricing; and
5. writes `frozen.json` plus a plaintext-free `preflight-summary.json`.

`run` validates the frozen identity, processes incomplete qids in selection
order, calls the retriever with untouched text, builds a 100-passage
`EvidenceBundle`, calls cached generation under an internally constructed
`CostBudget(preflight.maximum_reserved_cost_usd)`, validates citations, and
writes one immutable case artifact before advancing.

Build `ResearchCaseResult.evidence_status` as:

- `supported` when the validated answer is not `Insufficient evidence` and has
  at least one citation;
- `best_effort` when the exact answer is `Insufficient evidence` and has no
  citations; and
- `partial` only when a later package-level evidence assessment explicitly
  supplies unresolved needs.

Do not infer `partial` from answer prose.

- [ ] **Step 6: Export the public interface and run checks**

Export only `ResearchRunner`, `ResearchPreflight`, `ResearchRunResult`, and
`ResearchCaseResult` from `mast_retrieval.research`.

Run:

```bash
uv run pytest -q tests/research/test_runner.py tests/research/test_queries.py tests/research/test_contracts.py tests/test_rag.py tests/test_artifact_store.py tests/test_llm_cache.py
uv run ruff check src/mast_retrieval/research tests/research
uv run mypy src/mast_retrieval/research
```

- [ ] **Step 7: Commit Task 4**

```bash
git add src/mast_retrieval/research tests/research
git commit -m "feat: add canonical research runner"
```

---

### Task 5: Supported CLI

**Files:**
- Modify: `src/mast_retrieval/cli.py`
- Create: `tests/research/test_cli.py`

**Interfaces:**
- Consumes: the exact public `ResearchRunner` interface from Task 4.
- Produces: `mast-retrieval research preflight`, `research run`, and `research summary`.

- [ ] **Step 1: Write failing Typer tests**

Register a `research_app` sub-Typer and exercise it through the installed root
app:

```python
def test_research_preflight_cli_prints_safe_summary(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "research", "preflight",
            "--config", str(CONFIG_PATH),
            "--queries", str(QUERY_PATH),
            "--run-dir", str(RUN_DIR),
        ],
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["status"] == "preflight_passed"
    assert "private question text" not in result.stdout
```

Add tests for `run` forwarding through the same runner seam and `summary`
working with provider credentials removed from the environment.

- [ ] **Step 2: Run CLI tests and verify RED**

Run: `uv run pytest -q tests/research/test_cli.py`

Expected: FAIL because the `research` command group is absent.

- [ ] **Step 3: Implement the thin Typer adapter**

Add:

```python
research_app = typer.Typer(add_completion=False, no_args_is_help=True)
app.add_typer(research_app, name="research")
```

Each command constructs `ResearchRunner.from_config(config)` and calls exactly
one public method. Print canonical JSON summaries only. Do not add retrieval,
generation, cache, or artifact logic to `cli.py`.

- [ ] **Step 4: Run CLI and package checks**

```bash
uv run pytest -q tests/research/test_cli.py tests/test_stage_runner.py
uv run mast-retrieval research --help
uv run mast-retrieval research preflight --help
uv run ruff check src/mast_retrieval/cli.py tests/research/test_cli.py
uv run mypy src/mast_retrieval/cli.py src/mast_retrieval/research
```

- [ ] **Step 5: Commit Task 5**

```bash
git add src/mast_retrieval/cli.py tests/research/test_cli.py
git commit -m "feat: expose research runner CLI"
```

---

### Task 6: Equivalence gate and historical-script disposition

**Files:**
- Create: `tests/research/test_raw_rag_equivalence.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: saved, sanitized English fixture inputs and both old/new bundle builders.
- Proves: identical selected qids, question hashes, retrieved docids, passage IDs/order, opaque handles, and answer/evidence hashes.

- [ ] **Step 1: Write the failing equivalence test**

Reuse the literal upstream artifacts already built by
`tests/test_issue13_runner.py`. In the test only, translate those fixtures into
the typed dense candidates and fixed reranker scores consumed by
`rank_evidence`; do not add a saved-artifact adapter to the production API.
Run the historical bundle loader and the new pure ranking boundary on the same
fixture. Assert literal field equality rather than comparing objects created by
a shared helper:

```python
assert new.question_sha256 == old.question_sha256
assert new.retrieved_docids == old.retrieved_docids
assert tuple(row.passage_id for row in new.passages) == tuple(
    row.passage_id for row in old.passages
)
assert tuple(row.handle for row in new.passages) == tuple(
    row.handle for row in old.passages
)
```

- [ ] **Step 2: Run the equivalence test and verify RED**

Run: `uv run pytest -q tests/research/test_raw_rag_equivalence.py`

Expected: FAIL until the new adapter exactly preserves saved raw-RAG ordering
and handles.

- [ ] **Step 3: Fix only demonstrated equivalence gaps**

Adjust the new implementation, not the expected fixture, for tie ordering,
opaque handle numbering, hashes, or passage boundaries. Do not introduce an
Issue-number schema into the package contract.

- [ ] **Step 4: Preserve historical scripts unchanged**

Assert `git diff --exit-code -- scripts/run_issue13_raw_rag.py
scripts/run_fixed500_english_regression.py` before committing. Their code hashes
remain part of existing experiment identities, so even documentation-only edits
belong in the README rather than those files.

- [ ] **Step 5: Update README entry points**

Replace script-oriented new-run guidance with:

```bash
uv run mast-retrieval research preflight --config ... --queries ... --run-dir ...
uv run mast-retrieval research run --config ... --queries ... --run-dir ...
```

State that Issue #13 and fixed-500 scripts are historical reproduction
harnesses, raw RAG is the only initially supported research mode, and document
recovery migration follows separately with distinct main-researcher,
subresearcher, and final-answer roles.

- [ ] **Step 6: Verify and commit Task 6**

```bash
uv run pytest -q tests/research/test_raw_rag_equivalence.py tests/test_issue13_runner.py tests/research
uv run ruff check tests/research
git diff --exit-code -- scripts/run_issue13_raw_rag.py scripts/run_fixed500_english_regression.py
git add tests/research/test_raw_rag_equivalence.py README.md
git commit -m "docs: direct new runs to research interface"
```

---

### Task 7: Bounded English acceptance run and closure

**Files:**
- Create: `configs/dstack/research-runner-english-smoke-v1.dstack.yml`
- Create after the run: `reports/experiments/mast-research-runner-english-smoke-v1/manifest.yaml`
- Create after the run: `reports/experiments/mast-research-runner-english-smoke-v1/notes.md`
- Modify after acceptance: `experiment.md`

**Interfaces:**
- Consumes: `mast-retrieval research` CLI, canonical private index inputs, private English development queries, public digest-pinned CUDA image, and private HF cache.
- Produces: one reproducible English smoke and a credential-free replay.

- [ ] **Step 1: Run all local verification before paid work**

```bash
uv run pytest -q
uv run ruff check src tests scripts
uv run mypy
uv run mast-retrieval research --help
git diff --check
```

Expected: zero failures. Existing tests that deliberately exercise warning
paths may emit their documented warnings.

- [ ] **Step 2: Create and validate the dstack smoke configuration**

Use the successful public image digest:

```yaml
image: runpod/pytorch@sha256:3e874356857adfa3e8faa3fd913b65bd127f77a0fe2e489513e7775e1c1e16b1
```

Sync the private index/query inputs before invoking the new CLI. Select one
already-consumed English case with valid saved Issue #13 evidence. Use an
on-demand NVIDIA GPU with at least 48 GB VRAM, a hard task duration, and dstack
`max_price`; do not add a model-spend field to `native-control.toml`.

Run `dstack apply --plan` first and record the selected backend, GPU, hourly
price, expected provider-call count, conservative preflight cost bound, and
artifact destination before applying the task.

- [ ] **Step 3: Run preflight, then one paid/cache-aware case**

The task must:

1. validate the private seven-shard index manifest;
2. run `research preflight`;
3. print only the safe preflight summary;
4. run `research run`;
5. validate result hashes and citations; and
6. sync the ignored result directory to the private HF bucket.

Stop if the original-query search hash, retrieval/reranking depths, or expected
provider-call bound differs from the frozen configuration.

- [ ] **Step 4: Perform credential-free replay**

Remove provider credentials from the replay environment, restore the L1 cache,
and invoke `research run` in a fresh ignored replay directory whose run-path is
excluded from the content identity. Assert:

- provider calls: `0`;
- cache hits: `1`;
- result SHA-256: identical; and
- case/evidence SHA-256: identical.

- [ ] **Step 5: Record the experiment decision**

The tracked report must state whether the new interface reproduced the saved
English qid, original-query hash, retrieved document boundary, reranked passage
order, citations, final answer/evidence hashes, provider calls, latency, GPU
cost, and model cost. Do not include query or answer text.

Accept the interface only if every identity/equivalence gate passes. Otherwise
record the exact failed boundary and retain the historical runner for new work.

- [ ] **Step 6: Request independent code review**

Use `superpowers:requesting-code-review` on the complete branch diff. Repair
correctness, privacy, resumability, cache-identity, and portability findings;
rerun the affected tests after every repair.

- [ ] **Step 7: Run final verification and commit closure**

```bash
uv run pytest -q
uv run ruff check src tests scripts
uv run mypy
git diff --check
```

Then commit only the reviewed dstack config, sanitized experiment record, and
decision-ledger update:

```bash
git add configs/dstack/research-runner-english-smoke-v1.dstack.yml reports/experiments/mast-research-runner-english-smoke-v1 experiment.md
git commit -m "experiment: accept research runner interface"
```

Do not begin a non-English run until this acceptance commit exists.
