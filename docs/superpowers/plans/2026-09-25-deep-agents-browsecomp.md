# Deep Agents BrowseComp Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and validate a clean Deep Agents research runner that uses the existing RunPod search service and a proven isolated full-document reader to answer multilingual BrowseComp-Plus questions in English.

**Architecture:** A persistent lead agent delegates focused tasks to isolated researchers. Researchers see complete ranked search results and choose documents; `read_document` privately fetches and reads complete documents and returns compact source-supported findings. A separate tool-free finalizer answers from the lead packet and cannot request more research.

**Tech Stack:** Python 3.12, `deepagents==0.7.18`, LangGraph, LangChain OpenRouter integration, Pydantic, msgspec, httpx, pytest, existing MAST RunPod HTTP service and cache-aside storage.

**Spec:** [`docs/superpowers/specs/2026-09-25-deep-agents-browsecomp-design.md`](../specs/2026-09-25-deep-agents-browsecomp-design.md)

## Global Constraints

- Start from current `origin/main` with the reviewed `codex/stable-evidence-backend` adapter changes applied; do not base work on the historical thin-controller worktree.
- Keep retrieval, reranking, passage grouping, serverless configuration, and corpus artifacts unchanged.
- The first search must exactly equal the original source-language question.
- The lead never receives raw documents, reader transcripts, or researcher transcripts.
- Default to one focused researcher; permit two concurrent researchers and up to four assignments per round by configuration.
- Permit 20 delegation rounds, 120 searches, 200 document reads, and 600 model calls as hard global ceilings; reserve two finalizer calls and $1 of the configured $12 emergency ceiling.
- Each researcher may use 32 model turns, 12 searches, and 30 document reads. Up to four isolated document reads may execute concurrently.
- Reader calls count toward global model-call and cost ceilings, but not the focused researcher's 32-turn or $1.50 agent allowance.
- Prompts live in Markdown and result-affecting settings live in YAML.
- Keep plaintext questions, raw documents, provider responses, and detailed traces out of Git.
- Do not add domain-specific entity, date, location, or numeric rule classes.

## Review Focus

- A single search returns ten useful documents: one researcher can read all ten, while no raw document enters its chat history.
- A document exceeds one model input: all deterministic windows are processed or the result explicitly reports partial coverage.
- The lead is compacted after a doubt is resolved: the research brief preserves the resolved finding and removes the obsolete open question.
- A researcher exhausts its local allowance: it returns a partial report and cannot consume the reserved finalizer capacity.
- A provider or retrieval call fails before dispatch: traces report zero spend and retain the specific typed failure category.

---

### Task 1: Establish the clean dependency and configuration boundary

**Files:**
- Modify: `pyproject.toml`
- Modify: `uv.lock`
- Create: `configs/browsecomp-deep-agent.yaml`
- Create: `prompts/browsecomp/lead.md`
- Create: `prompts/browsecomp/researcher.md`
- Create: `prompts/browsecomp/reader-select.md`
- Create: `prompts/browsecomp/reader-write.md`
- Create: `prompts/browsecomp/finalizer.md`
- Create: `src/mast_retrieval/deep_research/__init__.py`
- Create: `src/mast_retrieval/deep_research/config.py`
- Test: `tests/deep_research/test_config.py`

**Interfaces:**
- Consumes: existing project paths and environment-based OpenRouter credentials.
- Produces: `DeepResearchConfig`, `load_deep_research_config(path: Path) -> DeepResearchConfig`, and `load_prompt(path: Path) -> str`.

- [ ] **Step 1: Write configuration tests**

```python
def test_default_config_has_generous_reader_budget_and_finalizer_reserve(tmp_path):
    config = load_deep_research_config(Path("configs/browsecomp-deep-agent.yaml"))
    assert config.researcher.max_document_reads == 30
    assert config.reader.max_parallel_reads == 4
    assert config.global_budget.max_document_reads == 200
    assert config.global_budget.reserve_finalizer_calls == 2
    assert config.global_budget.reserve_finalizer_cost_usd == 1.0

def test_config_rejects_reader_budget_above_global_budget(tmp_path):
    path = write_config(tmp_path, researcher_reads=201, global_reads=200)
    with pytest.raises(ValueError, match="document read"):
        load_deep_research_config(path)
```

- [ ] **Step 2: Run the focused test and confirm it fails because the package does not exist**

Run: `uv run pytest tests/deep_research/test_config.py -q`

- [ ] **Step 3: Pin Deep Agents and implement immutable Pydantic configuration models**

Add `deepagents==0.7.18` and its explicit OpenRouter-compatible LangChain integration. Define nested frozen models for model roles, global budget, researcher budget, reader limits, prompts, tracing, and runtime endpoints. Validate local limits against global ceilings and validate that finalizer reserves are positive and excluded from research.

- [ ] **Step 4: Put the agreed values in YAML and the five role prompts in Markdown**

The researcher prompt must say that all ranked results are visible, any returned document may be read, source statements must remain distinct from inference, and partial work must preserve remaining gaps. The reader prompts must retain the already validated exact-excerpt selector and source-close writer wording from `codex/agentic-on-main:src/mast_retrieval/document_reader.py`. The finalizer prompt must require a nonempty English best-effort answer and prohibit tool use or requests for further work.

- [ ] **Step 5: Run configuration tests, Ruff, and mypy**

Run: `uv run pytest tests/deep_research/test_config.py -q && uv run ruff check src/mast_retrieval/deep_research tests/deep_research && uv run mypy src/mast_retrieval/deep_research`

- [ ] **Step 6: Commit the configuration boundary**

```bash
git add pyproject.toml uv.lock configs/browsecomp-deep-agent.yaml prompts/browsecomp src/mast_retrieval/deep_research tests/deep_research/test_config.py
git commit -m "feat: configure Deep Agents BrowseComp runner"
```

### Task 2: Port the isolated document reader as one deep tool

**Files:**
- Create: `src/mast_retrieval/deep_research/contracts.py`
- Create: `src/mast_retrieval/deep_research/reader.py`
- Test: `tests/deep_research/test_reader.py`
- Reference only: `codex/agentic-on-main:src/mast_retrieval/document_reader.py`

**Interfaces:**
- Consumes: `BrowseCompRetrievalAdapter.get_document(docid)`, reader config, provider client, and prompt loader.
- Produces: `ReaderFinding`, `DocumentReadResult`, and `IsolatedDocumentReader.read(document_id: str, focused_question: str) -> DocumentReadResult`.

- [ ] **Step 1: Write the reader contract tests**

```python
def test_read_returns_source_close_findings_without_raw_document(fake_provider):
    result = reader.read("doc-7", "Which year was the catalog published?")
    assert result.status == "complete"
    assert result.findings[0].statement == "The catalog appeared in 1847."
    assert result.findings[0].excerpts[0].text in FULL_DOCUMENT
    assert FULL_DOCUMENT not in result.model_visible_payload()

def test_large_document_covers_every_window_or_reports_partial(fake_provider):
    result = reader.read("large-doc", "Find all relevant dates")
    assert result.status == "complete" or result.coverage.is_partial
    if result.coverage.is_partial:
        assert result.coverage.covered_ranges
        assert result.coverage.reason == "reader_budget_exhausted"
```

- [ ] **Step 2: Run the focused test and confirm the missing implementation failure**

Run: `uv run pytest tests/deep_research/test_reader.py -q`

- [ ] **Step 3: Port only the validated selector, host resolver, and writer core**

Preserve these stages: full source or deterministic overlapping windows to exact-excerpt selection; host-side exact matching; deduplication; one source-close writer call over validated excerpts. Return `no_relevant_evidence`, `complete`, `partial`, or typed `failed` status. Do not port thin-controller candidate classes, repair loops, lead packets, or stopping rules.

- [ ] **Step 4: Add bounded parallel window selection and document-call caching**

Use an `asyncio.Semaphore(config.reader.max_parallel_reads)` for independent reader operations. Cache only complete validated selector/writer outputs with keys containing document identity, complete content hash, focused question, prompt hashes, model settings, and schema version. Count one researcher document read per document, regardless of its internal window count; count every model invocation globally.

- [ ] **Step 5: Replay the eight saved reader pairs**

Run: `uv run pytest tests/deep_research/test_reader.py -q`

Then run an ignored-artifact replay that checks the eight previously consumed pairs, including the roughly 115,000-character document. Confirm exact excerpts resolve, malformed excerpts are excluded without losing valid siblings, and cached replay makes zero provider calls.

- [ ] **Step 6: Commit the isolated reader**

```bash
git add src/mast_retrieval/deep_research/contracts.py src/mast_retrieval/deep_research/reader.py tests/deep_research/test_reader.py
git commit -m "feat: add isolated full-document reader tool"
```

### Task 3: Build search and read tools with scoped authorization and budgets

**Files:**
- Modify: `src/mast_retrieval/integrations/browsecomp_plus.py`
- Create: `src/mast_retrieval/deep_research/tools.py`
- Test: `tests/deep_research/test_tools.py`
- Test: `tests/integrations/test_browsecomp_plus.py`

**Interfaces:**
- Consumes: `BrowseCompRetrievalAdapter.search`, `IsolatedDocumentReader.read`, and case/researcher budget state.
- Produces: `ResearchToolset.search(query: str)` and `ResearchToolset.read_document(document_id: str, focused_question: str)` for one isolated researcher.

- [ ] **Step 1: Add the result-set and budget tests**

```python
async def test_one_search_can_read_all_ten_returned_documents(toolset):
    results = await toolset.search(ORIGINAL_QUESTION)
    reads = await asyncio.gather(*[
        toolset.read_document(row["docid"], "Check this source")
        for row in results
    ])
    assert len(reads) == 10
    assert toolset.usage.document_reads == 10

async def test_unknown_document_is_rejected_without_backend_read(toolset):
    with pytest.raises(ToolError, match="not returned by search"):
        await toolset.read_document("unknown", "Check it")
    assert toolset.backend.read_calls == 0
```

- [ ] **Step 2: Run the tests and confirm the toolset is absent**

Run: `uv run pytest tests/deep_research/test_tools.py -q`

- [ ] **Step 3: Implement per-researcher authorization and budget state**

Keep returned immutable document identities private to the toolset. Enforce the exact original first query before dispatch. Allow later model-directed queries. Let the model choose any authorized returned document. Return all compact findings and coverage status from the reader; never place full document text in the tool result.

- [ ] **Step 4: Verify the existing adapter’s concurrent and scale-to-zero behavior**

Keep HTTP calls off the MCP event loop, poll readiness through the separate startup deadline, retain strict Pydantic response validation, and emit sanitized retrieval metadata to the trace sink. Add a fake delayed-backend test proving two searches overlap and a fake readiness sequence longer than 35 seconds eventually reaches the real request without sleeping in wall-clock time.

- [ ] **Step 5: Run integration tests**

Run: `uv run pytest tests/deep_research/test_tools.py tests/integrations/test_browsecomp_plus.py tests/integrations/test_browsecomp_mcp.py -q`

- [ ] **Step 6: Commit the researcher tools**

```bash
git add src/mast_retrieval/integrations/browsecomp_plus.py src/mast_retrieval/deep_research/tools.py tests/deep_research/test_tools.py tests/integrations/test_browsecomp_plus.py
git commit -m "feat: expose budgeted Deep Agents research tools"
```

### Task 4: Construct the persistent lead and isolated focused researchers

**Files:**
- Create: `src/mast_retrieval/deep_research/harness.py`
- Test: `tests/deep_research/test_harness.py`

**Interfaces:**
- Consumes: `DeepResearchConfig`, prompt texts, `ResearchToolset` factory, LangGraph checkpointer, and Deep Agents model factories.
- Produces: `build_research_graph(...) -> CompiledStateGraph` and typed `LeadResearchPacket`.

- [ ] **Step 1: Write deterministic fake-model trajectory tests**

```python
async def test_resolved_doubt_survives_later_wave_and_compaction(graph):
    result = await graph.ainvoke(case_input, config=thread_config)
    assert "1847" in result["research_brief"]
    assert "publication year unresolved" not in result["open_needs"]

async def test_default_is_one_researcher_but_independent_needs_can_use_two(graph):
    result = await graph.ainvoke(two_independent_needs, config=thread_config)
    assert result["trace"].max_parallel_researchers == 2
    assert result["trace"].researcher_count == 2
```

- [ ] **Step 2: Run the focused tests and confirm construction is missing**

Run: `uv run pytest tests/deep_research/test_harness.py -q`

- [ ] **Step 3: Build the lead with a checkpointer and virtual research brief**

Use one LangGraph thread per benchmark case. Give the lead the `task` delegation tool and compact report results, but no search, read, raw documents, or researcher transcript. Store `/research/brief.md` in the Deep Agents backend with resolved findings, source IDs, uncertainty, attempted paths, and open needs. Let built-in summarization compact conversations while the brief remains explicit working memory.

- [ ] **Step 4: Build isolated researcher subagents from one generic definition**

Each assignment receives the original question, a focused objective, the search/read tools, and its local budget. It returns answer-relevant findings, supporting document IDs and excerpts, inference/uncertainty, attempted queries/documents, and remaining gaps. No researcher model name appears in Python class or function names.

- [ ] **Step 5: Enforce ceilings with middleware and reserve finalization**

Middleware records every model/tool/subagent event, closes research tools at local or global ceilings, and converts exhaustion into a partial report. The lead may issue another assignment only from remaining global capacity. Reserved finalizer calls and dollars are unavailable to research.

- [ ] **Step 6: Run zero-, one-, multi-wave, compaction, and partial-failure tests**

Run: `uv run pytest tests/deep_research/test_harness.py -q`

- [ ] **Step 7: Commit the research graph**

```bash
git add src/mast_retrieval/deep_research/harness.py tests/deep_research/test_harness.py
git commit -m "feat: build persistent Deep Agents research graph"
```

### Task 5: Add one-way finalization, tracing, and the canonical runner

**Files:**
- Create: `src/mast_retrieval/deep_research/runner.py`
- Create: `scripts/run_browsecomp_deep_agent.py`
- Test: `tests/deep_research/test_runner.py`

**Interfaces:**
- Consumes: research graph, finalizer model, existing LLM cache, retrieval adapter, and private artifact directory.
- Produces: `run_case(case: BenchmarkCase, runtime: Runtime) -> CaseRunResult` and one CLI used by offline replay and live runs.

- [ ] **Step 1: Write terminal-path tests**

```python
async def test_finalizer_is_tool_free_english_and_best_effort(runtime):
    result = await run_case(GERMAN_CASE, runtime)
    assert result.answer.strip()
    assert result.answer_language == "en"
    assert result.finalizer_tool_calls == 0

async def test_zero_dispatch_failure_reports_zero_spend(runtime):
    result = await run_case(CASE, runtime.with_startup_failure())
    assert result.usage.dispatched_model_calls == 0
    assert result.usage.reported_spend_usd == 0
    assert result.failure.code == "RETRIEVAL_STARTUP_FAILED"
```

- [ ] **Step 2: Run the focused tests and confirm the runner is absent**

Run: `uv run pytest tests/deep_research/test_runner.py -q`

- [ ] **Step 3: Implement a separate tool-free finalizer and typed fallback**

Pass only the original question and `LeadResearchPacket`. Permit one schema-only retry. If both provider attempts fail, serialize the lead packet’s nonempty proposed best-effort answer; never launch research or emit a blank placeholder.

- [ ] **Step 4: Implement private trajectory artifacts and normalized usage**

Write ordered events, role/stage, timestamps, model settings, prompt/cache identities, result hashes, latency, input/output/reasoning/cached tokens, provider-reported spend, estimated spend, unknown reserve, retrieval timings, compaction events, and terminal reason under an ignored `artifacts/private/` directory. Never store credentials or authorization headers.

- [ ] **Step 5: Make the CLI construct exactly the same runner for replay and live modes**

The CLI takes config, input case file, artifact directory, and `--offline-replay` or live endpoint settings. It records code revision, dependency lock hash, prompt hashes, endpoint identity, retrieval image, and corpus release. Live preflight performs a real search and read before admitting a cohort.

- [ ] **Step 6: Run runner tests and complete static checks**

Run: `uv run pytest tests/deep_research -q && uv run ruff check src tests scripts/run_browsecomp_deep_agent.py && uv run mypy src/mast_retrieval`

- [ ] **Step 7: Commit the canonical runner**

```bash
git add src/mast_retrieval/deep_research/runner.py scripts/run_browsecomp_deep_agent.py tests/deep_research/test_runner.py
git commit -m "feat: add traced BrowseComp Deep Agents runner"
```

### Task 6: Replay, review, and run the progressive live gate

**Files:**
- Create: `reports/experiments/deep-agents-browsecomp-gate.md`
- Modify: `experiment.md`

**Interfaces:**
- Consumes: the canonical CLI and previously saved private fixtures.
- Produces: an evidence-backed retain/reject decision and the next permitted cohort size.

- [ ] **Step 1: Run the full offline suite and saved-fixture replay**

Run the canonical runner with fake provider and HTTP dependencies for exact-first-query, ten-document reading, multi-wave research, compaction, local-budget exhaustion, provider failure, and best-effort finalization. Replay the saved reader and thin-controller fixtures without network access.

- [ ] **Step 2: Record the paid three-case gate before launch**

In the report, pin the three consumed case IDs, expected cache misses, maximum provider calls, maximum permitted spend, artifact path, endpoint ID, image, corpus release, startup deadline, and scale-down command. Use one easy early-stop, one known multi-round case, and one document-selection/reader-failure case.

- [ ] **Step 3: Run live preflight and the three cases**

Require authenticated cache read/write, endpoint identity, a real `/search`, a real full `/read`, and `workersMin=0`. If preflight passes, run only the three recorded cases. Verify scale-down and no live Pod after completion.

- [ ] **Step 4: Inspect every trajectory before expansion**

For each case, record whether the first query was exact, documents shown/read, reader coverage, delegation waves, compactions, resolved/open needs, final packet, answer, latency by stage, token classes, cached tokens, cache hits, reported/estimated cost, and terminal reason. Classify every defect as harness, prompt, retrieval, model judgment, or infrastructure.

- [ ] **Step 5: Admit or reject the ten-case cohort**

Run ten varied consumed cases only when the three-case gate has no unexplained terminal error, missing trace, context leakage, invalid reader support, or runaway calls. Apply the same inspection and compare against saved Luna outputs without treating agreement as organizer accuracy.

- [ ] **Step 6: Admit or reject the thirty-case cohort**

Run thirty only when the ten-case gate is structurally clean. Stop and replay offline after any reproducible harness defect. Do not use the holdout for development.

- [ ] **Step 7: Record the retain/reject decision and commit sanitized evidence**

```bash
git add reports/experiments/deep-agents-browsecomp-gate.md experiment.md
git commit -m "docs: record Deep Agents BrowseComp evaluation"
```
