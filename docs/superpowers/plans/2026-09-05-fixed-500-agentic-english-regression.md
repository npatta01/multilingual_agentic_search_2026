# Fixed-500 Agentic English Regression Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, verify, commit, and execute the document-focused English treatment in which every search reranks exactly 500 passages before selecting up to five documents.

**Architecture:** The main researcher reuses the verified untouched-original-query starting point, delegates one coherent missing evidence need, and gives a subresearcher up to three focused searches. Each search performs dense full-corpus retrieval, reranks exactly 500 passage candidates with the portable Qwen3 0.6B Transformers adapter, extracts grounded facts from up to five unseen documents, reflects, and returns a compact packet without raw documents.

**Tech Stack:** Python 3.12, NumPy, PyArrow, PyTorch/Transformers, Qwen3-Embedding-8B, Qwen3-Reranker-0.6B, msgspec, pytest, private `ArtifactStore`/LLM cache.

**Spec:** `docs/superpowers/specs/2026-09-03-budgeted-subresearcher-treatment-design.md`

## Global Constraints

- English only; no multilingual query generation or evaluation.
- Search the untouched original English question at least once and verify its provenance.
- Rerank exactly 500 passages per treatment search; never expand the same query to a larger tranche.
- Select at most five unseen documents per search and at most fifteen per subresearcher.
- Reflect after every search; a third search requires grounded progress and a specific closing justification.
- Keep raw questions, documents, passages, facts, answers, traces, and provider responses under ignored private paths.
- Cache query embeddings and non-streaming LLM calls before material execution.
- Treat the 50 released English questions as a consumed engineering regression, not unbiased evaluation evidence.

---

### Task 1: Fixed passage-candidate policy

**Files:**
- Create: `src/mast_retrieval/agentic_search.py`
- Create: `tests/test_agentic_search.py`

**Interfaces:**
- Consumes: a query, an ordered sequence of `ScoredPassage`, a `Reranker`, and seen document IDs.
- Produces: `FixedPassageSearchResult` and `rerank_fixed_passages(..., candidate_limit=500, document_limit=5)`.

- [ ] **Step 1: Write failing tests** for exact 500-candidate scoring, stable score ordering, five distinct unseen documents, fewer-than-500 rejection, and no 1,000/2,000 expansion field.
- [ ] **Step 2: Run tests to verify failure.**

  Run: `uv run pytest tests/test_agentic_search.py -q`

- [ ] **Step 3: Implement the minimal pure policy** with immutable result records and no model loading or file I/O.
- [ ] **Step 4: Run tests to verify success.**

  Run: `uv run pytest tests/test_agentic_search.py -q`

### Task 2: Injectable full-corpus document search

**Files:**
- Modify: `scripts/run_budgeted_subresearcher_trial.py`
- Modify: `tests/test_budgeted_subresearcher_trial.py`
- Create: `scripts/run_fixed500_english_regression.py`
- Create: `tests/test_fixed500_english_regression.py`

**Interfaces:**
- Consumes: `run_qid(..., document_search=...)`, private query/index/prior-run paths, device selection, and ignored run directory.
- Produces: a callable full-corpus search adapter that caches query embeddings, retrieves a document-diverse pool, slices the first 500 passages, calls `rerank_fixed_passages`, expands the selected document passages, and checkpoints provenance without tracked plaintext.

- [ ] **Step 1: Add failing callback tests** proving `run_qid` uses the injected searcher for every reflected query and preserves the unseen-document ledger.
- [ ] **Step 2: Add failing runner tests** for English-only inputs, exact candidate count, original-query provenance, ignored output paths, resumable search checkpoints, and sanitized summaries.
- [ ] **Step 3: Run the focused tests and confirm failure.**

  Run: `uv run pytest tests/test_budgeted_subresearcher_trial.py tests/test_fixed500_english_regression.py -q`

- [ ] **Step 4: Implement the callback seam and regression runner.** Keep retrieval/model loading lazy, reuse one model instance per process, and use the portable `auto/cpu/cuda/mps` reranker selection already provided by `QwenReranker`.
- [ ] **Step 5: Run the focused tests and confirm success.**

  Run: `uv run pytest tests/test_budgeted_subresearcher_trial.py tests/test_fixed500_english_regression.py -q`

### Task 3: Freeze truthful execution ceilings

**Files:**
- Modify: `scripts/run_agentic_document_stress.py`
- Modify: `tests/test_agentic_document_runner.py`
- Modify: `experiment.md`

**Interfaces:**
- Consumes: 50 private English queries, seven-shard corpus manifest, `SubresearcherLimits`, and fixed candidate policy.
- Produces: a plaintext-free run card recording 500 reranker pairs per search, local/global search and document ceilings, prompt hashes, expected cache use, cost cap, and artifact destinations.

- [ ] **Step 1: Change tests** to reject the old 500-documents-times-eight reranker ceiling and require exactly 500 pairs per search.
- [ ] **Step 2: Run the runner tests and confirm failure.**

  Run: `uv run pytest tests/test_agentic_document_runner.py -q`

- [ ] **Step 3: Update the freeze manifest and experiment ledger** to distinguish the deeper raw-RAG control from the fixed-500 agentic treatment.
- [ ] **Step 4: Run the runner tests and confirm success.**

  Run: `uv run pytest tests/test_agentic_document_runner.py -q`

### Task 4: Representative end-to-end gate

**Files:**
- Private output: `artifacts/private/fixed500-agentic-english-regression-v1/gate/`
- Create after completion: `reports/experiments/mast-fixed500-agentic-english-regression-v1/notes.md`
- Create after completion: `reports/experiments/mast-fixed500-agentic-english-regression-v1/manifest.yaml`

**Interfaces:**
- Consumes: one deterministic consumed English calibration case, the private full index, saved original-query evidence, and configured private caches.
- Produces: one answer, evidence packet, exact-query/document audit, citation-grounding check, runtime/cost record, and provider-disabled replay hash.

- [ ] **Step 1: Run preflight** and inspect candidate, document, token, call, and dollar ceilings before any provider call.
- [ ] **Step 2: Execute one fixed-500 gate** on `en-58`, stopping at the normal semantic or local budget condition.
- [ ] **Step 3: Verify** exactly 500 candidates per executed search, at most five unseen documents per search, exact-quote containment, complete packet fields, and absence of raw documents from main/reflection prompts.
- [ ] **Step 4: Replay with provider access disabled** and require identical normalized answer/packet hashes.

### Task 5: Verification and commit

**Files:** all implementation, tests, approved specification, plan, and sanitized experiment records from Tasks 1-4.

- [ ] **Step 1: Run full verification.**

  Run: `uv run pytest -q && uv run ruff check src tests scripts && uv run mypy src`

- [ ] **Step 2: Inspect `git diff --check`, tracked paths, and staged content** for plaintext queries, documents, provider responses, credentials, or unrelated changes.
- [ ] **Step 3: Commit coherent changes** using focused `feat:`, `test:`, and `docs:` commits without staging private artifacts.

### Task 6: All-English regression

**Files:**
- Private output: `artifacts/private/fixed500-agentic-english-regression-v1/full/`
- Modify after completion: `reports/experiments/mast-fixed500-agentic-english-regression-v1/notes.md`
- Modify after completion: `reports/experiments/mast-fixed500-agentic-english-regression-v1/manifest.yaml`

- [ ] **Step 1: Freeze the 50-query run card** with exact cache-hit expectations, worst-case 500-passage searches, selected-document/extraction count, runtime estimate, provider calls, and dollar cap.
- [ ] **Step 2: Report the frozen estimate before material execution.**
- [ ] **Step 3: Run all 50 consumed English cases resumably,** carrying forward a prior answer only when its original-query evidence state is cryptographically verified and the main researcher reports no unresolved material need.
- [ ] **Step 4: Validate every returned citation and packet,** record operational failures separately, and always retain a supported/partial/best-effort answer for successfully processed cases.
- [ ] **Step 5: Compare aggregate evidence recovery, searches, documents, latency, calls, tokens, cost, and evidence-status changes against the saved raw-RAG and earlier document-agent runs.
- [ ] **Step 6: Commit only sanitized aggregate results** and record whether to retain, revise, or reject the treatment before any multilingual work.
