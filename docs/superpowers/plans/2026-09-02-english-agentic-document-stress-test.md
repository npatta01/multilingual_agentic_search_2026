# English Agentic Document Stress Test Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a resumable, privacy-safe document-focused agentic search stress test over all 50 pinned English MAST queries.

**Architecture:** A deep `agentic_documents` module owns immutable intent, versioned evidence obligations, grounded evidence, optional derived conclusions, reflection, stopping, and final synthesis behind a round-batch interface. A stageful private runner adapts the existing full-corpus exact retriever, remote Qwen reranker, cached model calls, and checkpoint storage without exposing those mechanisms to callers. Candidate/entity handling is an optional strategy rather than persistent core state.

**Tech Stack:** Python 3.12, msgspec, NumPy, PyArrow, PyTorch/ROCm for query embedding, dstack CUDA tasks for Qwen reranking, OpenRouter structured outputs, `ArtifactStore`/`LLMResponseCache`, Hugging Face Buckets.

**Spec:** `docs/superpowers/specs/2026-09-02-english-agentic-document-stress-test-design.md`

## Outcome update (2026-09-02)

The bounded treatment ran all 50 English queries through six search rounds and
stopped for diminishing returns under the `$8` cap. It produced 32
answer-ready states with valid citation closure, left 17 in `follow_up`, and
prematurely marked one zero-fact case `insufficient`. Searches five and six
added only one answer, so rounds seven and eight were not run. The canonical
raw-RAG control was not executed for all 50 queries and no comparative accuracy
claim is made. The decision record is
`reports/experiments/mast-agentic-doc-english-stress-v1/notes.md`.

## Current approved slice (2026-09-04)

Implement and verify the generic evidence-obligation contract in Task 1, adapt
the runner's frozen contract and cheap smoke surface in Task 2, replay one
existing cached calibration path, and run synthetic non-entity contract traces.
Do not consume another benchmark question, invoke cloud reranking, make a paid
model call, or resume the 50-query experiment in this slice.

Slice status: the generic module, runner contract identity, non-entity CLI
smoke, compatibility suite, and stored calibration evidence validation passed.
A credential-free re-execution of the older calibration stopped safely on a
missing durable LLM cache object; no provider call occurred. See
`reports/experiments/mast-generic-evidence-contract-v1/notes.md`.

## Global Constraints

- English only; exactly 50 pinned queries at query revision `a03771f51db22a0385e1ee36ff2776f11092ec53`.
- Search the untouched original query in round one for every query.
- At most 8 searches, 5 unseen documents per search, and 40 unique documents per query.
- Treat 8 searches/40 documents as one global per-question budget shared by all
  obligations; do not impose a separate hard per-need search limit.
- After two consecutive zero-evidence batches for the same obligation and
  stable strategy-family ID, change strategy or obligation, or finalize with
  an evidence indicator.
- Retrieve 500 distinct documents with at most 8 passages per document; rerank all candidates with `Qwen/Qwen3-Reranker-0.6B` revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`; retain raw top 100.
- Use `Qwen/Qwen3-Embedding-8B` revision `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`.
- Read each normal-sized full document in one isolated call; for documents
  over 250,000 characters, read at most the eight best reranked passages from
  that document. The controller sees facts, not raw documents.
- Cache every non-streaming LLM call before provider use; never cache malformed or partial output.
- Keep plaintext queries, documents, facts, answers, traces, and provider responses ignored and private.
- Record all 46 previously fresh English queries as consumed by this exploratory run.
- Run a representative gate and freeze a cost projection before the full paid run.

---

### Task 1: Pure agentic document module

**Files:**
- Create: `src/mast_retrieval/agentic_documents.py`
- Test: `tests/test_agentic_documents.py`

**Interfaces:**
- Consumes: query text, selected document passages, prior `QueryResearchState`, and schema-valid structured model payloads.
- Produces: `AgenticLimits`, `QueryResearchState`, validated obligations,
  evidence/reflections/derivations/answers, request builders,
  `select_unseen_documents(...)`, and `advance_after_reflection(...)`.

- [x] **Step 1: Write tests for the frozen limits and first-round invariant**

  Assert that defaults are 8 searches, 5 documents per search, and 40 unique
  documents; reject inconsistent products and any first-round query whose hash
  differs from the original question hash.

- [x] **Step 2: Run the focused tests and confirm they fail**

  Run: `uv run --frozen pytest tests/test_agentic_documents.py -q`

  Expected: import failure because the module does not exist.

- [x] **Step 3: Implement generic typed state and deterministic selection**

  Add immutable intent, versioned obligations with short acceptance conditions,
  grounded evidence relations, optional cited derivations, a compact attempt
  ledger, and evidence-status output. Enforce acyclic single-descendant
  obligation revisions that preserve criticality, hard 8/5/40 ceilings, and
  immutable validated replay state with an explicit JSON round trip. Retain a
  compact evidence-ID/obligation/relation map so contradictions cannot disappear
  between extraction and reflection, and bind each item to a document selected
  in that batch plus its passage handle and quote checksum. Persist the configured
  budget and reject exhausted or no-progress resumptions. Do not add
  candidate-specific core fields.
  Implement best-passage document selection that skips every previously read
  docid and returns at most five distinct documents from the raw top 100.

- [x] **Step 4: Add prompt builders and strict validators**

  Generalize the calibrated prompts around answer-critical evidence obligations.
  Validate immutable intent, preserved obligation revision history, exact-quote
  containment, support/contradict/qualify relations, known obligation/evidence
  IDs, grounded derivations, compact 3–24-word focused queries, terminal
  evidence-status consistency, stable strategy families, exact replay-ledger
  unions, and final-answer/state citation closure.

- [x] **Step 5: Add state-transition tests**

  Cover original-query enforcement, five-document batches, deduplication across
  rounds, non-entity sufficiency, optional identity strategy, comparisons,
  grounded derivations, contradiction/qualification, vague-need supersession,
  missing-source partial answers, two-batch no-progress strategy changes,
  eight-search exhaustion, false-supported supersession attacks, generic/legacy
  extraction bypasses, replay tampering, and final-answer citation rejection.

- [x] **Step 6: Run module tests**

  Run: `uv run --frozen pytest tests/test_agentic_documents.py -q`

  Expected: all tests pass.

### Task 2: Resumable private experiment runner

**Files:**
- Create: `scripts/run_agentic_document_stress.py`
- Test: `tests/test_agentic_document_runner.py`

**Interfaces:**
- Consumes: private 50-row query JSONL, seven-shard full-index input manifest, experiment run directory, and one stage name.
- Produces: immutable `frozen.json`, per-round retrieval/reranker/document/fact/reflection checkpoints, answer records, and sanitized aggregate metrics.

- [ ] **Step 1: Write runner preflight and privacy tests**

  Test 50 unique `en-*` qids, query-file hashing without plaintext in summaries,
  exact model revisions, no raw text in `preflight-summary.json`, existing-run
  resume behavior, and refusal to overwrite a completed run.

- [ ] **Step 2: Implement `freeze` and `preflight`**

  Freeze input hashes, revisions, limits, prompt/schema hashes, cache namespace,
  private/remote artifact roots, call ceilings, and holdout-consumption notice.
  Preflight the Luna endpoint, private L2 round trip, index shards, local ROCm
  query-embedding runtime, remote reranker workload, and conservative LLM/GPU
  cost bounds without making paid calls.

- [ ] **Step 3: Implement round preparation and ingestion**

  `prepare-round` batches active queries, uses the original question only for
  round one and controller queries afterward, performs cached query embedding
  plus exact full-corpus retrieval, and creates a checksummed private remote
  reranker input. Before submission, foreground-sync every input batch to its
  private URI and require a second sync plan to show zero uploads.
  `ingest-round` validates downloaded reranker hashes, keeps raw top 100
  passages, selects five unseen documents, and expands each selected docid to
  all ordered corpus passages.

- [ ] **Step 4: Implement cached LLM advancement**

  `advance-round` creates provisional evidence obligations once, performs one
  isolated extraction per selected document, reflects over a compact evidence
  view and attempt ledger, checkpoints after every validated call, and queues
  only `follow_up` queries. It synthesizes and validates a cited answer for
  every terminal state, including partial/best-effort budget exhaustion.

- [ ] **Step 5: Implement aggregation and replay**

  `summarize` emits only qids, counts, hashes, status/failure categories, round
  distributions, document/fact counts, citation validity, calls, cache hits,
  latency, and cost. `replay` must complete from L1/L2 without model loading,
  provider calls, or new cost when every cached artifact exists.

- [ ] **Step 6: Run runner tests**

  Run: `uv run --frozen pytest tests/test_agentic_document_runner.py -q`

  Expected: all tests pass using synthetic passages and fake adapters.

### Task 3: Remote reranker batch and durable run configuration

**Files:**
- Create: `scripts/run_agentic_round_reranker.py`
- Create: `configs/dstack/agentic-document-stress-reranker.dstack.yml`
- Test: `tests/test_agentic_reranker_runner.py`

**Interfaces:**
- Consumes: a checksummed private round bundle containing query text and retrieved passage candidates.
- Produces: one checksummed reranker artifact with all input hashes, per-query raw top 100 passage IDs, scores, model/runtime provenance, and timing.

- [ ] **Step 1: Write structural and resume tests**

  Verify input checksums, pinned model/revision, no duplicate passage IDs, exact
  query-to-candidate alignment, deterministic score ordering, partial checkpoint
  resume, and non-zero exit on workload or sync failure.

- [ ] **Step 2: Implement the reranker wrapper**

  Generalize the proven private `remote_rerank.py` to any round-sized batch,
  retain the Qwen official yes/no prompt, 4,096-token limit, deterministic ties,
  and per-query atomic checkpoints.

- [ ] **Step 3: Add a pinned dstack task**

  Reuse the verified CUDA image digest, inject only `HF_TOKEN` as a platform
  secret, require interchangeable NVIDIA GPUs with at least 48 GB VRAM, keep a
  hard `max_price`, use native bounded `no-capacity` retry, foreground the
  workload, and foreground-sync both successful and failure artifacts.

- [ ] **Step 4: Run focused tests and preview**

  Run the test file, the bundled dstack/HF capability preflight, the actual
  wrapper's local `--preflight`, and `echo "n" | dstack apply -f ...`. Retain
  preview output unchanged and require at least two compatible offers when
  practical before submission.

### Task 4: Representative gate and cost freeze

**Files:**
- Create privately: `artifacts/private/agentic-doc-english-stress-v1/`
- Modify: `docs/superpowers/specs/2026-09-02-english-agentic-document-stress-test-design.md` only if the frozen design itself changes.

**Interfaces:**
- Consumes: completed Tasks 1–3, one cached calibration query, then one fresh English query selected without inspecting its content.
- Produces: a run card with cache hits/misses, candidate pairs, projected calls, GPU time/cost, LLM cost, artifact URIs, and scale/no-scale decision.

- [ ] **Step 1: Materialize private runtime configuration**

  Decrypt SOPS to ignored `.env` without printing values, verify ignore rules,
  load the exact 50-row private query file, and hash all private inputs.

- [ ] **Step 2: Run cached calibration replay**

  Run `en-58` through the new module and require the same evidence-supported
  award result, valid citations, original-query provenance, no new provider cost
  on cache hits, and a complete checkpoint trail.

- [x] **Step 3: Run one fresh-query gate**

  Select one fresh qid deterministically without reading its plaintext, execute
  up to two searches, and confirm end-to-end retrieval, five-document
  extraction, reflection, stopping, answer synthesis or explicit insufficiency,
  private sync, and checksum restore.

- [x] **Step 4: Freeze the scale projection**

  Use measured candidate throughput, active-query rate, document sizes, token
  usage, cache hits, and stop depth to project expected and worst-case provider
  attempts, GPU hours, LLM spend, total spend, and wall time for all 50. Pause
  before the full run if the material cost is outside the user-reviewed bound.

### Task 5: Full 50-query treatment and canonical control

**Files:**
- Create privately: round/checkpoint/output artifacts under `artifacts/private/agentic-doc-english-stress-v1/`
- Create privately: matching durable artifacts under the frozen Hugging Face Bucket URI.

**Interfaces:**
- Consumes: the frozen gate, all 50 English questions, private full index, configured caches, and approved cost caps.
- Produces: terminal treatment outcome for every qid and one canonical raw-RAG control answer per qid when the separately costed control is authorized.

- [ ] **Step 1: Execute round one for all 50 queries**

  Batch original-query retrieval/reranking, extract from up to five documents,
  reflect, synthesize answers for ready queries, and checkpoint/sync.

- [ ] **Step 2: Execute adaptive rounds two through eight**

  For each round, batch only active focused queries, add up to five unseen
  documents per qid, extract, reflect, answer ready cases, and stop exhausted or
  terminal partial/best-effort cases. Never rerun completed qids.

- [ ] **Step 3: Run or reuse the raw-query control**

  Reuse matching cached raw-top-100 outputs when identities match. Run missing
  Sol answers only under the separately frozen control cost cap.

- [ ] **Step 4: Verify privacy and durable artifacts**

  Generate `SHA256SUMS`, sync foreground, download to a fresh directory, run
  checksum verification, confirm the bucket remains private, and scan tracked
  changes for plaintext, raw passages, provider payloads, and credentials.

### Task 6: Analysis and decision record

**Files:**
- Create: `reports/experiments/mast-agentic-doc-english-stress-v1/manifest.yaml`
- Create: `reports/experiments/mast-agentic-doc-english-stress-v1/notes.md`
- Modify: `experiment.md`
- Modify: `README.md` only if the retained research default changes.

**Interfaces:**
- Consumes: verified private run aggregates and control outputs.
- Produces: sanitized answer-availability result, failure attribution, cost/latency analysis, and retain/revise/increase decision.

- [ ] **Step 1: Compute aggregate metrics**

  Report terminal status counts, answer-ready rate, valid-citation rate, search
  and document distributions, early-stop rate, requirement coverage, unique
  facts per round, duplicate-document rate, cache hits, provider calls, latency,
  GPU/LLM/total cost, and treatment-versus-control deltas.

- [ ] **Step 2: Attribute every non-answer-ready query**

  Classify missing evidence as absent from retrieval, present in raw top 100 but
  missed by document selection, present in a read document but missed by
  extraction, extracted but mishandled by reflection, identity ambiguous, or
  operational failure. Record only qids and sanitized categories in Git.

- [ ] **Step 3: Decide whether to increase the budget**

  Inspect searches seven and eight for unique relevant-fact gain. Increase
  beyond eight searches/forty documents only if budget-exhausted queries still
  gain decision-relevant evidence near the ceiling; otherwise revise the failed
  stage.

- [ ] **Step 4: Verify and record**

  Run: `uv run --frozen pytest -q`

  Run: `uv run --frozen ruff check src tests scripts`

  Run a tracked-tree privacy scan and `git diff --check`. Then add the active
  experiment to `experiment.md`, keeping conclusions explicitly exploratory and
  noting that all English queries have been consumed.
