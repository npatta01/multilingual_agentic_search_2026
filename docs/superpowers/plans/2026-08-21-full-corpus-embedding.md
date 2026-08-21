# Full-Corpus Embedding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> `superpowers:subagent-driven-development` (recommended) or
> `superpowers:executing-plans` to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Materialize, verify, and privately cache the pinned seven-shard MAST
passage index, reusing shard `0000`, then prove a clean consumer can perform
deterministic exact search without rechunking or re-embedding corpus passages.

**Architecture:** Keep the existing `chunk`, `embed`, `ArtifactStore`, and
streaming exact-search paths unchanged. Add one small typed full-index inventory
and one experiment-specific verifier, plus a host-side dstack watchdog. Run
shard `0001` alone first. Preconstruct shards `0002`–`0006` with the unchanged
canonical CLI on the local CPU host, seal and privately upload them, then run
five independent one-node dstack embedding tasks so marketplace offers can be
placed across providers and regions. Their combined cost is monitored against
one global cap.

**Tech Stack:** Python 3.12, NumPy, PyArrow, msgspec, Typer, dstack 0.20.29,
private Hugging Face Buckets, pytest, Ruff, mypy.

**Spec:** [GitHub Issue #6](https://github.com/npatta01/multilingual_agentic_search_2026/issues/6)

## Global Constraints

- Corpus revision: `8c0eab1689410716fe699083b4ea5898e7cc3673`.
- Model/tokenizer revision: `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`.
- Passage construction: 2,048 tokens, 256-token overlap,
  `semantic-text-splitter==0.32.0`.
- Embeddings: normalized float32, 4,096 dimensions; model batch size 4;
  artifact batch size 256.
- Reuse shard `0000`; do not perform passage inference for it.
- Stage-1 cap: `$7.00`. Whole Issue #6 cap: `$36.00` including stage 1.
- After stage 1, use at most five concurrent GPUs for the five unmaterialized
  shards. Never exceed five concurrent GPUs or the global cap.
- Only `no-capacity` is automatically retried, for at most 30 minutes.
- Private passage artifacts go under
  `multilingual_agentic_search_2026/artifacts/mast-full-corpus-v1/passages/`.
  Embeddings remain in the existing `mast-embedding-cache-v1` namespace.
- Fan-out GPU workers restore and validate sealed passage artifacts before
  loading Qwen. They do not download corpus sources or reconstruct passages.
- Keep plaintext queries, corpus text, vectors, caches, credentials, and raw
  logs out of Git. Commit only sanitized manifests and aggregate evidence.
- Stop after any correctness, cache, checksum, teardown, or cost-cap failure.

---

### Task 1: Typed full-index inventory and verification

**Files:**
- Create: `src/mast_retrieval/full_index.py`
- Test: `tests/test_full_index.py`

**Interfaces:**
- Consumes: existing `EmbeddingCacheIdentity`, `EmbeddingManifest`, passage
  Parquet files, and `rank_exact_manifests`-compatible local paths.
- Produces: `ShardIndexInput`, `ShardIndexRecord`, `FullIndexManifest`,
  `build_full_index_manifest(inputs)`, `read_full_index_manifest(path)`, and
  `write_full_index_manifest(path, manifest)`.

- [x] **Step 1: Write failing manifest tests**

  Cover exact shards `0000`–`0006`, 100,195 unique documents, global passage-ID
  uniqueness, per-shard passage/embedding row equality, compatible embedding
  provenance, complete batch/checksum validation, and sanitized serialization.

- [x] **Step 2: Run the focused tests and confirm failure**

  Run: `uv run --frozen pytest -q tests/test_full_index.py`

- [x] **Step 3: Implement the smallest typed inventory**

  Persist only source hashes, counts, passage/embedding manifest hashes, cache
  identities/URIs, and private passage URIs. Local paths are construction inputs
  and must not be serialized.

- [x] **Step 4: Run focused and adjacent search tests**

  Run:
  `uv run --frozen pytest -q tests/test_full_index.py tests/test_quick_screen.py`

- [x] **Step 5: Commit**

  Commit message: `Add full-index artifact inventory`

### Task 2: Experiment verifier and clean-consumer search

**Files:**
- Create: `scripts/verify_full_index.py`
- Test: `tests/test_verify_full_index.py`

**Interfaces:**
- Consumes: a JSON list of seven private local shard inputs and the typed
  functions from Task 1.
- Produces: a private `global-manifest.json`, a sanitized `result.json`, and a
  deterministic exact-search digest. The real clean-consumer run embeds one
  already-used development query and serializes only its hash; it never
  serializes query or passage text, candidates, or vectors.

- [x] **Step 1: Write failing preflight and privacy tests**

  Require `--preflight` to validate the frozen constants without reading data.
  Require the real path to reject missing shards, incompatible provenance,
  duplicate IDs, checksum failures, and result payloads containing forbidden
  text/vector fields.

- [x] **Step 2: Run the focused tests and confirm failure**

  Run: `uv run --frozen pytest -q tests/test_verify_full_index.py`

- [x] **Step 3: Implement verification and deterministic smoke search**

  Build the global inventory, read every vector batch through existing checksum
  validation, embed one deterministic development query with the frozen Qwen
  query adapter, and call `rank_exact_manifests` twice with that vector. Record
  only the query hash, equality, timing, streaming counters, peak RSS, and a
  SHA-256 digest of ranked IDs/scores.

- [x] **Step 4: Run focused tests and script preflight**

  Run:
  `uv run --frozen pytest -q tests/test_verify_full_index.py && uv run --frozen python scripts/verify_full_index.py --preflight`

- [x] **Step 5: Commit**

  Commit message: `Add full-index verification runner`

### Task 3: Independent dstack cost and teardown watchdog

**Files:**
- Create: `scripts/watch_issue6_runs.py`
- Test: `tests/test_issue6_watchdog.py`

**Interfaces:**
- Consumes: one or more unique dstack run names, a global dollar cap, prior
  recorded cost, a wall deadline, and a command runner returning `dstack ps`
  JSON.
- Produces: sanitized JSONL state/cost/stop evidence and a nonzero exit when the
  cap, deadline, missing run, or malformed control-plane response is observed.

- [x] **Step 1: Write failing state-machine tests**

  Cover successful completion, workload failure, cost-cap stop, wall-deadline
  stop, malformed JSON, missing run, and summed multi-job cost. Assert that stop
  is issued once and no credential/environment value is logged.

- [x] **Step 2: Run the focused tests and confirm failure**

  Run: `uv run --frozen pytest -q tests/test_issue6_watchdog.py`

- [x] **Step 3: Implement the issue-specific watchdog**

  Default to the server-compatible command
  `uvx --from dstack==0.20.29 dstack`. Poll `ps --all --format json`; invoke
  `stop -y <run>` at cap/deadline and after terminal observation as an explicit
  cleanup request. Write atomically to an ignored output path.

- [x] **Step 4: Run focused tests and CLI help**

  Run:
  `uv run --frozen pytest -q tests/test_issue6_watchdog.py && uv run --frozen python scripts/watch_issue6_runs.py --help`

- [x] **Step 5: Commit**

  Commit message: `Add Issue 6 teardown watchdog`

### Task 4: Freeze the material run and test teardown cheaply

**Files:**
- Create: `configs/dstack/issue6-watchdog-smoke.dstack.yml`
- Create: `configs/dstack/issue6-shard-0001.dstack.yml`
- Create: `configs/dstack/issue6-shard-0002.dstack.yml` through
  `configs/dstack/issue6-shard-0006.dstack.yml`
- Create: `reports/experiments/mast-full-corpus-embedding-v1/run-manifest.yaml`
- Create: `reports/experiments/mast-full-corpus-embedding-v1/notes.md`

**Interfaces:**
- Consumes: existing project dstack secret `hf_token`, the pinned image digest,
  per-shard source hashes, and Tasks 1–3.
- Produces: reviewed launch commands, immutable artifact destinations, exact
  expected cache calls, per-stage caps, and stop/resume behavior.

- [x] **Step 1: Record exact prelaunch identities and estimates**

  Include all seven source hashes/row counts, shard `0000` cache identity,
  expected misses for `0001`–`0006`, 55k–80k expected passages per remaining
  shard pending deterministic chunking, one model load per miss, stage/global
  caps, 10-hour job deadline, 48 GB GPU compatibility, private URIs, and 12 GB remote
  capacity allowance.

- [x] **Step 2: Add explicit dstack task configurations**

  The stage task has one node. It reconstructs and uploads passages for shards
  `0000` and `0001`, verifies the frozen shard-`0000` passage hash, and embeds
  only shard `0001`. Five independent fan-out tasks map one run to each shard
  `0002`–`0006`; the initial five-node preview had no multi-node offer. Each
  node runs the real preflight, restores and validates the preconstructed
  passage artifact, embeds/resumes, validates the complete manifest, uploads
  checksummed sanitized evidence, and preserves workload/sync failure codes.

- [x] **Step 3: Run local and declined remote preflights**

  Run the bundled dstack/HF capability preflight, both script preflights, and a
  declined `dstack apply` preview. Require at least two distinct eligible 48 GB
  GPU offers and a price no higher than `$1.00/GPU-hour`.

- [x] **Step 4: Launch the cheap bounded smoke and independent watchdog**

  The initial CPU preview found no eligible offers, so the smoke uses one
  compatible 48 GB GPU for at most 10 minutes (at most about $0.17). It must finish, upload a
  checksum file, reach terminal state, receive the independent stop request,
  and show no remaining running GPU resource.

- [x] **Step 5: Verify remote smoke artifacts and update the run manifest**

  Download from the private bucket and run `sha256sum -c SHA256SUMS`.

- [x] **Step 6: Commit**

  Commit message: `Freeze Issue 6 embedding run`

### Task 5: Execute shard `0001`, then bounded five-shard fan-out

**Files:**
- Modify: `reports/experiments/mast-full-corpus-embedding-v1/run-manifest.yaml`
- Modify: `reports/experiments/mast-full-corpus-embedding-v1/notes.md`
- Modify: `experiment.md`

**Interfaces:**
- Consumes: the reviewed configurations, watchdog, private cache, and `$36.00`
  global authorization.
- Produces: six new complete shard caches, seven private passage artifacts, a
  verified global manifest, clean-consumer search evidence, actual cost/timing,
  and the proceed/fix decision for Issue #7.

- [ ] **Step 1: Launch shard `0001` once with its watchdog**

  Expected external work: one Qwen model load; approximately 55k–80k passage
  embeddings; zero LLM/provider calls; cache publication after each completed
  256-row batch; `$7.00` hard cap.

- [ ] **Step 2: Independently verify stage-1 artifacts**

  Download passages and sanitized evidence from the private bucket, validate
  all checksums, restore embeddings into a clean L1, and run one-shard exact
  search twice. Stop if any mismatch, failed upload, anomalous throughput, or
  teardown uncertainty appears.

- [ ] **Step 3: Review stage-1 actuals against the frozen envelope**

  Record passage count, model inference time, gross uptime, batch count,
  throughput, cache status, storage bytes, cost, and remaining global budget.
  Continue only if the projected five-shard total remains below `$36.00`.

- [ ] **Step 4: Launch shards `0002`–`0006` once with the global watchdog**

  First require checksum- and provenance-validated passage artifacts for all
  five shards in the private bucket. Then use five compatible 48 GB nodes, a
  `$1.00/GPU-hour` per-node ceiling, a 10-hour deadline, and the remaining
  aggregate dollar cap after stage 1. Completed cache batches are valid resume
  boundaries; no automatic retry except `no-capacity`.

- [ ] **Step 5: Verify every remote shard and build the global inventory**

  Require seven complete manifests, exact source identities, 100,195 unique
  documents, globally unique passage IDs, compatible vector provenance, and
  checksum validation for every passage/vector batch.

- [ ] **Step 6: Run clean-consumer full-index exact search twice**

  Start from an empty L1, restore all seven embeddings and passages from private
  L2, verify no corpus model call or rechunking, and require identical result
  digests, stable ordering, streaming batch reads, and bounded memory.

- [ ] **Step 7: Record sanitized outcome and cost**

  Include actual GPU-hours, gross wall time, storage, hits/misses, retries,
  teardown events, total spend, checksums, artifact URIs, and whether Issue #7
  is unblocked. Do not commit raw results, text, vectors, or logs.

- [ ] **Step 8: Run final verification and request review**

  Run `uv run --frozen pytest -q`, `uv run --frozen ruff check .`,
  `uv run --frozen mypy src`, `uv lock --check`, YAML parsing, staged privacy
  scans, and independent code/evidence review before push or PR.
