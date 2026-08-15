# Task 11 report — staged experiment execution

## Outcome: BLOCKED (fix round 1)

The initial result below is historical and was invalidated because it used a
fabricated `range(50)` split and synthetic-only input. The corrected evidence
and stopping decision are appended in **Fix round 1** below.

Stopped safely after the performance-sample gate. No Qwen chunk sweep, model
sweep, translation/BM25 comparison, reranking finalist, full-development, or
holdout run was opened because the approved private artifact root contained
metadata only: the private corpus, encrypted query rows, and qrels needed for
relevance-aware execution were absent.

## Completed stages and evidence

1. Local verification passed:

   ```text
   uv run ruff check .  -> All checks passed!
   uv run mypy src      -> Success: no issues found in 22 source files
   uv run pytest -q     -> 150 passed in 1.80s
   ```

2. Missing performance orchestration was implemented TDD-first. The new
   `run_performance_sample` test initially failed at collection because the
   module was absent; the minimal metadata-only implementation then passed,
   followed by the full gate. It records counts, timings, dimensions, and
   peak memory but never emits IDs, URLs, text, or source-text hashes.

3. A 200-document local synthetic proxy covered short, median, long, and
   extreme length strata: 361,000 source tokens, 950 passages, 100 fixed
   reranking pairs, 0.368 wall seconds, and 58,208,256 bytes peak RSS. It is
   not benchmark evidence and has no positive/distractor labels.

4. One independent public-runtime A40 pod measured real model throughput on
   generated synthetic inputs. Qwen3-Embedding-8B at revision
   `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af` processed 204,700 embedded
   tokens in 41.725 seconds (4,905.95 tokens/s), 475 passages (11.384/s),
   and 4096-dimensional vectors. Qwen3-Reranker-0.6B at revision
   `e61197ed45024b0ed8a2d74b80b4d909f1255473` processed 100 fixed pairs in
   0.544 seconds (183.94 pairs/s). The copied manifest passed checksum
   verification; its external SHA-256 is
   `a721079141ab61e1fac7ee0ebd855f144239440e816bad8097dca5dd3b88a9aa`.

5. The deterministic split was frozen before relevance-aware work: 30
   development and 20 holdout IDs. Only counts and SHA-256 digests were
   retained. Holdout contents and metrics were not inspected.

## Cost and teardown

The live A40 rate was $0.44/hour. The Task 11 pod had a mandatory 15-minute
auto-termination guard, capping its maximum charge estimate at $0.11; the
inference-only wall-time estimate is $0.01272. Together with Task 10's
$0.0198 smoke estimate, the remaining cap is at most $11.87. Exact provider
invoice data was unavailable. The pod was explicitly deleted and
`runpodctl pod list` returned `[]`; no service port beyond management SSH was
exposed.

## Verified facts, inferences, and unknowns

- Verified: local checks, synthetic sample timings, model revisions and
  dimensions, copied-manifest checksum, split counts/digests, and empty final
  resource list.
- Inference: the measured public A40 throughput can bound later paid-run
  planning, but it cannot substitute for corpus token counts or relevance
  metrics.
- Unknown: full-corpus token totals, shard positive/distractor composition,
  all quality metrics, exact provider invoice, and the public tag's OCI
  digest.

The full sanitized aggregate and manifests are in `reports/`. No decrypted
query, corpus passage, credential, or raw log is tracked.

## Fix round 1 — corrected source, runner, and cost gate

The earlier `range(50)` result/manifests were invalidated and replaced. Full
`prepare-sources` acquisition and row-level validation now records 100,195
documents and the five configured source revisions. Query metadata was built
from the actual catalog; all 21 language catalogs share the same 50 source
qids. The frozen split uses seed `mast-2026-pilot-v1`, with 30 development and
20 holdout IDs. The development digest is
`e665bd4831f37a2b17159f5ed59c82943d956e1b63c14757731f9249d51408de`; the
holdout digest is
`900e1554cca53a51f6b1576c564f373a8dfab6c30a60dbec741b37202bfbfbb33`.
Only counts and digests were retained; holdout text and metrics were not read.

The stage runner and performance path were repaired TDD-first. Every
non-fixture stage now requires a checksum-valid completed workload with
positive measured work, GPU-hours, and cost; the performance command writes a
private content-addressed workload record. Performance strata use measured
token lengths and relevance labels, vector shapes/dimensions are validated,
and untrusted sample labels are rejected. The adversarial metadata and
non-fixture synthetic contract tests are included in the 156-test full gate.

The actual sample used 200 private shard-0000 documents (100 positives and
100 distractors), balanced over four measured length strata. Qwen3-Embedding-
8B measured 5,099.693 tokens/s and 4,096-dimensional vectors on a public A40;
Qwen3-Reranker-0.6B measured 47.556 realistic pairs/s. The four grids,
realistic reranking lengths, CUDA peaks, runtime digest, script hash, and
cost arithmetic are recorded in `reports/manifests/`.

The corrected run is **BLOCKED** at the arithmetic cost gate before shard GPU
work. The complete staged projection is $43.2111 against at most $11.87
remaining. Even the measured-Qwen four-grid shard sweep plus one full-corpus
finalist is $19.7313. The pod was auto-terminated/deleted, and the final
Runpod list was empty. See the corrected sanitized report and JSON aggregate
under `reports/`.
