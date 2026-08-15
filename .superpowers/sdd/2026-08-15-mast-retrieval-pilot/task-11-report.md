# Task 11 report — staged experiment execution

## Outcome: BLOCKED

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
