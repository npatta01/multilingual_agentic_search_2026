# MAST retrieval pilot — Task 11 execution

## Status: BLOCKED

Task 11 stopped safely after the performance-sample gate. The private corpus,
encrypted query rows, and qrels were not available in the approved artifact
root, so no relevance-aware stage was opened and no holdout result was read.

## Verified work

- Local gate: `uv run ruff check .`, `uv run mypy src`, and `uv run pytest -q`
  passed (`150 passed`).
- The missing performance-sample orchestration was implemented test-first in
  `mast_retrieval.performance`; its output is metadata-only. The RED test
  failed on the absent module, then GREEN passed before the full gate.
- A local synthetic proxy used 200 documents, 361,000 source tokens, 950
  passages, 100 fixed reranking pairs, and 58,208,256 bytes peak RSS. It has
  no benchmark labels or relevance claims.
- A public Runpod A40 probe used generated synthetic text only. Qwen3-
  Embedding-8B produced 4,905.95 embedded tokens/s (4096 dimensions) over
  475 passages; Qwen3-Reranker-0.6B measured 183.94 pairs/s over 100 pairs.
  The copied metadata manifest passed `sha256sum -c`.
- The 30/20 development/holdout split was frozen before relevance-aware work.
  Only counts and digests are recorded; holdout contents were not inspected.

## Stage boundary

Completed: fixture and performance sample. Not run: shard Qwen chunk sweep,
non-dominated selection, embedding-model sweep, native/MT/oracle/BM25
comparisons, reranker finalists, full-corpus development confirmation, and
the exactly-once holdout evaluation.

The full-plan cost projection is therefore unknown rather than invented: the
private corpus token-count sample and exact public runtime image digest are
missing. The paid pod was deleted immediately; `runpodctl pod list` returned
`[]`. The A40 catalog rate was $0.44/hour and the 15-minute guard capped the
Task 11 pod estimate at $0.11, leaving at most $11.87 of the $11.98 remaining
cap after the Task 10 smoke estimate.

See the machine-readable aggregate and checksummed manifests in
`reports/retrieval-pilot-results.json` and `reports/manifests/`.
