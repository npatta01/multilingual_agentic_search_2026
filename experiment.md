# Experiment history

This is the human decision ledger for merged MAST 2026 experiment evidence.
Per-experiment records under `reports/experiments/` remain the source of truth.
Active or unmerged work is labeled separately.

## Current retained configuration

- Retrieval baseline: `Qwen/Qwen3-Embedding-8B` at revision
  `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`.
- Passage construction: 2,048 model tokens with 256-token overlap using
  `semantic-text-splitter==0.32.0` and the pinned Hugging Face tokenizer.
- Runtime query path: native multilingual query; English is diagnostic only.
- Candidate boundary: top 100 unique documents, retaining at most two passages
  per document for the next cross-encoder screen.

This is a reversible, one-shard development baseline. It is not a full-corpus
or organizer-comparable result.

## Merged experiment chronology

| Date | Experiment | Status | Decision evidence |
|---|---|---|---|
| 2026-08-18 | Multilingual Qwen retrieval baseline v1 | Retained baseline | [`reports/experiments/mast-multilingual-qwen-retrieval-baseline-v1/notes.md`](reports/experiments/mast-multilingual-qwen-retrieval-baseline-v1/notes.md) |

## Active / unmerged

- The issue #6 full-corpus embedding run passed. All seven private passage and
  embedding shards restored into an empty consumer layout without corpus
  inference or rechunking. The typed inventory verified 100,195 unique
  documents and 488,083 unique passages, and repeated streaming exact search
  produced an identical ranking digest across 1,909 batch reads per pass. That
  integrity search allowed four passages per document; it does not change the
  retained two-passage boundary for the next reranker screen. Total dstack
  spend was $26.1327 against the $36 cap. Sanitized evidence is recorded in
  [`reports/experiments/mast-full-corpus-embedding-v1/notes.md`](reports/experiments/mast-full-corpus-embedding-v1/notes.md).
- The issue #8 shard-0000 regression passed all three hard gates: canonical
  cache restoration without inference, retained retrieval within tolerance,
  and deterministic streaming search across seven addressed manifests. The
  controlled 50-passage diagnostic probe remains outstanding. Evidence is
  recorded in
  [`reports/experiments/mast-shard-0000-regression-v1/notes.md`](reports/experiments/mast-shard-0000-regression-v1/notes.md).
- The issue #5 private embedding cache passed its bounded real-Qwen L1/L2
  acceptance smoke. Evidence and the legacy shard-0000 recompute decision are
  recorded in
  [`reports/experiments/mast-embedding-cache-smoke-v1/notes.md`](reports/experiments/mast-embedding-cache-smoke-v1/notes.md).
- Cross-encoder reranking has not started. Its model revision, pair construction,
  token limit, truncation policy, and cost/teardown manifest remain to be frozen.
- The final holdout remains unopened.

## Tried, learned, rejected, retained

- **Tried:** Qwen 8B at 1,024, 2,048, and 4,096 tokens; KaLM 12B and Harrier
  27B challengers; native-to-English alignment diagnostics.
- **Learned:** Qwen 2,048 versus 1,024 is statistically unresolved on this
  screen, while 4,096 is directionally worse on all six native headline metrics
  and costs more. Model-to-model differences are also unresolved at 30 source
  qids.
- **Rejected:** Qwen 4,096, a permanent dual-index ensemble, and English
  translation as the primary query path.
- **Retained:** Qwen 8B with 2,048/256 passages as the single reversible
  retrieval baseline; KaLM remains a saved challenger rather than a second
  production index.

## Next action

Freeze and run one bounded multilingual pointwise cross-encoder screen over the
saved Qwen top-100 candidates. Record candidate hashes, tokenizer input lengths,
truncation and document-token coverage, language slices, latency, cost, and an
independent completion-triggered teardown guard before paid execution.
