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
- Diagnostic end-to-end candidate boundary: exact top 500 documents, up to
  eight passages per document, `Qwen/Qwen3-Reranker-0.6B` at revision
  `e61197ed45024b0ed8a2d74b80b4d909f1255473`, then the best 100 original
  passages for cited answer generation.
- Retrieval policy: retain the untouched organizer query. Always-on one-shot
  planning is not promoted; source-language follow-up retrieval remains future
  work.
- Evidence policy: raw top-100 RAG is the default. Nuggetization is not
  promoted. Evidence-coverage checking is retained only as a future design
  candidate.

The embeddings cover the complete released corpus, but the end-to-end answer
findings are selected diagnostics rather than an organizer-comparable accuracy
estimate. The final holdout remains unopened.

## Merged experiment chronology

| Date | Experiment | Status | Decision evidence |
|---|---|---|---|
| 2026-08-18 | Multilingual Qwen retrieval baseline v1 | Retained baseline | [`reports/experiments/mast-multilingual-qwen-retrieval-baseline-v1/notes.md`](reports/experiments/mast-multilingual-qwen-retrieval-baseline-v1/notes.md) |
| 2026-08-19 | Embedding cache smoke v1 | Passed | [`reports/experiments/mast-embedding-cache-smoke-v1/notes.md`](reports/experiments/mast-embedding-cache-smoke-v1/notes.md) |
| 2026-08-20 | Shard-0000 retrieval regression v1 | Passed | [`reports/experiments/mast-shard-0000-regression-v1/notes.md`](reports/experiments/mast-shard-0000-regression-v1/notes.md) |
| 2026-08-21 | Full-corpus embedding v1 | Passed | [`reports/experiments/mast-full-corpus-embedding-v1/notes.md`](reports/experiments/mast-full-corpus-embedding-v1/notes.md) |
| 2026-08-23 | Original vs planned-query evaluation | Do not promote planner | [`reports/experiments/mast-issue7-planning-eval-expansion-v1/notes.md`](reports/experiments/mast-issue7-planning-eval-expansion-v1/notes.md) |
| 2026-08-23 | Raw-query RAG structural smoke v1 | Retain baseline design | [`reports/experiments/mast-issue13-raw-rag-v1/notes.md`](reports/experiments/mast-issue13-raw-rag-v1/notes.md) |
| 2026-08-24 | Grounded nuggetization v1 | Do not promote | [`reports/experiments/mast-issue14-grounded-nuggetization-v1/notes.md`](reports/experiments/mast-issue14-grounded-nuggetization-v1/notes.md) |
| 2026-08-26 | Multilingual raw-query expansion v1 | Retain deeper diagnostic pool | [`reports/experiments/mast-issue14-multilingual-expansion-v1/notes.md`](reports/experiments/mast-issue14-multilingual-expansion-v1/notes.md) |
| 2026-08-26 | Retrieval attribution v1 | Candidate truncation identified | [`reports/experiments/mast-issue14-retrieval-attribution-v1/notes.md`](reports/experiments/mast-issue14-retrieval-attribution-v1/notes.md) |
| 2026-08-29 | Evidence-coverage closure spike v1 | Retain as future design candidate | [`reports/experiments/mast-issue14-coverage-controller-closure-v1/notes.md`](reports/experiments/mast-issue14-coverage-controller-closure-v1/notes.md) |

## Active / unmerged

- The budgeted subresearcher calibration is complete on four previously
  consumed English failures. It recovered answer-relevant identity/linkage
  evidence for one case and candidate-elimination evidence for one case; two
  cases recovered nothing new and none became fully supported. Retain isolated
  extraction, compact packets, adaptive stopping, and mandatory evidence
  indicators, but revise broad single-worker assignments into narrow delegated
  needs and test real full-corpus follow-up retrieval before promotion. See
  [`reports/experiments/mast-budgeted-subresearcher-english-v1/notes.md`](reports/experiments/mast-budgeted-subresearcher-english-v1/notes.md).
- Issue #13's reusable raw-query RAG implementation remains open and is not
  included in this documentation-only Issue #14 closure.
- No holistic iterative-retrieval implementation is active. The retained
  coverage-controller idea would need a separately authorized experiment with
  source-language query realization, retrieval execution, stopping rules, and
  end-to-end answer evaluation.
- The final holdout remains unopened.

## Tried, learned, rejected, retained

- **Tried:** Qwen 8B at 1,024, 2,048, and 4,096 tokens; KaLM 12B and Harrier
  27B challengers; native-to-English alignment diagnostics; always-on English
  planning; raw top-100 RAG; package-backed and custom nuggetization; deeper
  multilingual retrieval; and a three-case evidence-coverage controller.
- **Learned:** Qwen 2,048 versus 1,024 is statistically unresolved on this
  screen, while 4,096 is directionally worse on all six native headline metrics
  and costs more. Model-to-model differences are also unresolved at 30 source
  qids. The one-shot planner changed English reranked P@10 by only `+0.0091`
  with a confidence interval crossing zero. Multilingual failures were often
  caused by candidate-depth and per-document passage caps rather than a proven
  global embedding failure. Nuggetization compressed evidence but did not
  improve the observed answers over raw top-100.
- **Rejected:** Qwen 4,096, a permanent dual-index ensemble, and English
  translation as the primary query path. Do not promote the one-shot planner or
  nuggetization from the current evidence.
- **Retained:** Qwen 8B with 2,048/256 passages as the single reversible
  retrieval baseline; Qwen 0.6B reranking; raw top-100 cited RAG as the answer
  default; and evidence-coverage checking only as a future design candidate.
  KaLM remains a saved challenger rather than a second production index.

## Next action

Close Issue #14 after this documentation-only record merges. Handle Issue #13's
raw-query RAG implementation separately. Do not start agentic retrieval from
this closure: a future experiment must first freeze source-language follow-up
queries, coverage and stopping rules, retrieval-recovery metrics, answer-quality
metrics, call bounds, and cost caps.
