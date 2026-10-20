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
- Submission candidate: the Luna deep-research pipeline uses Luna Pro high for
  the lead and finalizer, Luna high for focused researchers, Luna medium for
  isolated document reads, hybrid passage retrieval and reranking, complete
  document reads, and a one-way English finalizer. Its exact configuration is
  `configs/browsecomp-deep-agent-luna-spike.yaml`; this is a frozen competition
  candidate rather than a replacement for every diagnostic baseline.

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
| 2026-09-26 | Luna agentic deep-research full run v1 | Retain frozen Global and Indic submission candidates | [`reports/experiments/mast-agentic-deep-research-full-v1/notes.md`](reports/experiments/mast-agentic-deep-research-full-v1/notes.md) |

## Additional retained and active work

- The merged Luna deep-research run produced strict-validator-clean Global
  and Indic candidates with 1,200 track rows. All 1,200 selected rows resolve
  to a checksummed private raw trajectory; 96 cross-track selections reuse the
  same trace, leaving 1,104 unique selected trajectories. The frozen artifacts
  are submission-ready but still await portal receipts. See the
  [full-run record](reports/experiments/mast-agentic-deep-research-full-v1/notes.md),
  [submission ledger](submissions/mast-2026/SUBMISSION_LEDGER.md), and
  [trace manifest](submissions/mast-2026/agentic-run-traces-20260926/README.md).

- The serverless interactive retrieval contract is now passage-first: retrieve
  128 dense passages and up to 32 positive-scoring BM25 passages, deduplicate
  exact passage IDs, rerank the complete remaining union with Qwen, then group
  by document and return up to 10 documents with up to 3 passages each. The
  earlier pre-rerank document aggregation and equal-weight document RRF path is
  removed. Its first live German canary returned 10 documents and 19 passages
  without underfill in 7.368 seconds of service time, but the top candidate
  failed an explicit track-23 constraint and the result was not answer-ready.
  Keep this as a focused-researcher retrieval tool and measure warm latency
  before changing depth. See the
  [`canary record`](reports/experiments/mast-serverless-passage-first-canary-v1/notes.md).
- The optimized RunPod load-balanced retrieval endpoint passed its smoke and
  five-query warm canaries against the immutable full-corpus release. The five
  searches all returned HTTP 200, eight documents, and no underfill; external
  latency ranged from 1.429 to 2.130 seconds with a 1.798-second mean. Mean
  service compute was 1.393 seconds, about 88% of it reranking. Application
  readiness varied from 69 to approximately 99 seconds after worker start;
  regional `US-IL-1` capacity can add scheduling delay. Retain minimum zero,
  maximum five, one GPU execution slot per worker, and the 180-second idle
  timeout. Defer concurrency changes. RunPod returned no Serverless GPU/VRAM
  telemetry for this worker. See the
  [`five-query record`](reports/experiments/mast-serverless-retrieval-canary-v3/notes.md)
  and the earlier
  [`optimized smoke`](reports/experiments/mast-serverless-retrieval-canary-v2/notes.md).
- The Luna reader baseline completed 1,050 query-language rows across 21
  languages using one untouched native-language search, top-500 dense
  retrieval and reranking, one question-aware reader over the top 50 passages,
  and one answer stage, each with one permitted repair. It is retained as the
  single-query baseline, not as evidence that retrieval is solved: valid reader
  audits recorded an unresolved evidence need for 653 cases (62.19%), while 181
  invalid-reader cases had no valid needs assessment. The corrected V2 artifact
  revision removed six automatically injected fallback citations without new
  provider calls, preserved the other 1,044 case envelopes byte-for-byte, and
  passed strict validation for all 24 track-language files and both archives.
  See the
  [visual overview](docs/luna-reader-baseline.md),
  [`notes`](reports/experiments/mast-luna-reader-baseline-v1/notes.md),
  [`manifest`](reports/experiments/mast-luna-reader-baseline-v1/manifest.yaml),
  [`metrics`](reports/experiments/mast-luna-reader-baseline-v1/metrics.json),
  [archived run configs](configs/archive/mast-luna-reader-baseline-v1/README.md),
  and [submission ledger](submissions/mast-2026/SUBMISSION_LEDGER.md).
- English agentic-search development is now closed on the released questions.
  The corpus-only raw top-100 path is frozen as the default; parametric fallback
  is rejected, and fixed-500 subresearch remains an optional English diagnostic
  rather than a promoted answer path. This permits a bounded native-query
  multilingual pilot while making no claim that agentic recovery beat the
  control. See
  [`reports/experiments/mast-english-agentic-phase-closure-v1/notes.md`](reports/experiments/mast-english-agentic-phase-closure-v1/notes.md).
- The stricter sequential fixed-500 English development run is complete on all
  18 cases that the raw-query control did not mark answer-ready. It recovered
  new grounded facts for 9 cases and ended with 2 internally supported and 16
  partial cases. Only 33 of 480 read documents yielded accepted evidence. The
  stricter audit corrected a prior false-positive support label, but did not
  improve the supported count or retrieval efficiency. Retain the generic
  subresearcher mechanics and evidence contract; do not promote the current
  dense-only recovery policy or increase its budget. See
  [`reports/experiments/mast-fixed500-english-development-closure-v1/notes.md`](reports/experiments/mast-fixed500-english-development-closure-v1/notes.md).
- The generic evidence-obligation contract spike passed seven heterogeneous
  synthetic question shapes and a real zero-provider non-entity CLI smoke. It
  retains immutable intent, versioned needs with acceptance conditions,
  persistent grounded evidence relations, validated JSON-resumable state,
  optional cited derivations, hard global 8/40 and five-document ceilings, and
  optional entity strategies. Independent adversarial review findings were
  repaired with regression coverage.
  Stored `en-1174` evidence remained validator-compatible, but the old LLM
  responses were missing from durable cache, so a current credential-free model
  replay was not claimed. See
  [`reports/experiments/mast-generic-evidence-contract-v1/notes.md`](reports/experiments/mast-generic-evidence-contract-v1/notes.md).
- The budgeted subresearcher calibration is complete on four previously
  consumed English failures. It recovered answer-relevant identity/linkage
  evidence for one case and candidate-elimination evidence for one case; two
  cases recovered nothing new and none became fully supported. Retain isolated
  extraction, compact packets, adaptive stopping, and mandatory evidence
  indicators, but revise broad single-worker assignments into narrow delegated
  needs and test real full-corpus follow-up retrieval before promotion. See
  [`reports/experiments/mast-budgeted-subresearcher-english-v1/notes.md`](reports/experiments/mast-budgeted-subresearcher-english-v1/notes.md).
- The all-English agentic document stress test is complete as a bounded
  exploratory treatment. It produced 32 structurally cited answers from 50
  queries and stopped after round six because searches five and six added only
  one answer. The design is not promoted over raw RAG; token-aware document
  windows, compact fact memory, and unresolved-query attribution come first.
  See [`reports/experiments/mast-agentic-doc-english-stress-v1/notes.md`](reports/experiments/mast-agentic-doc-english-stress-v1/notes.md).
- Issue #13's reusable raw-query RAG implementation remains open and is not
  included in this documentation-only Issue #14 closure.
- A bounded English iterative-retrieval implementation now exists, with fixed
  candidate depth, isolated document extraction, compact worker packets, and
  hard per-case budgets. It has not been promoted for multilingual use or as
  the default English answer path.
- All released English queries have now been consumed for exploratory
  development. The final holdout remains unopened.

## Tried, learned, rejected, retained

- The current-commit deep-research context canary retained a 160,000-token
  compaction trigger, 16 recent messages, a 100,000-token tool-context trigger,
  four recent tool results, and a 300-second provider timeout. On `cy-553`,
  summarization fell from 52 calls to 8 while the correct answer and explicit
  uncertainty survived six researcher handoffs. Runtime fell from 899.6 to
  792.1 seconds; cost rose from $0.36384 to $0.54435 because the lead requested
  more substantive verification. A 128,000 completion-token variant stalled
  for more than six minutes and was rejected; retain 65,536. See the
  [context-tuning canary](reports/experiments/2026-09-26-deep-research-context-tuning-canary.md).

- The pinned BrowseComp-Plus search/read interface is live-validated against
  three multilingual cases. All used the untouched native question first and
  recovered the expected exact answer; one hard case required 16 searches and
  two reads. Retain the backend boundary and full-document tool. The agent loop
  remains experimental because search efficiency varied sharply and one final
  explanation ignored the English-output rule. See
  [`reports/experiments/mast-browsecomp-plus-agent-canary-v1/notes.md`](reports/experiments/mast-browsecomp-plus-agent-canary-v1/notes.md).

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
  improve the observed answers over raw top-100. Bounded subresearchers can
  recover new evidence without placing raw documents in main context, but the
  stricter fixed-500 treatment's 6.9% useful-document yield is too low for
  default use.
- **Rejected:** Qwen 4,096, a permanent dual-index ensemble, English translation
  as the primary query path, and parametric/world-knowledge fallback. Do not
  promote the one-shot planner or nuggetization from the current evidence.
- **Retained:** Qwen 8B with 2,048/256 passages as the single reversible
  retrieval baseline; Qwen 0.6B reranking; raw top-100 cited RAG as the answer
  default; and the fixed-500 subresearcher implementation only as an optional
  bounded recovery path. KaLM remains a saved challenger rather than a second
  production index.

## Next action

Submit the exact frozen Global and Indic agentic archives without regenerating
their records, then record observed portal receipts and scores in the
submission ledger. For analysis and any paper, use the checksummed private
trace release and sanitized selected-run metrics; distinguish model-reported
support from external accuracy. Any future rerun must add durable model-call
caching and bind immutable serving-image and corpus-release digests into every
case identity before spending provider budget.
