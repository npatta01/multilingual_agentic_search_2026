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

- Serving startup fix: runtime image reduced from 19.6 GB to 7.3 GB locally
  (compressed registry layers 10.8 GB to 4.4 GB); added sanitized startup-stage
  timing logs. Seventy-four focused tests and an offline HTTP container smoke
  passed. Deployed and synchronized the Pod template. The ten-minute live check
  exposed no allocated worker, so live GPU behavior remains unverified. Endpoint
  restored to min=0/max=1 with zero workers. See the
  [startup runtime record](reports/experiments/serverless-startup-runtime-20260925.md).

- Refreshed the canonical serving image from current branch code, synchronized
  the Pod template, broadened GPU choices and added a third verified cache region.
  Local container validation passed; live validation still stopped at allocation.
  Eight old GCR image versions were removed after approved retirement of three
  legacy endpoints. Only the new version remains; all checked workers are zero. See the
  [image refresh record](reports/experiments/serverless-image-refresh-20260925.md).


- Serverless placement and cache-region fixes enabled one completed current-branch
  canary: two searches, one follow-up wave, full-document reading, 12 provider
  calls, and $0.03853211 model cost. A reusable private Pod template now matches
  the deployed image and effective environment. Its live Pod startup remained
  slow and was terminated; environment parity is verified, Pod serving is not.
  The endpoint was returned to zero workers. See the
  [deployment parity record](reports/experiments/serverless-pod-parity-20260925.md).


- Additional reader validation on 2026-09-25 UTC completed eight saved pairs
  (seven new source texts and one cache control) and three focused-researcher
  trials for $0.03284470. Review found all 35 reader findings supported, with
  one omitted partial clue. Startup accounting and empty-evidence fallback
  wording defects were fixed. The serverless startup attempt made no model
  calls. A subsequent canary on an already-running shared Pod failed at its
  first search (HTTP 503); its finalizer added $0.00340120, for a session total
  of $0.03624590. The remaining nine cases were not launched. The serverless
  endpoint was verified at zero workers. See the
  [validation record](reports/experiments/simple-reader-validation-20260925.md).
- The branch's isolated reader now selects exact source excerpts, then privately
  writes findings from those excerpts without seeing the question. Every finding
  carries its complete selected evidence group, preventing the writer from
  dropping an identity or qualification excerpt from the exported citation.
  The final five-pair replay returned 36 findings with no definite unsupported
  overclaims found in manual review. Two real focused-researcher replays against
  saved search results completed; full retrieval-to-final-answer quality remains
  untested under this reader change. Cost across this change's bounded trials:
  $0.05774530, with no GPU. See the
  [current reader record](reports/experiments/simple-isolated-document-reader-20260924.md).
  Earlier one-shot, location, and window/anchor failures are retained in the
  [prior trial record](reports/experiments/plain-document-reader-trial-20260924.md).

- The source-location reader returned structurally valid outputs for nine
  saved question–document pairs, but manual review found unsupported location
  selections or absence claims in seven. A generic prompt correction improved
  four replayed pairs but left two attribution failures. Retain the reader
  experiment; do not promote location validity as semantic grounding. See the
  [pair validation](reports/experiments/reader-location-pair-validation-20260924.md).

- The agentic lead-handoff correction is an offline-verified PR experiment.
  Researcher synthesis now selects a small set of decisive validated quotes
  for the lead, which can inspect a report's withheld validated quotes on
  demand without another search or read. Full evidence remains available to
  finalization. Saved
  hard-case replay reduced lead packet characters by 59.6–69.5%; answer quality
  under this change is not yet live-validated. A two-turn live lead replay now
  confirms that a source-linked note survives to the next turn while uncovered
  reports remain active; the exact repeat made zero provider calls. Two full
  canaries could not start because RunPod allocated no GPU worker. See the
  [handoff record](reports/experiments/2026-09-24-lead-evidence-handoff.md)
  and [live replay](reports/experiments/2026-09-24-lead-handoff-live-replay.md).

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

Run a bounded non-English native-query pilot using the frozen corpus-only
default: untouched query, unchanged retrieval/reranking depths, raw top-100
answer context, and strict corpus citations. Treat it as an engineering and
failure-attribution check, not an accuracy estimate. Do not enable translation,
planning, lexical fusion, or agentic follow-up in that first run; introduce at
most one treatment after the native-query control is recorded. The released
English questions remain closed for further tuning, and the final holdout stays
unopened.
