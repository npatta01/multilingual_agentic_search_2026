# Issue 7 original-query versus planning evaluation

## Preregistered design

This record freezes the twenty-question held-out sample and the complete
comparison before any held-out retrieval outcome is inspected. The experiment
compares the untouched organizer question with the same question plus zero to
six searches from one paid planning call. The planner may do more vector
searches; both arms are trimmed to the same maximum 200-passage Qwen reranker
input.

The selected reranker is `Qwen/Qwen3-Reranker-0.6B` at immutable revision
`e61197ed45024b0ed8a2d74b80b4d909f1255473`. The earlier five-question screen
found it tied with the 4B model at the decision-facing top-20 grade total, so
the smaller-model tie-break was applied. Every passage in both arms is scored
against the untouched organizer question. Planned search text and lane
provenance are hidden from the reranker and judge.

## Sampling

The six prompt-development questions are excluded from the held-out pool. Five
remain the calibration set. Seed `20260823` selected twenty of the remaining
forty-four questions with strata 2 original-only candidates, 8 one-shot-plan
candidates, and 10 iterative-likely candidates. Only the ordered qid-list hash
is tracked; the private manifest retains the actual qids.

## Retrieval and judging

Every lane searches the verified 488,083-passage exact index and retains the
top 100 documents with up to two passages per document. Treatment documents
use RRF with `k=60`; passages within fused documents use reciprocal passage-rank
contribution. Duplicate filtering is limited to Unicode/case/punctuation/
whitespace equality. No semantic duplicate suppression or nuggetization is
performed.

The blinded pointwise judge sees only the untouched question, one passage, and
the frozen 0–3 relevance rubric. A seeded fifty-pair calibration sample must
reach at least 0.80 useful/not-useful agreement and 0.60 quadratic weighted
kappa before held-out judging begins.

The live OpenRouter preflight found that the retained Google route no longer
qualifies for `require_parameters`, data-collection-deny, or ZDR filtering.
Competition questions and corpus passages are not sensitive, so the run pins
the `google-vertex` route with provider fallbacks disabled and performs strict
schema/domain validation locally. This privacy-routing change was frozen before
any valid calibration or held-out planner response and before any held-out
retrieval outcome.

## Decision rule

The primary metric is paired treatment-minus-baseline judged Precision@10 at
`relevance >= 2` after reranking. Retain requires a mean gain of at least 0.05,
a 95% paired-bootstrap lower bound of at least -0.02, and no more than 30%
query-level regressions. Reject when the mean is non-positive or more than half
the questions regress. Otherwise expand once to the remaining 24 eligible
questions without changing the configuration.

## Cost and privacy

Planner spend is capped at $0.10, judge spend at $4.00, and total external
spend at $5.50. Embedding and reranking use local GPU compute when compatible.
All questions, passages, plans, labels, model responses, and caches remain in
ignored private storage and the private Hugging Face Bucket.
