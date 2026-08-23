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

## Execution

Calibration passed the judge gate at 0.96 useful/not-useful agreement and
0.869 quadratic weighted kappa. Held-out planning produced 19 accepted search
lanes across 20 questions. Exact retrieval searched all seven immutable
embedding shards (488,083 passages) in 12.2 seconds and produced equalized
154--193 passage pools. The reranker scored 4,160 unique passages in 402.8
seconds on one A40.

`dstack offer` listed eligible marketplace GPUs, but every corresponding
`dstack apply` preview returned no matching offer. To avoid submitting a blind
job, the bounded reranker was run on a directly provisioned RunPod A40 for 582
seconds (about $0.071). The pod was deleted after the output checksum matched
the local and private-HF copies. This is an execution fallback, not a decision
to stop using dstack in future runs.

## Judge protocol deviation

Gemini returned an HTTP-success error envelope with
`PROHIBITED_CONTENT` for one passage that occupied baseline post-rerank rank 4.
Dropping that passage would have changed only the baseline denominator. Before
aggregate analysis, the policy was changed to discard all Gemini labels for
that question and judge all 57 pooled passages for the question with one
pinned fallback: `openai/gpt-5.4-mini-20260317` on Azure. The prompt and 0--3
rubric were unchanged. A 400-token response could be exhausted by model
reasoning, so the single repair attempt received 1,000 tokens. The private
protocol-deviation artifact records the trigger, hashes, decision order, and
diagnostic costs.

The affected question was a primary-metric tie, so the fallback did not create
the experiment's only treatment win. All other 793 passage labels came from
the frozen Gemini/Google judge; all 57 labels for the affected question came
from the fallback. No arm within a question mixes judge models.

## Held-out result

The pointwise pool contains 850 unique question-passage pairs, all covered
exactly once in the final labels. Independent recomputation confirmed fixed
20-passage arm depths, Precision@10 denominators of 10, complete label
coverage, valid 0--3 grades, and exact retrieval/reranker provenance hashes.

| Arm | P@10 before rerank | P@10 after rerank |
| --- | ---: | ---: |
| Untouched organizer query | 0.185 | 0.230 |
| Organizer query + planned-search union | 0.165 | 0.235 |

The frozen primary result is a mean treatment-minus-baseline P@10 delta of
`+0.005`, with a 95% paired-bootstrap interval of `[0.000, 0.015]`. There was
1 query-level win, 19 ties, and 0 regressions. The planner contributed 44
planned-only passages to treatment top-20 lists, but only three useful
treatment-only passages remained after reranking; three useful baseline-only
passages were also displaced. Top-20 precision was identical at 0.155.

This explains the earlier apparent gap: planning broadens the retrievable pool,
but most added passages are not useful, and the reranker removes nearly all of
the difference. The union is viable and did not regress in this sample, but the
observed gain is one useful top-10 passage on one of twenty questions--far
below the preregistered smallest worthwhile mean effect of 0.05.

## Decision and caveats

The preregistered outcome is **expand** to the remaining 24 eligible English
questions under the same configuration. It is not yet a retain decision: the
sample is small, 95% of questions tied, the confidence interval is narrow only
because almost every paired delta is exactly zero, and no multilingual claim
can be made from this English-only run. No nuggets or nuggetization were used.

Known external-provider spend is at least $1.067, with an estimated total of
about $1.09. Eighteen invalid attempts from interrupted runs lack retained
per-call usage records, so the exact total cannot be reconstructed; this is
reported as an estimate rather than false precision. Including the A40, the
all-in estimate is about $1.16, well below every frozen cap.

The complete private run, checksum manifest, labels, summary, and protocol
deviation are stored at the `private_remote` URI in `manifest.yaml`. A
post-upload dry run reported all 13 files identical, and downloaded copies of
the checksum manifest and held-out summary matched local bytes.

A final credential-free replay validated the complete local label artifact and
returned 850 cache hits, zero provider calls, and $0 additional cost.
