# Optimized local reranker query validation

## Result

Retain optimized local Transformers. On four familiar difficult English cases,
it reproduced all cloud top-5, top-10, and top-50 candidate memberships and 78
of 80 top-20 memberships when scoring the same 500 passages. Mean absolute
score differences were small. The runtime change did not materially degrade
ranking.

A fixed 500-passage hard ceiling is less clearly safe. On eight familiar cases,
the first 500 dense candidates contained an average 3.875 of the exhaustive
reranker's top five documents; `en-174` and `en-865` retained only two each.
However, the displaced documents were mostly secondary or nonproductive in the
saved agent run. Across all 166 searches, a counterfactual 500-cap replay kept
378 of 419 previously fact-yielding documents and retained all target-fact and
identity-link evidence used by all 32 previously answer-ready queries.

## Method

The local gate reused round-one retrieval candidates and exhaustive cloud
Transformers scores from the private 50-query English stress test. The local
ROCm container was network-isolated and loaded the pinned Qwen 0.6B reranker
from the existing cache. It scored the first 500 dense candidates for `en-52`,
`en-58`, `en-174`, and `en-865` with the production adapter: FP16, batch size
4, PyTorch SDPA, and internal length bucketing.

Two no-cost saved-artifact analyses followed:

1. an eight-query sweep compared candidate limits from 500 through 2,000
   against exhaustive top-document membership;
2. a 50-query, 166-search replay selected five unseen documents from each
   capped ranking and measured how much previously extracted evidence remained.

No query text, document text, facts, responses, or answers were written to the
benchmark outputs or this report.

## Local equivalence

| Query | 500-passage time | Same-cap top-20 | Same-cap top-50 | Exhaustive top-5 documents |
| --- | ---: | ---: | ---: | ---: |
| `en-52` | 107.5 s | 19/20 | 50/50 | 5/5 |
| `en-58` | 115.5 s | 19/20 | 50/50 | 5/5 |
| `en-174` | 117.7 s | 20/20 | 50/50 | 2/5 |
| `en-865` | 106.8 s | 20/20 | 50/50 | 2/5 |

The four-query run took 447.6 seconds after a 2.1-second model load and averaged
4.48 passage pairs per second. Across 2,000 scores, maximum absolute difference
from the cloud reference was `0.0130194`; the mean of the four per-query mean
absolute differences was `0.0002164`.

The poor exhaustive-document overlap on the last two queries is not a local
model mismatch: both reproduced the cloud top 20 exactly inside the same
500-candidate set. Those exhaustive documents had been removed before the
reranker saw them.

## Candidate-budget finding

| Passage budget | Mean exhaustive top-5 document overlap | Worst case |
| ---: | ---: | ---: |
| 500 | 3.875/5 | 2/5 |
| 750 | 4.125/5 | 2/5 |
| 1,000 | 4.25/5 | 2/5 |
| 1,250 | 4.50/5 | 2/5 |
| 1,500 | 4.625/5 | 2/5 |
| 2,000 | 5.00/5 | 5/5 |

Top-document overlap is deliberately stricter than answer-evidence retention.
In the full saved replay, the 500 cap retained 90.2% of all documents that had
yielded any fact, yet it retained every answer-target fact and identity-link
fact used by the 32 prior answer-ready decisions. This supports 500 as a useful
first tranche, not proof that 500 is a universally sufficient ceiling.

## Decision

Keep optimized Transformers and start each search by reranking 500 passages. If
the subsequent five-document extraction and reflection still lack a blocking
answer-target or identity-link fact, rerank the next 500 candidates from the
same retrieval pool and merge their scores before paying for a new search.
Allow this expansion up to 2,000 passages in the next stress test; the eight
case sweep recovered all exhaustive top-five documents at that depth.

This staged policy preserves the common-case latency while protecting hard
queries such as `en-174` and `en-865`. Expansion should be driven by missing
essential evidence, not by disagreement with an unavailable exhaustive
ranking.

## Limitations

This is not a fresh answer-accuracy evaluation. The queries are consumed, only
four were rerun locally, and the 50-query evidence analysis replayed saved
scores and facts. A changed first-round selection could produce useful facts
from previously unread documents and could also change later reflections and
queries. The replay therefore supports a bounded next policy; it does not prove
that all 32 answers would remain unchanged end to end.

## Artifacts

Sanitized evidence is in this directory. The runner and aggregate JSON outputs
remain ignored under `artifacts/private/local-reranker-query-validation-v1/`.
Their checksums are recorded in the manifest.
