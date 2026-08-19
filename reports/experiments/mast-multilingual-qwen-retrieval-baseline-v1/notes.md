# Multilingual Qwen retrieval baseline v1

## Summary

Retain `Qwen/Qwen3-Embedding-8B` with 2,048-token passages and 256-token
overlap as the single, reversible retrieval baseline. This closes embedding and
chunk-size selection for the one-shard development screen; it does not establish
full-corpus or organizer-comparable quality.

## Method

The screen used corpus shard `0000`, 30 development source qids, 20 native
non-English query languages, and 30 English-oracle diagnostic rows. Exact dense
search ranked passages, then collapsed them to unique documents by maximum
passage score. The retained candidate boundary is 100 documents and at most two
passages per document.

External `texttron/BrowseComp-Plus` evidence and gold qrels were evaluated
separately. They are experimental labels, not MAST organizer judgments.

## Results

On 600 native query-language rows, the selected system recorded evidence
nDCG@10 `0.3042`, Recall@10 `0.3230`, and Recall@100 `0.6463`; gold nDCG@10
`0.2662`, Recall@10 `0.4307`, and Recall@100 `0.7487`.

All retained 1,024-versus-2,048 clustered intervals included zero. Qwen 4,096
was directionally worse on every native headline metric and incurred supported
losses on gold nDCG@10 and Recall@10. Qwen-versus-KaLM intervals also crossed
zero at 30 source-qid clusters.

## Observations

The 2,048-token selection is an explicit operational and user-preference
tie-break, not a statistically proven quality win. KaLM remains the strongest
saved challenger, but the project retains only one index.

## Limitations

The shard is positive-enriched and omits most full-corpus distractors. The qrels
are external, per-language estimates are noisy, and `fi-10` is a likely released
query-pair anomaly. No cross-encoder or final-holdout evaluation has run.

## Decision

Retain Qwen 8B at 2,048/256. Reject 4,096 and defer further embedding-model
comparison unless the bounded reranker gate exposes a candidate-recall blocker.

## Artifacts

The complete evidence, uncertainty, language diagnostics, runtime, cost, hashes,
and private Hugging Face Bucket prefixes are recorded in
[`reports/retrieval-baseline-experiment-ledger.md`](../../retrieval-baseline-experiment-ledger.md).
Private queries, passage text, vectors, and raw logs remain outside Git.
