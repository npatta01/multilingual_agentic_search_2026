# Qwen chunk follow-up: advisor synthesis

**Reviewed:** 2026-08-18
**Decision:** choose Qwen `2,048/256`; reject `4,096/512` for the reversible
retrieval baseline.

## Panel outcome

Three independent subscription-authenticated lanes reviewed the same frozen,
privacy-safe packet read-only:

- Claude Fable, max effort: **2,048/256; no blocker**
- Codex GPT-5.6 Sol, xhigh: **2,048/256; no blocker**
- Gemini 3.1 Pro High: **2,048/256; no blocker**

The agreement is advisory, not a vote that supersedes the artifacts. The
verified evidence supports the same conclusion.

## Calibrated finding

- Qwen 4,096 has the weakest point estimate on all six native headline
  metrics and the highest observed embedding time and memory. Relative to
  2,048, its native gold nDCG@10 and Recall@10 losses have unadjusted 95%
  source-qid-clustered intervals below zero. Four other intervals include
  zero. Because several correlated metrics were inspected without a
  multiplicity adjustment, record this as consistent moderate evidence plus
  operational cost dominance—not universal proof that 4,096 is worse.
- Every previously retained 2,048-minus-1,024 clustered interval includes
  zero. This is not evidence of equivalence. Qwen 1,024 retains about a
  1.7-point evidence nDCG@10 and Recall@10 point-estimate lead. Qwen 2,048 is
  selected as the user-accepted tie-break: it is close to the 1,973-token
  median document, halves the passage count, preserves nearly identical gold
  early-rank quality, and remains reversible because the complete 1,024
  artifacts are retained.

## Advisor concerns independently checked

- **No silent embedding truncation:**
  `src/mast_retrieval/models/hf_embedding.py` tokenizes with
  `truncation=False` and raises above the configured 40,960-token model limit.
  The paid-run smoke embedded real 4,088–4,096-token passages successfully.
- **Aggregation is explicit MaxP:** `src/mast_retrieval/quick_screen.py` uses
  `numpy.maximum.at` to select each document's maximum passage score before
  ranking unique documents.
- **English oracle does not rescue 4,096:** on the 30 English-oracle rows,
  4,096 is below 2,048 on evidence nDCG@10 and Recall@10 and on all three gold
  headline metrics; evidence Recall@100 is the exception (+1.02 points).
- **Scope remains bounded:** one positive-enriched shard, 30 source qids,
  external qrels, and unopened holdout. This selects a reversible development
  baseline only.

## Next bounded action

Run one zero-shot multilingual cross-encoder screen on the saved Qwen
2,048/256 top-document candidates. Keep candidate depth in unique documents,
use identical deterministic reranker inputs, and log input token counts,
truncation rate, document-token coverage, latency, memory, GPU-hours, and cost.
Do not open the holdout. A separate completion-triggered teardown monitor is a
precondition for any paid run because the provider deadline failed during this
follow-up.

## Provider summary

All three configured lanes passed preflight. Claude used a Claude.ai Max
subscription; Codex used ChatGPT subscription authentication; Gemini used an
Antigravity account session whose billing tier the CLI does not expose. No API
keys or cloud-billing credentials were used.
