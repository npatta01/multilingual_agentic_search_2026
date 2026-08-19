# Advisor review synthesis

## Review configuration

Two frozen, repository-grounded packets were reviewed independently by three available lanes:

- Claude Fable, authenticated through a Claude Max subscription.
- Codex GPT-5.6 Sol with xhigh reasoning, authenticated through a ChatGPT subscription.
- Gemini 3.1 Pro High, authenticated through Antigravity account OAuth; the CLI did not verify its billing tier.

No API-key or cloud-billing environment credentials were passed to the panel. The review was read-only.

## Round 1: early-ranking findings

All reviewers agreed that Recall@10 and nDCG@10 were insufficient for selecting a retriever that would feed a top-100 reranker. They required candidate Recall@100, candidate overlap, and source-qid-clustered uncertainty. Two reviewers recommended treating both models as peers; one allowed KaLM as an operational first arm but required Harrier as a matched control.

## Round 2: candidate-ceiling findings

All reviewers supported using the deduplicated Harrier-plus-KaLM top-100 union as the diagnostic pool for a pointwise reranker experiment. They agreed that KaLM's approximately two-point native Recall@100 lead was provisional because its clustered interval crossed zero. Two reviewers accepted KaLM as a reversible single-model native tie-break; one preferred no primary designation.

The most important review correction was the unequal-depth confound: a roughly 165-document union was being compared with 100-document single-model lists. The panel requested a zero-cost depth-matched check, single-model Recall@200, and a fixed-size fusion diagnostic.

## Correction integrated after review

The requested artifact-only analysis was added:

- Native union-of-top-100 versus the better single model searched to each query's union depth: +2.42 percentage points on evidence qrels and +1.05 points on gold qrels; both clustered intervals cross zero.
- Native RRF-60 top 100 versus the better single top 100: +3.23 points on evidence and +2.60 points on gold; the evidence interval is just above zero and the gold interval crosses zero.
- At Recall@200, Harrier is higher on native evidence qrels while KaLM is higher on native gold qrels.

This correction narrows the recommendation: use the full union for one diagnostic pointwise scoring pass because it enables matched subset comparisons, but do not treat the raw six-to-eight-point union gain as a cost-matched complementarity estimate or as evidence for a permanent dual-retriever deployment.
