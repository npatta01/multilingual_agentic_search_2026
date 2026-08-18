# Source and report notes

## Reporting job

- Audience: technical.
- Decision: choose the candidate source for the next bounded reranker experiment.
- Scope: shard `0000`, 30 source qids, 20 native languages plus English oracle, 4096-token chunks.
- Baseline: Harrier-OSS-v1-27B versus KaLM-Embedding-Gemma3-12B-2511 with identical queries, corpus passages, qrels, and exact retrieval.

## Required-structure mapping

- Technical summary: `technical_summary`.
- Key findings with visual evidence: `candidate_finding`, `candidate_recall_chart`, `language_finding`, `language_delta_chart`.
- Scope, data, and definitions: `definitions`.
- Methodology and validation: integrated into `definitions` and `robustness_finding`.
- Limitations and robustness: `robustness_finding`, `bootstrap_table`, `limitations`.
- Recommended next steps: `next_step`.
- Further questions: merged into `limitations` because they are direct experimental design dependencies.

## Chart map

| Section | Question | Family / type | Fields | Claim | Palette policy |
|---|---|---|---|---|---|
| Candidate ceiling | How much relevant-document recall reaches the reranker? | Comparison / grouped bar | condition + qrel family, candidate source, Recall@100 | Union has the highest raw ceiling; RRF improves fixed-size top-100 recall | Relaxed multi-category; renderer defaults |
| Language diagnostics | Where does KaLM versus Harrier direction vary? | Comparison / signed bar | language code, KaLM-minus-Harrier evidence Recall@100 delta | Language effects are heterogeneous | Single-root preferred with zero-line context |

## Data-quality checks

- Exact `(qid, language, condition)` keysets and query text hashes match.
- Each model has 630 unique metric rows and 630 candidate rows.
- Stored overall, condition, language, and anomaly-exclusion aggregates recompute from rows within `1e-12`.
- Stored Recall@1/10/50/100/200 recomputes from ranked document IDs and both local qrel files.
- Candidate lists contain 200 unique document IDs per query.
- All 36,081 saved passage vectors per model are float32 and unit-norm within `1e-3`.
- `fi-10` remains in the main result; its exclusion does not change the decision direction.

## Omission and limitation notes

- No runtime comparison: Harrier's final result resumed from corrected cached embeddings.
- No cross-encoder metrics: reranking has not run.
- No organizer-qrel claim: both qrel files are local experiment inputs.
- Browser QA is structural-only because no compatible Chromium executable is installed. The portable report retains semantic chart tables and exact embedded-payload verification.
- Candidate-pair counts are at document grain. Passage expansion depends on the reranker representation and may increase cost.
