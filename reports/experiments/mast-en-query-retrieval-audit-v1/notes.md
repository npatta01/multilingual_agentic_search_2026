# English query retrieval audit

## Summary

All 50 pinned English MAST questions are complex clue-based questions. Only 7
(14%) look plausible as original-query-only retrieval candidates. One bounded
planning pass is the smallest sensible default: it can return zero subqueries
for those candidates and 1–3 complementary searches for the other 43 (86%).

Twenty-four questions (48%) contain a likely hidden entity-to-detail dependency
or an exhaustive comparison that could still require iterative follow-up after
the one-shot baseline. This finding motivates, but does not yet validate, a
later agentic retrieval treatment.

HyDE is not recommended as the default. Nine questions (18%) have sufficiently
semantic or document-description-heavy wording to justify a secondary dense
retrieval expansion ablation. The original query must remain a retrieval lane,
and any HyDE expansion must be fused rather than searched alone.

## Method

The audit covered all 50 rows in the English config of the pinned query dataset.
Each question received one mutually exclusive, pre-retrieval route label:

- `original_only_candidate`: unusually strong lexical anchors make the original
  question a plausible direct retrieval input.
- `one_shot_plan`: independent clue bundles can be converted into bounded,
  parallel subqueries before retrieval.
- `iterative_likely`: a later search probably depends on an entity or document
  discovered by an earlier search, or the question requires an exhaustive set
  join.

These are manual structural judgments, not retrieval metrics. The private
executed notebook verifies query/label completeness and exports the aggregate
counts without displaying or embedding plaintext query text.

## Results

| Route | Questions | Share |
| --- | ---: | ---: |
| Original-only candidate | 7 | 14% |
| One-shot planning recommended | 19 | 38% |
| Likely iterative follow-up | 24 | 48% |

Planning is therefore structurally useful for 43 of 50 questions (86%). HyDE is
worth a secondary-lane ablation for 9 of 50 questions (18%).

## Observations

The dominant problem is not translation or ordinary query rewriting. It is
evidence topology: the question often describes an unknown entity through
several sources and asks for a final detail found only after that entity or a
specific document is identified.

For the current non-agentic stage, the planner should reason in English and emit
0–3 executable English subqueries. The controller should always search the
untouched original question too, fuse all result lists, and preserve query-lane
lineage for evaluation.

## Limitations

No corpus retrieval, reranking, answer generation, qrels scoring, or answer
accuracy evaluation was run. The route labels estimate likely retrieval needs
from question structure and must be validated with a controlled ablation.

HyDE candidacy does not imply that a hallucinated hypothetical answer is safe.
The proposed treatment is a short document-style evidence description used only
for dense retrieval and fused with the original and planned subquery lanes.

## Decision

Retain a one-shot planner as the next experimental treatment. Compare it against
an original-only baseline before implementing iterative retrieval. Add a HyDE
secondary lane only as a separate ablation, not inside the default planner.

## Artifacts

Tracked sanitized evidence is in this directory. Query labels, the executed
notebook, aggregate private output, and plaintext queries remain private. A
durable copy is stored in the private Hugging Face Bucket under
`experiments/mast-en-query-retrieval-audit-v1`.
