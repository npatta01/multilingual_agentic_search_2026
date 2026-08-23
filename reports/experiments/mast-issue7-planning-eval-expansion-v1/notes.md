# Issue 7 planning-evaluation expansion

## Question answered

The first 20-question pilot found a small positive result and triggered the
single preregistered expansion. This run evaluates the remaining 24 eligible
English questions with the same planner, exact retrieval, candidate-budget
equalization, 0.6B Qwen reranker, pointwise judge, metrics, and decision rule.
The combined analysis therefore covers all 44 eligible questions not used for
prompt development.

The baseline is the untouched organizer question. The treatment keeps that
same query and unions its retrieval with zero to six source-language searches
from one planning call. Both arms receive the same reranker-input budget, and
the reranker always sees the untouched organizer question rather than the
planned searches.

## Execution

Planning made 24 paid calls and produced 25 accepted searches across the 24
questions. A dstack A40 task encoded 49 query lanes into the existing private
Hugging Face cache. Local exact streaming retrieval then searched all seven
immutable shards and 488,083 passages in 11.1 seconds without loading the
embedding model. Candidate pools contained 129--193 passages per arm.

A second dstack A40 task used the pinned `Qwen/Qwen3-Reranker-0.6B` revision to
score 5,015 unique question-passage pairs in 541.7 seconds. Both dstack tasks
exited with status zero. The pointwise Gemini judge covered all 975 unique
pooled pairs; no safety fallback or mixed judge model was needed.

## Results

| Cohort and arm | P@10 before rerank | P@10 after rerank |
| --- | ---: | ---: |
| Expansion 24: organizer query | 0.146 | 0.208 |
| Expansion 24: organizer + planned union | 0.137 | 0.221 |
| Combined 44: organizer query | 0.164 | 0.218 |
| Combined 44: organizer + planned union | 0.150 | 0.227 |

On the 24-question expansion, the paired treatment-minus-baseline P@10 delta
was `+0.0125`, with a 95% paired-bootstrap interval of
`[-0.0125, +0.0417]`. There were 3 wins, 19 ties, and 2 regressions.

Across all 44 questions, the paired delta was `+0.0091`, with a 95% interval
of `[-0.0045, +0.0250]`. There were 4 wins, 38 ties, and 2 regressions. The
planner contributed 107 passages found only by planned lanes to the final
top-20 treatment lists. Thirteen useful passages appeared only in treatment
pools, while nine useful baseline passages were displaced.

## Decision

The final frozen outcome is **inconclusive after expansion**. Planning is
slightly positive and has a low 4.5% query-level regression rate, but its
estimated gain is far below the preregistered `+0.05` smallest worthwhile
effect, and the confidence interval remains compatible with no gain. There is
no second expansion cohort under this protocol.

For the next pilot stage, keep the untouched organizer query as the default
retrieval lane. The planner can remain an experimental alternate, but this
evidence does not justify treating it as the preferred retrieval strategy.
This conclusion applies to the frozen English pilot and does not establish a
multilingual result.

## Cost, cache, and privacy

Expansion-only reported provider spend was `$0.8974`: `$0.0169` for planning
and `$0.8805` for judging. Estimated dstack GPU spend was `$0.0951`, for an
all-in expansion estimate of `$0.9925`. Adding the prior pilot estimate puts
Issue 7 near `$2.15`; all frozen caps were respected.

The complete private run contains 15 files. A fresh download from the private
Hugging Face Bucket passed the root checksum manifest for every decision-facing
payload. A local artifact replay of the reranker loaded no model, and a local
artifact replay of judging produced 975 cache hits, zero provider calls, and
zero new cost. No questions, passages, plans, judgments, or provider responses
are committed to Git.

The canonical private artifact URI and all content hashes are recorded in
`manifest.yaml`.
