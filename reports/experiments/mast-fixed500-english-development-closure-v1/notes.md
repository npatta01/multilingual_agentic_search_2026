# Fixed-500 English development closure

Date: 2026-09-06 (America/New_York)

## Outcome

Retain the generic main-researcher/subresearcher architecture, strict citation
validation, fixed-500 retrieval checkpoints, and compact evidence handoff. Do
not promote the current dense-only recovery policy as the final English system,
and do not increase the document budget yet.

The current strict policy was completed on all 18 English cases that the prior
raw-query control did not mark answer-ready. It recovered at least one new
grounded fact for 9 of 18 cases and ended with 2 internally `supported` cases
and 16 `partial` cases. The 32 control cases carried forward as answer-ready
were not revalidated under the newer strict requirement ledger, so these two
groups must not be combined into an answer-accuracy claim.

This is development evidence on consumed English questions. No organizer gold
answer was used, and the result is not an unbiased benchmark estimate.

## System tested

The treatment preserved the verified untouched-original-query search from the
control. It then used this generic loop:

```text
verified original-query search and grounded starting evidence
                         |
                         v
main-researcher LLM audits material evidence requirements
                         |
          settled support/contradiction? -- yes --> answer + indicator
                         |
                         no
                         v
delegate one unresolved need to one subresearcher
                         |
                         v
LLM writes one focused English query
                         |
                         v
Qwen3-Embedding-8B searches the full passage index
                         |
                         v
top 500 dense documents, up to 8 passages/document
-> best 500 passages -> Qwen3-Reranker-0.6B
                         |
                         v
read 5 highest-ranked unseen documents in isolated extraction calls
                         |
                         v
reflect after the batch; repeat at most 3 searches / 15 documents
                         |
                         v
return queries tried, documents read, facts, contradictions, and remaining gap
                         |
                         v
main merges the packet and reassesses before any new delegation
```

One need received at most one subresearcher invocation. A case could use at
most four subresearchers. The global limits, including carried-forward work,
were 13 searches and 65 documents. Raw documents remained outside the main
researcher context.

## Aggregate result

The final 18-case aggregate uses the corrected local replay for `en-255`, the
successful remote canary results for `en-798` and `en-553`, and the completed
remote development results for the other 15 cases.

| Metric | Result |
|---|---:|
| Treatment cases | 18 |
| Internally supported / partial | 2 / 16 |
| Cases with new grounded facts | 9 / 18 (50.0%) |
| Accepted facts | 63 |
| Relevant / read documents | 33 / 480 (6.9%) |
| Focused searches | 96 |
| Reranker pairs | 48,000 |
| Subresearcher invocations | 40 |
| Provider calls attributed to final case summaries | 652 |
| Prompt / completion tokens attributed to final case summaries | 3,601,504 / 164,749 |
| LLM cost attributed to final case summaries | $1.047620 |

Across the 82 audited requirements, 26 were supported, 39 partial, 13 missing,
and 4 contradicted. `Supported` means the versioned internal evidence contract
was satisfied with grounded citations; it is not organizer-gold correctness.

The 15-case continuation alone used 81 searches, 405 document reads, 33
subresearchers, 535 provider calls, 2,999,088 prompt tokens, 136,615 completion
tokens, and $0.867124 in reported LLM cost. It produced one newly supported
case (`en-963`). The earlier canary produced the other supported case
(`en-553`). The corrected `en-255` replay remained partial because the prior
claim about birth order was not grounded.

## Failure analysis

### 1. Zero-yield retrieval or extraction

Eight researched cases read 200 documents without accepting one new fact.
This is the largest failure class. In the 15-case continuation, seven of those
cases accounted for 170 document reads classified as irrelevant by the
extractor. One additional case was correctly finalized without research because
its remaining premises were already contradicted by grounded evidence.

This result does not by itself prove that dense retrieval missed the answer.
The `relevant document` label is the extractor's grounded judgment, not a qrel.
The decisive source could be below the five-document cutoff, outside the
reranked 500 passages, absent from the corpus record, or present but rejected
by the extractor. A small independent top-rank adjudication is required to
separate those causes.

### 2. Evidence recovery without requirement closure

Seven partial cases recovered 51 grounded facts but still did not close their
material requirements. The recurring shapes were exact metadata that remained
missing, evidence split across multiple entities or sources without an explicit
link, exhaustive-list questions with incomplete coverage, and noisy clues that
conflicted with otherwise plausible identities. Fact count therefore was not a
good stopping or success metric; requirement closure and linkage were.

### 3. More budget was not a reliable remedy

One successful case required one search and five documents. A partial case used
the full 12 follow-up searches and 60 documents, recovered 15 facts, and still
lacked decisive proof. Nineteen of 33 subresearcher invocations in the 15-case
continuation were zero-yield. This supports adaptive stopping and better
candidate generation rather than a larger unconditional budget.

### 4. The 500-passage boundary worked as configured

Every one of the 81 continuation searches reranked exactly 500 passages and
selected exactly five unseen documents. Those 500 passages represented 160 to
372 distinct documents per search (median 291). The fifth selected document's
best passage appeared at median reranker rank 12 and never below rank 38.

The mechanics therefore did not run out of distinct documents while choosing
five. The unresolved question is whether a decisive document was ranked 6--20,
below the 500-passage pool, absent, or misjudged—not whether the code silently
reranked fewer than 500 passages.

## What changed relative to the earlier 18-case run

The earlier two-wave run also reported 2 supported cases, but one was
`en-255`. The stricter evidence audit showed that its birth-order conclusion
was unsupported, so the current system correctly downgraded it to partial.
`en-963` became supported instead. The supported count stayed at two, but the
new result has a stronger evidence-integrity contract and avoids preserving a
known false-positive support label.

The new policy did not improve efficiency: it used 96 searches and 480
documents versus 93 and 465 in the earlier run, while accepted facts fell from
67 to 63. Its value is cleaner orchestration, stopping, provenance, and
evidence accounting—not a demonstrated retrieval gain.

## Recommended next experiment

Keep the architecture and change only candidate recovery:

1. Before a new corpus search, rerank the control's existing raw top-100
   passages for the one missing requirement. This is the cheapest rescue and
   directly addresses cases such as the earlier `en-58` diagnosis, where the
   answer passage was already in the raw pool.
2. For exact names, dates, titles, identifiers, quotations, and enumerations,
   add a lexical candidate lane and fuse it with dense candidates before the
   same fixed-500 reranker. Lexical retrieval complements dense retrieval; it
   does not replace it.
3. Independently judge the top 20 ranked documents for a small sample of the
   zero-yield cases. This distinguishes candidate-generation/ranking misses
   from extraction false negatives before spending on another full batch.
4. Let the LLM label requirements generically as answer target, necessary
   linkage, or corroborating clue. A supported target plus necessary linkage
   may answer with a visible caveat even when a non-decisive clue is noisy.
5. Freeze the resulting English policy, then compare it end to end against the
   untouched raw-query control on fresh English questions. Multilingual query
   realization remains out of scope until that gate is positive.

Do not increase the 3-search/15-document worker budget unless reflection has a
new grounded lead or identifies a specific source likely to contain the missing
fact. The 12-search/60-document partial case shows that budget alone is not the
binding constraint.

## Runtime, infrastructure, and cost

The remote runs used dstack with an on-demand NVIDIA A40 and the public,
digest-pinned image
`runpod/pytorch@sha256:3e874356857adfa3e8faa3fd913b65bd127f77a0fe2e489513e7775e1c1e16b1`.
Pinned Python dependencies were installed at startup. This path succeeded, so
a GHCR runtime image is optional rather than required.

The successful canonical remote segments cost $1.6432 in GPU rental: $0.3212
for the three-case canary, $0.6898 for development v2, and $0.6322 for
development v3. Two earlier attempts added $0.6812: a $0.2332 credential-failed
canary and a $0.4480 development run that stopped after exposing a final-answer
validation bug. Total measured remote GPU spend for this sequence was $2.3244.

The $1.047620 LLM figure is the sum attached to the final selected case
summaries. It excludes some calls from stopped attempts, while cache replays in
the selected summaries report little or no new provider cost. It is therefore
an attributable final-result figure, not complete billing reconciliation.

A GHCR image would remove startup dependency installation but would not remove
the dominant cold-start work: hydrating and validating the private passage and
embedding artifacts. A persistent dstack volume or packed verified index is
the more relevant optimization for repeated batches. Serverless is useful only
if a warm worker or attached persistent volume can retain that state; a cold
worker per search would be slower and more expensive.

## Reproducibility and artifacts

- Original query searched unchanged: verified for all 50 English questions.
- Embedding model: `Qwen/Qwen3-Embedding-8B`, revision
  `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`.
- Reranker: `Qwen/Qwen3-Reranker-0.6B`, revision
  `e61197ed45024b0ed8a2d74b80b4d909f1255473`.
- Researcher: `openai/gpt-5.6-luna-20260709`.
- Prompt hashes were identical across the selected canary, corrected replay,
  v2, and v3 artifacts: coordinator `1f4c1af2`, assignment `865331c7`,
  extraction `111145f5`, reflection `a2facf69`, packet `76cb0622`, and final
  answer `eafeebeb` (prefixes shown; full hashes are in each frozen manifest).
- Remote development configs:
  `configs/dstack/fixed500-english-development-v2.dstack.yml` and
  `configs/dstack/fixed500-english-development-v3.dstack.yml`.
- Run code revisions: `1cf0d28` (v2) and `7249756` (v3).
- Private verified downloads:
  `artifacts/private/mast-fixed500-sequential-canary-v2-download/`,
  `artifacts/private/fixed500-fallback-v3-en255-rocm2/`,
  `artifacts/private/mast-fixed500-english-development-v2-download/`, and
  `artifacts/private/mast-fixed500-english-development-v3-download/`.
- Private remote output prefixes:
  `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-fixed500-english-development-v2/output`
  and
  `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-fixed500-english-development-v3/output`.
- Selected sanitized summary hashes: canary progress `3c39de79`, corrected
  `en-255` result `393e1666`, development v2 progress `ab7ef86e`, and
  development v3 progress `7b3913b8` (prefixes shown; the corresponding
  `SHA256SUMS` files retain full transport hashes).

All plaintext questions, focused queries, raw documents, extracted facts,
provider responses, and generated answers remain in ignored private artifacts.
