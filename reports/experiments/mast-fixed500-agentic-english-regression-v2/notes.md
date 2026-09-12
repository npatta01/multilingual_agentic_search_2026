# Fixed-500 coordinated English regression

## Outcome

The bounded agentic document treatment is complete for the 18 English cases
that the prior raw-query RAG control did not mark answer-ready. It recovered at
least one new accepted fact for 10 of 18 cases and moved 2 cases to internally
`supported`; 16 remained `partial`. The other 32 English cases were carried
forward from the control and were not rerun through the agentic treatment.

This is useful evidence recovery, but it is not enough to promote the agentic
path as the default. Only 39 of 465 read documents yielded accepted evidence,
and 8 of 18 cases recovered no new facts. The result also has no organizer gold
answers, and these released English questions were used during development.
Treat the run as an engineering regression, not an unbiased accuracy estimate.

## System tested

The control searched every untouched original English query and retained the
deeper raw-RAG pool: top 500 distinct documents, up to eight passages per
document, Qwen 0.6B reranking, and the raw top 100 passages.

For each unresolved case, the treatment used this loop:

```text
main researcher identifies one missing evidence need
        |
        v
up to 2 atomic subresearchers per wave
        |
        v
focused dense search over the full passage index
        |
        v
rerank exactly the first 500 passage candidates
        |
        v
select at most 5 unseen documents from those passages
        |
        v
isolated document-window fact extraction -> reflect
        |
        +-- repeat within worker, at most 3 searches / 15 documents
        |
        v
compact evidence packet back to main researcher
        |
        +-- optional second wave after grounded progress
        v
answer with supported / partial / best-effort indicator
```

The main researcher never received raw document text. Each worker returned its
queries, documents reviewed, accepted fact IDs, candidate changes, rejected
leads, contradictions, remaining gap, suggested next investigation, and usage.
Global per-case ceilings, including the already completed original search,
were 13 searches and 65 documents.

## Aggregate treatment result

| Metric | Result |
|---|---:|
| Treatment cases | 18 |
| Internally supported / partial / best effort | 2 / 16 / 0 |
| Cases with at least one new accepted fact | 10 / 18 (55.6%) |
| Cases with no new accepted facts | 8 / 18 (44.4%) |
| Accepted facts | 67 |
| Relevant / read documents | 39 / 465 (8.4%) |
| Focused searches | 93 |
| Fixed reranker pairs | 46,500 |
| Subresearcher invocations / coordinator waves | 50 / 28 |
| Provider calls / cache hits | 592 / 93 |
| Prompt / completion tokens | 2,844,157 / 136,921 |
| Reported model cost | $0.862641 |
| Summed per-case wall time | 5,432.1 seconds |

`Supported` means the model's versioned evidence requirements were satisfied
with grounded citations. It does not mean the answer was verified against an
organizer gold answer. `Partial` still returns an answer, as required, together
with an unresolved-evidence indicator.

## Per-case result

| QID | Status | New facts | Relevant / read docs | Searches | Reported model cost |
|---|---|---:|---:|---:|---:|
| en-149 | partial | 0 | 0 / 15 | 3 | $0.031652 |
| en-156 | partial | 0 | 0 / 20 | 4 | $0.035219 |
| en-174 | partial | 4 | 2 / 45 | 9 | $0.082176 |
| en-255 | supported | 2 | 1 / 25 | 5 | $0.036499 |
| en-354 | partial | 0 | 0 / 10 | 2 | $0.020572 |
| en-362 | partial | 16 | 9 / 35 | 7 | $0.089887 |
| en-371 | partial | 0 | 0 / 20 | 4 | $0.031496 |
| en-408 | partial | 0 | 0 / 20 | 4 | $0.028669 |
| en-553 | supported | 4 | 4 / 15 | 3 | $0.016399 |
| en-618 | partial | 6 | 3 / 35 | 7 | $0.083636 |
| en-679 | partial | 2 | 1 / 35 | 7 | $0.059223 |
| en-798 | partial | 4 | 4 / 35 | 7 | $0.035640 |
| en-865 | partial | 0 | 0 / 20 | 4 | $0.000000 |
| en-943 | partial | 0 | 0 / 20 | 4 | $0.041226 |
| en-963 | partial | 2 | 2 / 25 | 5 | $0.052771 |
| en-1110 | partial | 14 | 6 / 35 | 7 | $0.086390 |
| en-1174 | partial | 13 | 7 / 35 | 7 | $0.085216 |
| en-1264 | partial | 0 | 0 / 20 | 4 | $0.045969 |

## What the run says

1. **Subresearchers can recover evidence without polluting main context.** Ten
   cases gained grounded facts, and all raw document reading remained isolated
   inside workers.
2. **Document selection is still the main efficiency gap.** The extractor
   accepted evidence from only 8.4% of read documents. In all eight zero-recovery
   cases, every selected document was classified as irrelevant to the assigned
   need. Without passage-level relevance judgments, this cannot yet distinguish
   retrieval/ranking misses from extractor false negatives.
3. **More budget alone is not the answer.** Positive cases sometimes used seven
   to nine searches, but several failures consumed 15--20 documents without one
   accepted fact. The next test should improve candidate generation or ranking
   before raising the 13-search / 65-document ceiling.
4. **Structured-output failure needed explicit containment.** Early partial runs
   exposed truncated JSON, invalid fact references, and provider envelopes with
   no text. The retained implementation retries once with a larger output budget,
   validates every repaired response, and then uses a conservative stage-specific
   fallback that cannot invent facts. Empty-evidence workers now close without an
   unnecessary packet call.
5. **The final evidence audit passed.** It rechecked 18 unique QIDs, all 93
   fixed-500 searches, 465 unique selected documents, 78 grounded extracted
   facts, and 108 final citation references. No quote-grounding, unknown-citation,
   repeated-document, status, or original-query provenance errors remained.

## Runtime and cost

The optimized Transformers/CUDA reranker on an A100 sustained roughly 31--34
pairs per second for the 500-passage reranking step. Moving exact dense matrix
scoring from CPU to CUDA reduced a representative first search from 130.87 to
31.97 seconds without changing the fixed-500 boundary.

The $0.862641 figure is only the model cost reported by the three completed
canonical segments. It excludes provider work in discarded debugging attempts
and the GPU rental. The A100 was deleted after 11,488 seconds at $1.59/hour,
an approximate infrastructure cost of $5.07. Its final inventory check was
empty.

## Decision

Retain this implementation as a bounded recovery path for cases where the raw
top-100 control is missing essential evidence. Do not promote it as an
always-on replacement yet. Before promotion, compare it end to end on fresh
English questions with valid-citation answer accuracy, evidence recovery,
abstention indicators, calls, latency, and total cost. The next retrieval
experiment should compare the current focused dense candidate generation with
a stronger candidate/ranking alternative on data not used to tune this design.

## Reproducibility and privacy

The corpus, embeddings, reranker, prompts, code hashes, original-query
provenance, starting evidence pools, and dollar caps were frozen before each
canonical segment. Plaintext queries, raw documents, generated facts and
answers, provider responses, caches, and logs remain under ignored private
paths.

Implementation commits through the completed run are `618d323`, `89d44a5`,
`7e3f055`, `82dae67`, `ff55275`, `14c29be`, `fa9cdd4`, `d808c86`, and
`182ab85`.

Private canonical artifacts:

- corrected gate: `artifacts/private/fixed500-agentic-english-v2/gate-en-174/`
- first seven remaining cases: `artifacts/private/fixed500-agentic-english-v6/full-remaining-17/`
- final ten remaining cases: `artifacts/private/fixed500-agentic-english-v7/tail-10/`
- discarded-run diagnostics: `artifacts/private/fixed500-agentic-english-debug-logs/`
