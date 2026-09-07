# English agentic-search phase closure

## Outcome

Close tuning on the 50 released English questions. Freeze the corpus-only
answer path and its evidence boundaries, then begin a small non-English pilot.
This is readiness to test multilingual behavior—not evidence that agentic
recovery outperforms the raw-query control.

## Frozen default path

```text
untouched original query (searched at least once)
                    |
                    v
Qwen3-Embedding-8B passage retrieval
                    |
                    v
top 500 distinct documents, up to 8 passages/document
                    |
                    v
Qwen3-Reranker-0.6B
                    |
                    v
raw top 100 passages -> concise English answer with corpus citations
```

The default path uses only the fixed competition corpus. It does not use
parametric/world-knowledge fallback, live-web evidence, always-on query
planning, or a promoted lexical lane.

## Frozen optional recovery boundary

The implemented document-focused researcher remains available only as a
bounded diagnostic treatment:

```text
main researcher: full question + compact requirement/evidence ledger
                    |
        one unresolved need per assignment
                    v
subresearcher: assignment-only context + grounded anchors
                    |
          focused dense corpus retrieval
                    |
       rerank 500 passages; read <=5 documents
                    |
      isolated fact extraction + local reflection
                    |
 compact evidence packet (queries tried, documents read,
 facts, contradictions, remaining gap, usage)
                    |
                    v
main researcher merges evidence and always returns an answer
with a visible support/uncertainty indicator
```

Workers do not receive the complete original question or unrelated needs.
Previously read documents may be re-extracted for a different requirement.
Facts require corpus provenance; raw documents stay outside the main research
context.

## Decision evidence

- The untouched original query was verified for all 50 English questions.
- On the 18 cases not marked answer-ready by the raw-query control, strict
  fixed-500 recovery found new grounded facts in 9 cases but ended with only 2
  internally supported and 16 partial cases.
- Only 33 of 480 documents read by subresearchers yielded accepted facts. More
  unconditional search/document budget was therefore not justified.
- Assignment-only worker context fixed observed cross-requirement drift and
  token pollution on the focused acceptance case.
- A complete 488,083-passage scan showed that one decisive linkage source was
  absent from the closed corpus, proving that some partial outcomes cannot be
  repaired by ranking or larger closed-corpus budgets.
- Parametric fallback was cheap but unsafe: of four independently checked novel
  guesses, only one was correct. It is excluded from the selected design.

These are development findings on consumed questions. No organizer gold answers
were available, and the final holdout remains unopened.

## Retained, rejected, and deferred

Retained:

- untouched original-query search;
- Qwen3-Embedding-8B and Qwen3-Reranker-0.6B at their pinned revisions;
- raw top-100 cited RAG as the default answer path;
- compact requirement and evidence ledgers;
- document-focused, assignment-isolated subresearchers as an optional recovery
  experiment;
- explicit uncertainty indicators and an answer for every question.

Rejected from the selected answer path:

- parametric/world-knowledge fallback;
- live-web evidence;
- complete-question context for subresearchers;
- always-on planning;
- larger unconditional search or document budgets.

Deferred rather than promoted:

- lexical+dense candidate fusion;
- missing-requirement reranking of the existing raw top 100;
- agentic follow-up realization in non-English languages.

## Multilingual entry gate

The next run should be a bounded engineering pilot, not a benchmark claim:

1. Select a few non-English development queries without opening the final
   holdout.
2. Search each untouched native-language query at least once using the frozen
   default path.
3. Keep retrieval depth, reranker, answer prompt, corpus-only evidence policy,
   and citation validation unchanged.
4. Record retrieval/reranking latency, answer citations, missing evidence, LLM
   calls, GPU time, and cost.
5. Do not enable multilingual planning or agentic follow-up in the first run.
   Add one change at a time only after the native-query control is recorded.

## Source records

- `reports/experiments/mast-fixed500-english-development-closure-v1/notes.md`
- `reports/experiments/mast-adaptive-recovery-scope-audit-v1/notes.md`
- `reports/experiments/mast-parametric-fallback-bad-eighteen-v1/notes.md`
- `reports/experiments/mast-local-reranker-query-validation-v1/notes.md`

