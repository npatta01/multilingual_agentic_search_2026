# Adaptive recovery scope audit

## Summary

Retain requirement-specific rereading and compact anchor propagation, but reject
the current subresearcher context boundary. The two-case trial recovered the
known missing evidence for `en-354` and prevented identity drift for `en-174`.
The corrective `en-174` rerun then exposed the dominant remaining flaw: a worker
still sees the entire original multi-requirement question, so it expands beyond
its assignment and spends searches on needs owned by the coordinator.

## Method

Both runs reused the verified untouched-original-query search. Each focused
search reranked 500 passages with Qwen3-Reranker-0.6B and selected up to five
documents for isolated fact extraction. Full dense retrieval used
Qwen3-Embedding-8B only after the original top-100 candidate pool was
insufficient. BM25 was not used. The main researcher received compact grounded
facts and evidence packets rather than raw documents.

The first run tested `en-354` and `en-174`. A second `en-174` run added generic
LLM instructions for evidence reconciliation and raised the worker-invocation
ceiling from four to eight while retaining the global 13-search/65-document
limit.

## Results

### Two-case run

- `en-354` became supported after one focused search and five document reads.
  A previously read document was deliberately re-extracted for the missing
  requirement and yielded the required birth evidence.
- `en-174` kept the established artist anchor in every follow-up, eliminating
  the prior drift to unrelated artists. It remained partial after seven searches
  and 35 document reads.
- Aggregate: one supported case, one partial case, 8 searches, 40 documents,
  8 relevant documents, 71 provider calls, `$0.10357323` model cost, and
  `$0.3890` GPU cost.

### Corrective `en-174` rerun

- The run remained partial and its requirement ledger regressed from one
  supported plus three partial requirements to zero supported, two partial, and
  two missing requirements.
- Four workers consumed 11 searches and 55 documents; only four documents
  yielded accepted evidence.
- The first worker recovered the evidence for its assigned identification need,
  then used its remaining searches on unrelated requirements because the full
  original question remained visible. Its final packet consequently judged the
  assignment against the whole question and downgraded it to partial.
- The same scope leak recurred in later workers. The global search budget was
  exhausted before the album-count-and-awards need received a worker.
- Cost: `$0.11931898` model and `$0.5703` GPU.

## Observations

The result does not support increasing search or document budgets. The rerun
read more material but recovered fewer relevant documents: 4/55 versus 8/40 in
the two-case run. The coordinator/worker boundary, not candidate volume, is the
next variable to change.

The GPU path itself is usable, but cold-node data locality is poor. The first
task took about 48 minutes and the one-case rerun about 66 minutes; their actual
query loops accounted for roughly 14 and 16.5 minutes respectively. Serial
restoration of seven cached embedding shards and synchronous uploads of small
LLM cache records dominated the remaining time.

## Limitations

These are development cases and cannot estimate unbiased leaderboard accuracy.
The second run changed prompts and worker capacity together, so it diagnoses
the observed scope leak but does not isolate a causal effect size for either
change. Provider sampling also makes single-run comparisons noisy.

## Decision

- Retain: untouched original-query control, requirement ledger, focused
  retrieval, up to five document reads per search, requirement-specific
  rereading of known documents, compact fact packets, and grounded-anchor
  propagation.
- Reject: giving each subresearcher the complete original question.
- Next smallest test: give a worker only its atomic assignment, compact grounded
  anchors, attempted queries, and local budget. Keep the full original question
  exclusively in the main researcher. Verify on `en-174` that a worker stops
  when its assigned need is supported and cannot report unrelated requirements
  as its remaining gap.
- Before a larger English run, use a persistent dstack volume or a prepacked
  immutable index artifact and batch L2 cache writes so disposable-node startup
  does not dominate cost and latency.

## Artifacts

Tracked configurations:

- `configs/dstack/adaptive-recovery-two-case-v1.dstack.yml`
- `configs/dstack/adaptive-recovery-en174-rerun-v1.dstack.yml`

Ignored private local downloads:

- `artifacts/private/mast-candidate-selection-english-raw-then-dense-v2-adaptive-two-case-download/`
- `artifacts/private/mast-candidate-selection-english-raw-then-dense-v3-en174-rerun-download/`

Both private downloads passed `sha256sum -c SHA256SUMS` for every artifact.
