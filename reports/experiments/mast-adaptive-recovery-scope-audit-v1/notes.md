# Adaptive recovery scope audit

## Summary

Retain requirement-specific rereading, compact anchor propagation, and the
revised subresearcher context boundary. The two-case trial recovered the known
missing evidence for `en-354` and prevented identity drift for `en-174`. The
corrective `en-174` rerun exposed a scope leak because every worker still saw
the complete multi-requirement question. A third, one-case acceptance run hid
the original question and unrelated facts from workers. All five workers then
stayed within their assigned requirement, two requirements became supported,
and none remained missing. Context isolation fixed worker drift, but did not
fix low-yield retrieval for the missing 2013-interview linkage.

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

The third run changed only the worker boundary: the main researcher retained
the complete question and global requirement ledger, while each subresearcher
received one self-contained assignment, facts linked to that assignment,
attempted queries, and its local budget. Worker extraction, reflection, packet,
and answer prompts did not receive the complete question or unrelated facts.
The unchanged original query was still represented by the verified prior
search; the treatment used at most 12 new searches and 60 new documents.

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

### Worker-scope `en-174` acceptance run

- The requirement ledger improved to two supported and two partial
  requirements, with no missing requirements. The final answer correctly
  identified Gyedu-Blay Ambolley and cited 12 validated fact IDs.
- All five worker assignments and their attempted queries remained within the
  assigned parent requirement. No evidence packet reported an unrelated need
  as its remaining gap.
- The first identity worker stopped after one search and five document reads
  once its assigned need was supported. The album-count-and-awards need, which
  had been starved in the corrective rerun, received a worker and became
  supported after two searches.
- The run used all 12 permitted follow-up searches and 60 document reads. Eight
  documents yielded accepted evidence. Five workers made 89 provider calls at
  `$0.11210491` model cost; GPU cost was `$0.4430`.
- The two remaining partial requirements had distinct causes. For the 2013
  interview, two focused workers used six searches and 30 documents but found
  only an independent Robert Palmer Grammy/death source, not the source linking
  Palmer to Ambolley's interview. For the three-album chronology, retrieved
  sources identify *Hi-life Jazz* as the third Agogo release but a September 21,
  2022 review predates its stated October 7 release date. The worker also
  strengthened the requested count into an unsupported "third and final"
  condition.

### Closed-corpus validity audit for `en-174`

The unresolved interview requirement is not answerable from the current closed
corpus. An exact scan covered all 488,083 passages across the seven private
Parquet shards:

- 11 passages in nine documents mention Ambolley.
- 117 passages in 90 documents mention Robert Palmer, but no document mentions
  both Ambolley and Palmer. The worker's Palmer hypothesis was therefore not a
  recoverable identity link.
- No passage contains the title `GYEDU-BLAY AMBOLLEY: 2013 + Beyond`, the phrase
  `used to listen` together with Ambolley, or the exact interview statement.
- Four later documents mention both Ambolley and James Brown, but none is the
  dated interview or proves the requested 2013 statement.

The public source does exist. [ACCRA [dot] ALT's March 27, 2013
interview](https://accradotalttours.wordpress.com/2013/03/27/gyedu-blay-ambolley-2013-beyond/)
states that Ambolley used to listen to **James Brown**. The
[Recording Academy](https://www.grammy.com/awards/categories/best-rhythm-blues-recording/1966/)
records a James Brown Grammy win, and his official site's
[legacy page](https://jamesbrown.com/pages/the-legacy) records his death in
2006. The organizer clue is therefore coherent on the public web, but its
decisive linkage source is absent from this corpus snapshot.

## Observations

The corrective result did not support increasing search or document budgets:
it read more material but recovered fewer relevant documents, 4/55 versus 8/40
in the two-case run. Worker isolation fixed that run's scope failure and raised
the acceptance run to 8/60, but still exhausted the budget. The remaining
bottleneck is candidate selection for a genuinely missing linkage, not token
pollution or worker drift.

The acceptance run also demonstrates a smaller planning risk: an LLM can make a
requirement stricter while paraphrasing it. The generic contract should require
assignments to preserve the original requirement's meaning and avoid adding
conditions such as "final". This is a prompt/validation responsibility, not a
question-specific hardcoded rule.

`en-174` should not count as an ordinary end-to-end retrieval failure in a
strict closed-corpus score. Retain it as a diagnostic for partial-answer and
missing-evidence behavior, but flag it as corpus-incomplete (or exclude it from
accuracy denominators) unless the benchmark contract permits external web
retrieval or the missing 2013 page is added to the pinned corpus.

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
  rereading of known documents, compact fact packets, grounded-anchor
  propagation, and assignment-only worker context.
- Reject: restoring the complete original question or unrelated requirement
  facts to subresearchers. The main researcher owns global coverage and the
  final answer; workers own evidence recovery for one assigned need.
- Add next: a generic meaning-preservation instruction/check between the main
  requirement and delegated assignment so paraphrases cannot silently add or
  remove conditions.
- Corpus decision: classify `en-174` as corpus-incomplete for the 2013-interview
  requirement. Do not spend more closed-corpus search budget on that linkage;
  it is absent from all 488,083 passages, not merely below the five-document
  read window.
- Before a larger English run, keep one GPU warm for the batch and use a
  persistent dstack volume or prepacked immutable index artifact. The accepted
  one-case query loop took about 17.7 minutes, while disposable-node index
  hydration added substantial startup time.

## Artifacts

Tracked configurations:

- `configs/dstack/adaptive-recovery-two-case-v1.dstack.yml`
- `configs/dstack/adaptive-recovery-en174-rerun-v1.dstack.yml`
- `configs/dstack/adaptive-recovery-en174-worker-scope-v1.dstack.yml`

Ignored private local downloads:

- `artifacts/private/mast-candidate-selection-english-raw-then-dense-v2-adaptive-two-case-download/`
- `artifacts/private/mast-candidate-selection-english-raw-then-dense-v3-en174-rerun-download/`
- `artifacts/private/mast-candidate-selection-english-raw-then-dense-v4-en174-worker-scope-download/`

All three private downloads passed `sha256sum -c SHA256SUMS` for every artifact.
