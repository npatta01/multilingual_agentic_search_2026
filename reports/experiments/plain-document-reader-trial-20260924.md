# Plain one-shot document reader trial, 2026-09-24

## Decision

Retain the one-shot question-plus-complete-document reader as the simpler
candidate. Do not yet replace the production packet reader: two statements in
the best trial still used a stronger qualifier than their own quoted text
established, and relevance filtering varied on indirect candidate documents.
The next bounded change should preserve the simple reader contract and make
the finding text follow only its cited source sentences.

## Hypothesis and setup

The current reader's thousands of sentence/newline labels and multi-clue
extraction contract may be causing citation errors. Compare a plain one-shot
reader on the same nine saved question–document pairs used in
[source-location validation](reader-location-pair-validation-20260924.md).

- Input: original question, focused research question, and complete saved
  document text, with no inserted location IDs. Documents ranged from 2,958 to
  137,347 characters.
- Model: OpenRouter `openai/gpt-5.6-luna-20260709`, OpenAI provider only,
  medium reasoning, 65,536 maximum output tokens, seed 42.
- One call per pair; no reader repair, retrieval, GPU, lead, or finalizer run.
- Cache identity includes complete request; only complete typed results were
  cached. Raw requests and responses are ignored under
  `traces/plain-document-reader-20260924-v1/` and `-v2/`.
- Nine calls per treatment; $2 reported-cost stop. Reviewed every statement
  against its own quoted support, not just the document as a whole.

## Results

| Treatment | Calls | Findings | Exact supporting quotes | Reported model cost | Sum of call latencies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain findings + copied source sentences | 9 | 24 | 32/33 | $0.0255447 | 60.02 s |
| Findings plus separate `unresolved_topics` | 9 | 23 | 31/31 | $0.0271791 | 49.53 s |

The first prompt said not to claim that a clue was absent, but the model still
placed several unsupported absence statements in `findings`, citing unrelated
text. The second prompt gave unresolved clues a separate field. Its findings
were mostly direct document assertions: for example, the German funding text,
conflicting birth/marriage details in Hindi-question candidate documents, and
one husband's illness and related book. Documents with only weak candidate
overlap still sometimes produced marginally relevant education facts.

Manual review of the second treatment found two remaining wording overreaches:
a cited film role was described as the *start* of an acting career without the
quoted sentence explicitly establishing that chronology; a marriage date was
described as the *first* marriage although the cited sentence gave a date range
without that qualifier. These are smaller than the previous wrong-location
failures, but they are still claim-versus-citation mismatches. Exact substring
membership alone cannot certify semantic support.

The configured public Hugging Face remote cache write failed during the trial;
complete responses were retained in the ignored local cache and traces. No
RunPod GPU or endpoint was started.

## Retain/reject and next test

- **Retain:** A single document-reader call that returns concise positive
  findings with source excerpts and keeps unresolved topics separate. The
  researcher should receive extracted findings, not raw documents or a task to
  redo extraction.
- **Reject:** Treating every exact quote or valid location as proof that the
  attached statement is fully supported. Also reject converting every missing
  clue into a sourced absence claim.
- **Next bounded test:** Narrow the one-shot contract so a finding cannot add
  chronology, identity, causality, or superlatives beyond what its cited
  sentences state. Replay the two residual cases plus the German positives and
  the long document. Score semantic support and useful recall before changing
  the production reader. If the residual errors persist, compare an internal
  reader-only batched support check; do not delegate basic document validity
  to the focused researcher.

Nine reused pairs are a diagnostic, not a general accuracy estimate.
