# Plain one-shot document reader trial, 2026-09-24

## Decision

Retain the one-shot question-plus-complete-document reader as the simpler
candidate, but do not yet replace the production packet reader. A revised
paraphrasing prompt still strengthened one marriage claim. Returning selected
source excerpts without a second paraphrased claim retained useful evidence
on five saved pairs, although one copied excerpt was not exact. The live packet
reader now passes host-resolved source text as its observation instead of the
model's paraphrase; this boundary has local tests but no new end-to-end query
trial.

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

## Follow-up: source assertion versus paraphrase

Three bounded treatments used the same five saved pairs: the two residual
Hindi-question failures, two German funding positives, and one long indirect
candidate document. The new runs used an ignored local validated cache and
sent requests only to OpenRouter; no Hugging Face cache write or GPU run was
made. Model, reasoning, and output ceiling stayed as above. Raw outputs remain
ignored under `traces/plain-document-reader-20260924-v3/` through `-v5/`.

| Treatment | Cases | Findings | Exact source excerpts | Model cost |
| --- | ---: | ---: | ---: | ---: |
| Quote-first paraphrased finding | 5 | 12 | 16/17 | $0.0215138 |
| Source excerpts only | 5 | 15 | 14/15 | $0.0205479 |
| Source excerpts; partial clue relevance and line breaks clarified | 5 | 16 | 19/20 | $0.02077665 |

The quote-first paraphrased treatment stopped calling a supporting film role
the start of a career but still called a dated marriage the *first* marriage.
That input was only 2,237 prompt tokens. The source-excerpts-only treatment
removed that generated overstatement, but initially rejected the long indirect
candidate document and collapsed a wrapped funding line. The final prompt
recovered those partial findings and preserved the funding line break. It
still inserted one extra word into another copied excerpt; exact-copy claims
therefore require host-resolved source text or validation.

The production packet prompt now says the question guides selection but does
not supply missing order, beginning, cause, identity, exclusivity, or
certainty. At the live handoff, `QuoteRecord.observation` is constructed from
the exact source span resolved by the host, not the model-written fact text.
Grouped support remains available through the fact ID. This prevents a
reader paraphrase from adding a stronger proposition to the observation, but
does not prove that the selected span is relevant or that a later researcher
interprets it correctly. The affected reader/controller suites passed 100
local tests. A live end-to-end result is still unknown.

## Prompt-only entailment check

A further five-pair, local-cache-only comparison kept the isolated reader as
one model call per complete document and restored concise statements alongside
source excerpts. Its prompt required the reader to ask whether all cited
sentences could be true while its statement was false, and to weaken the
statement if so. Model and medium reasoning stayed unchanged. It returned
eight findings with 14/14 exact excerpts at $0.02069725 reported model cost.

The prompt still called one film role the *start* of an acting career while
the same finding's uncertainty said the document did not explicitly establish
that start. It also returned no relevant evidence from the long indirect
candidate document where the previous treatment had recovered partial clues.
This is direct evidence that an explicit entailment self-check in a one-call
prompt is not a sufficient guarantee. Retain the isolated reader tool and the
host-resolved source observation; do not promote this prompt-only treatment.
The focused researcher never received the complete document in these trials.

## Advisor-directed comparison: stronger one-shot versus private writer

After independent Astra and Opus reviews, five saved pairs were compared
without changing the isolated reader-tool boundary. The stronger one-shot arm
used Sol, medium reasoning, the v6 full-document prompt, and a local validated
cache. The two-pass arm reused the five v5 Luna evidence-selection outputs,
discarded one nonexact excerpt, and made one short Luna statement-writing call
per document over the host-checked excerpts alone. The second pass did not
receive the original question or the first pass's paraphrases. Raw responses
remain ignored under the `sol-v1` and `writer-v2` trace directories.

| Arm | Five-pair model cost | Sum of call latencies | Findings | Hard-case result |
| --- | ---: | ---: | ---: | --- |
| Sol one full-document call | $0.2022325 | 55.02 s | 10 | Avoided the known short-document overclaim; returned no partial finding on the long indirect candidate document. |
| Luna evidence selection + private Luna writer | $0.02218885 | 37.34 s | 15 | No known overclaim in manual review; retained film-role, marriage-date, funding, and long-document near-miss evidence. |

The first writer prompt assigned a gendered pronoun to an unnamed speaker in
first-person excerpts. The revised writer used "the speaker" and retained the
underlying evidence. This demonstrates that the second pass still depends on
adequate identity context in the selected excerpts. Its long-document output
kept three separate source groups rather than asserting that they described
the same person; whether that near-miss evidence helps the full query remains
untested. One stage-one quote was not an exact source substring and was
withheld before writing. The five pairs are a diagnostic, not a reliability
estimate or a fresh end-to-end production reader run.

Opus also found that live reader fact IDs restarted at `F001` on each read,
allowing separate focused reads of the same document to be grouped. The live
handoff now derives each fact ID from its read scope, source hashes, finding,
and uncertainty. Duplicate quote IDs with changed fact identity or uncertainty
are rejected. A cross-read regression and the affected controller/reader
tests pass locally; this does not validate answer quality.

**Decision:** prefer the fixed two-pass reader-tool candidate over the tested
Sol one-shot arm for the next integration trial. Keep the researcher isolated
from the full document and from the private writer transcript. Do not promote
the candidate to the live backend until its evidence selection, writer,
provenance, budget accounting, and final report are exercised together on a
fresh reader replay.
