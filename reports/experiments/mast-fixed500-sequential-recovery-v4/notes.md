# Sequential English recovery hard-case replay

## Result

Retain the simplified sequential coordinator and proceed to a broader English
stress test. On the already-consumed development case `en-149`, the final design
correctly treated two grounded premise failures as reportable contradictions
instead of assigning searches intended to make those premises true.

The final replay used zero follow-up searches, zero new documents, zero
subresearchers, two provider calls, 13,819 prompt tokens, 1,190 completion
tokens, `$0.00488245`, and 12.50 seconds wall time. Its requirement ledger ended
with two supported and two contradicted requirements, and the final answer cited
only ledger-linked facts.

This is a design check on a consumed case, not an unbiased accuracy estimate.
No organizer gold answer was used.

## Comparison

The rejected two-wave version used seven searches, 35 documents, four
subresearchers, 53 provider calls, `$0.06747405`, and 969.21 seconds. It ended
with two supported and two partial requirements.

An intermediate sequential version still allowed workers for grounded
contradictions. It used six searches, 30 documents, two subresearchers, 43
provider calls, `$0.05940898`, and 808.82 seconds. That trace showed that the
remaining cost came from searching for alternate evidence after the existing
evidence had already settled both premises negatively.

Relative to the rejected two-wave version, the retained design reduced provider
calls by 96%, cost by 93%, and wall time by 99% on this case. It did not recover
new facts because the answer and its caveats were already grounded in the
carried-forward evidence.

## Retained flow

1. Verify that the untouched original English query was searched.
2. Have the main-researcher LLM audit every requirement against the exact
   question and grounded evidence.
3. Finalize when the evidence supports or directly contradicts the material
   requirements.
4. Otherwise delegate one missing or genuinely ambiguous need to one bounded
   subresearcher.
5. Let that worker make at most three focused searches and read at most five
   unseen documents per search.
6. Return facts, searches tried, documents read, contradictions, and the
   remaining gap; merge the packet and reassess before choosing another need.
7. Give each need at most one subresearcher invocation and keep the global caps
   of four subresearchers, 13 searches including the original, and 65 documents.
8. Always produce an answer with an evidence indicator; grounded contradictions
   are reported rather than hidden or searched away.

Candidate restatements and repeated contradictions do not justify a third
worker search. Existing grounded fact IDs are preserved structurally even if a
coordinator omits them from its response.

## Verification and runtime

The full repository suite passed with 439 tests and one expected skip. Ruff,
mypy, and `git diff --check` passed. The replay used the digest-pinned local
ROCm image on the Framework AMD GPU. No embedding or reranking was needed in the
retained replay because the coordinator finalized from prior evidence.

The local L1 cache was mounted persistently. The configured Hugging Face token
could not access the private L2, so complete validated cache objects remained
local. No raw query, document, answer, provider response, or credential is
stored in this report.

## Next decision

Run this frozen English-only policy across the unresolved English set and audit
how often it finalizes from existing evidence, delegates useful recovery, or
returns partial evidence. Evaluate fresh English questions only after the
policy is frozen; multilingual adaptation remains out of scope.

That run was attempted and stopped after its first completed case exposed a
zero-yield and runtime problem. The diagnosis and bounded follow-up are in
`../mast-fixed500-sequential-recovery-v5/notes.md`.
