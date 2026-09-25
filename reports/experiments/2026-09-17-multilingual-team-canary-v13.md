# V13 full-pipeline uncertainty diagnostic

## Decision

Run ar-684, ml-798 and ru-10 through native retrieval, isolated reader,
query-only interpretation, coordination, focused subresearchers and final answer.
Arabic/Malayalam reproduce known development failures; Russian is the previously
selected zero-baseline-need control. Selection comes from the frozen v10
metadata-only development manifest; no gold or holdout is opened.

Check clue retention, uncertainty handoff, grounded inference, useful follow-up
searches and best-effort finalization. Internal support status is not accuracy.
No successful multi-round behavior is assumed if a case stops after one search.

## Bounds and persistence

User requested a few full runs. Retain shared $2 model cap, pinned OpenRouter
Luna, protected finalization reserve, 40 searches per case and early stopping.
Three initial native searches, at most 120 total; provider attempts depend on
research and bounded retries. Model/embedding cache-aside remains enabled;
first-reader cache hits may occur, but no hit or dollar savings is assumed.
One RunPod GPU, existing digest-pinned image, $1.60/hour maximum, 60-minute
maximum runtime and native no-capacity-only retry for 10 minutes. No external
resubmission loop or broader provider pool.

Private output URI:
`hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v13/output`

Local outputs: `artifacts/private/runs/mast-multilingual-team-canary-v13`.
Launch records and 53 frozen source hashes: `artifacts/private/v13-launch`.
Existing pinned query/index inputs and retrieval bundle are reused unchanged.
Verify downloaded output checksums, remote source hashes, initial-query identity,
case traces/citations and termination. Do not scale on three cases alone.

## Status

Real launcher preflight and eight strict schemas passed. Tested v12 source hashes
unchanged (881 tests passed, 1 skipped). Capability preflight confirmed direct HF
CLI authentication. Declined preview showed 8 eligible offers ($0.49–$1.59/hour). Submitted v13 exactly once; dstack reports provisioning. Final outcomes and verification are recorded below.


## Results: run complete, implementation not ready to scale

| Case | Total searches | Workers | Result | Model cost |
|---|---:|---:|---|---:|
| Arabic ar-684 | 3 | 1 | Generated abstention; no supported answer | $0.05931971 |
| Malayalam ml-798 | 3 | 1 | Research interrupted; finalization failed; placeholder only | $0.06438571 |
| Russian ru-10 | 1 | 0 | Tentative birthplace answer with explicit identity assumption | $0.03335528 |

All three cases were admitted. Total model spend **$0.1570607**, GPU spend
**$0.1649**, combined **$0.3219607**. Seven searches, 46 provider attempts, no LLM
cache hits; three embedding cache hits and four misses. The shared $2 limit did
not cause these failures. Workers performed two follow-up searches each; multiple
worker/coordinator recovery rounds were not demonstrated successfully.

Arabic's bootstrap passed in one call. The omitted journal clause survived as an
explicit native coverage gap; the `5` in MRC-5 also appeared as a numeric-mention
gap, illustrating that these gaps are structural coverage, not numeric meaning.
Both coordinator turns fell back: three domain-validation failures and one
length-truncated response across four attempts. The first fallback dispatched
the target worker; the second finalized because no untried concrete fallback
anchor was available. Ten worker document reads yielded no retained facts. The
journal-related clue appeared in follow-up search, but the source of that query
cannot be attributed uniquely to the coverage-gap field. The previous v10 Arabic
source-supported result was not reproduced; this diagnostic does not support an
accuracy-improvement claim.

Malayalam's bootstrap retained the founding-year and distance intervals and did
not name an inferred reference location. It still labeled the vague location
reference clear. Coordination fell back after one truncated response and one
domain-validation failure. A later worker interruption records two completed
responses rejected by domain validation. Finalization attempted two provider
responses but failed; the exact terminal rejection is not preserved sufficiently
to diagnose. This is not evidence of an OpenRouter transport outage.

The worker retained four rejection observations across two off-target
institutions, including quoted founding years outside the requested interval.
Those observations survived interruption, but supplied no positive answer
support. The worker support counter is zero even though the trace retains four
observations; do not conflate these quantities. One rejection rationale treated
absence of supporting clues as rejection, although another observation independently
supplied a disqualifying year. This remains a semantic assessment weakness.

Russian returned a tentative birthplace and retained the unresolved assumption
that the person matching the biographical clues is the requested artist. No
worker was dispatched. Its answer repeats the tentative prefix; qualification
survives but presentation needs deduplication. Read-only source review confirms two cited passages directly support the
birthplace and the other cited passages match most biographical clues. The native
band-leader clue is only partly supported by a passage saying the artist played
guitar in a reggae group. Thus the birthplace has direct source support for the
candidate, while the complete identity match remains qualified. This is corpus
adjudication, not a gold-based accuracy score.

## Verification and teardown

Downloaded and verified **66 artifact checksums**, **53 runtime source hashes**,
and all three native initial-query identities. Runtime stayed frozen throughout.
Wrapper result: workload_rc=2, sync_rc=0, verification_rc=0; dstack status failed
with container_exited_with_error. This is a verified failed experiment, not an
infrastructure success mislabeled as answer success. The RunPod A40 instance is
terminated; the GPU fleet has no instances remaining. Private verification record:
`artifacts/private/v13-launch/verification.json`.

## Next decision

Do not scale or increase budgets. First preserve actionable sanitized validator
reasons and bounded invalid-response evidence; current generic diagnostics lose
the cause. Then reproduce coordinator and finalization failures from checkpoints,
fix the generic contracts, and verify recovery before another full run. Native
coverage and retained rejection observations worked in limited cases; robust
coordination, useful follow-up retrieval and finalization remain unresolved.
No application code was modified during this experiment.
