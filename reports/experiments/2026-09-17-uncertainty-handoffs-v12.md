# V12: uncertainty-preserving research handoffs

## Decision and hypothesis

Retain the focused Luna subresearcher architecture. Astra recommended separating
native-question interpretation from evidence assessment, and carrying uncertainty
as assessment data rather than relying on reminders in prompts. Implementation
adds no model calls: the existing bootstrap becomes query-only and the existing
first coordinator assesses reader observations and provisional leads.

The prior failure began before workers: source-derived candidate/location
hypotheses entered bootstrap interpretation and an explicit native interval was
lost. This is a handoff design defect, not evidence that subagents are inherently
unsuitable. Query isolation removes that contamination path; it cannot guarantee
complete or correct language interpretation.

## Implemented contracts

- Exact native quotes and host-derived offsets, alternative readings and explicit
  coverage gaps. Numeric mentions without an interpreted constraint remain gaps.
- Separate source observations, provisional reader leads and candidate assessments.
- Assessments carry premise IDs, direct/inferred/unspecified basis, unresolved
  assumptions and rationale through worker extraction, reflection, packets,
  coordinator state, interruption, compaction and final synthesis.
- Grounded inference is allowed. Assumptions material to the selected answer
  qualify it as tentative; unrelated ambiguity does not force abstention.
- Explicit revisions preserve assessment history. History alone neither supports
  nor rejects a candidate. Active rejects need correction, source identity cannot
  be changed, and deterministic numeric rejections remain protected.

No entity-specific or language-specific rules, additional judge, dependency,
retrieval or GPU were added. Initial retrieval remains the original native query.

## Review and verification

Astra reviewed the integrated boundaries and verified repairs for scoped
assessment coalescing, current reassessments versus source observations, rejection
history, and finalization after compaction. Offline tests also cover uncertain
premises reaching workers without becoming support and protected numeric rejects.
The pre-probe full suite passed 879 tests, with 1 skipped. Runtime lint, shell
syntax, diff checks and eight strict structured-response schemas passed.

## Bounded live probe

Two query-only Luna bootstrap calls through OpenRouter used saved Arabic and
Malayalam development questions. No source documents entered either request.
Private cache-aside transport and existing two-attempt retries were used, with a
$0.10 aggregate ceiling. Four provider attempts cost **$0.0047636**. There were
zero retrieval/GPU calls and no gold or holdout access.

Both logical calls exhausted validation retries because they supplied valid
requested-output fields but omitted a separately required `answer-target` ID.
This was our prompt/validator contract mismatch, not an OpenRouter transport
failure. Original failed responses and accounting are preserved unchanged.

Inspection of the final saved Malayalam response found both native numeric
intervals represented and the reference location explicitly ambiguous. The
Arabic response retained the native journal-description clue without naming an
inferred journal. These narrow observations are not a passed live pipeline or
an accuracy measurement.

## Artifacts and limits

Ignored private artifacts: `artifacts/private/v12-uncertainty/`, including
before-source snapshots, runtime hashes, offline logs and bootstrap-probe
requests/responses/accounting. They are not public or committed. Source hashes
isolate the runtime used for the live probe from later offline fixes.

The contract is repaired generically: the host derives a missing canonical
answer target from the validated requested-output field. Explicit targets remain
supported, capacity accounting includes the derived target, and malformed native
quotes/duplicate IDs still fail. Both saved responses pass offline validation
and raw-payload materialization with exactly one target, missing status and no
support IDs. Astra approved this scoped repair. No further provider calls ran.
Final suite: **881 passed, 1 skipped**. Lint and diff checks pass. Portable
regressions cover target derivation and capacity accounting; private replay is
recorded separately in `bootstrap-probe/offline-replay.json`.
Do not scale on these results alone: next evidence should exercise actual
coordinator/worker/final handoffs on a bounded unresolved case, measuring clue
retention, valid candidate support, uncertainty resolution and useful searches.
