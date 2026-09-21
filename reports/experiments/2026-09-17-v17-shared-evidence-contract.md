# V17 shared evidence contract repair

## Decision and scope

Retain the subresearcher architecture and repair the evidence boundaries before
another paid run. The v16 failures demonstrated incompatible host contracts,
not a demonstrated need to increase reasoning beyond the current high lead /
medium workers policy. This change makes no benchmark accuracy claim.

## Changes

- Separate known premises from new observations. Inherited facts can support
  judgments without becoming new discoveries or new accepted observations.
- Assign deterministic, case-scoped candidate IDs to exact labels. Do not infer
  aliases from similar names; finalization selects an existing candidate.
- Use shared candidate/premise eligibility for coordinator and final binding.
  Cross-subject inference requires an explicit inferred assessment and rationale;
  semantic validity still depends on quoted evidence and the answer audit.
- Preserve source uncertainty, deterministic rejection, related assessments and
  assumptions. Supply every included audit judgment's premises or explicitly
  declare them missing, within the existing prompt bound.
- Align advertised final choices with the actual post-compaction citation
  allowlist and authoritative judgment ledger.

## Verification

The exact saved Arabic coordinator assessments and final proposal pass the
repaired structural contract offline. Five assumptions and nine related
judgments remain in audit context. This does not establish that all native
identifying clues are satisfied. Private reproduction and machine-readable
results are under `artifacts/private/v17-repair/`.

The saved Malayalam fifth-worker reflections now pass fallback and packet
validation with three known premises and zero new observations. Inherited facts
remain judgments, not newly accepted facts. This replay checks the original
failing boundary; separate production-path tests exercise normal zero-new worker
finalization and an injected handoff failure reaching the lead's final answer.

Astra independently reviewed the changes and found additional merge,
audit-premise and final-choice consistency gaps. All were repaired; the final
scoped review found no material blockers. Negative controls cover unknown fact
and candidate IDs, inherited facts promoted as new, wrong-candidate citations,
and deterministic rejections. A final-answer host-ID run replays from cache
without provider calls. All 10 strict response schemas validate.

Final integrated suite: 943 passed, 1 skipped. Focused source/test lint and
`git diff --check` pass. Existing test warnings exercise fallback/retry paths.
The suite and saved-boundary replays establish structural behavior, not live
answer accuracy under the revised prompts.

No paid provider calls or GPU runs are part of this repair. Model reasoning and
output allowances remain unchanged. No artifacts were published.
