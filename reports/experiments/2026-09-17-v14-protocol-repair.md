# V14 model–host protocol repair

## Decision

The user requested Astra advice followed by implementation. Astra recommended
retaining isolated Luna researchers while repairing model–host contract friction
and diagnostic loss before changing retrieval or budgets. Exact v13 rejected
responses were not retained, so reproduced defects are not asserted to explain
every historical failure.

## Implemented changes

- Requirement IDs select host-owned canonical need text. A model echo cannot
  alter interpretation; audited corrections remain the only revision path.
- Coordinator instructions no longer permit new prose/quoted contradictions that
  validation forbids. Final instructions match the answer schema and treat the
  current assessment ledger as read-only.
- Factual final answers always require eligible evidence citations, including
  when the support ledger is empty. Uncited output must explicitly abstain.
- Extraction recovery validates observations individually: valid neighbors and
  exact quotes survive malformed candidate metadata. The malformed judgment
  becomes uncertain/unassessed, retains assumptions and records reassessment
  rationale. Independently valid numeric metadata survives; unsupported quotes
  cannot be salvaged as evidence.
- Static validation hints now cover candidate assumptions, inferred judgments,
  missing candidate support and factual-answer citations. Unknown failures retain
  a bounded source-rule location tied to the runtime hash without exception text.
- Private rejected-content records preserve request fingerprints, bounded model
  messages/schema and bounded response content. Transport credentials/headers and
  arbitrary exception messages are excluded. Capture is capped at 64 records per
  research scope, 256 KiB request and 128 KiB response content per record; oversized
  requests are fingerprinted but omitted. These artifacts never enter the reusable
  response cache. Failed diagnostic writes do not block research/finalization.
- Research/finalization failure records retain sanitized attempt diagnostics,
  including a distinct diagnostic when fallback validation itself fails.

No language/entity exceptions, new judge, dependency, GPU, retrieval change,
search-limit increase or retry-count increase. Prompt/schema/cache identities
continue to include result-affecting request fields; invalid cached outputs are
revalidated and rejected. Existing valid caches remain eligible.

## Review and offline verification

Luna implemented protocol changes and migrated legacy fixtures; primary integrated
recovery/diagnostics and verification. Astra independently reproduced the citation
bypass, inconsistent extraction fallback and numeric-evidence loss during repair.
Those defects have regression coverage. Astra also checked private capture/cache
separation and found no privacy/cache blocker for the checkpoint probe.

Full suite: **893 passed, 1 skipped**. Lint and diff checks pass. Targeted tests
retain negative controls for unknown IDs, malformed provenance, invented quotes,
unsupported answers, uncertainty retention, numeric rejection, retry bounds,
cache exclusion, diagnostic persistence and terminal cleanup.

## Bounded verification

Three saved-v13 stages: first Arabic coordinator, first Malayalam coordinator,
and Malayalam finalizer. Query, initial reader, bootstrap, ledger and retained
observations come from checksum-verified v13 artifacts. Production prompt builders
and validators are used; no fresh retrieval, GPU, gold or holdout. Cache-aside
OpenRouter→OpenAI Luna, $0.10 total, existing at-most-two attempts per stage.
No deterministic fallback supplied in the probe, so a failed model response is
reported as failure rather than counted as recovered. These are boundary probes,
not a fresh full research run.

Private provenance/output: `artifacts/private/v14-repair/`, with before-source
snapshots, code hashes, source checksum identity, failure artifacts, accounting,
offline log and checkpoint probe. Original v13 artifacts remain unchanged.

First probe completed: **$0.01198547**, five provider attempts. Malayalam
finalization validated on the first attempt as explicit insufficient evidence.
Both coordinators failed. The new private failure capture retained exact payloads
and source-rule locations: Arabic included direct judgments with assumptions and
a duplicate requirement row; Malayalam paired support IDs with uncertain-only
judgments, and one response truncated at its output limit.

Astra's follow-up recommendation is now being implemented: a compact coordinator
wire schema containing requirement ID, completeness assessment and candidate
judgments. Host code supplies canonical need text, derives support from explicit
support judgments, and carries current conflicts. The model's completeness
assessment remains necessary: one supporting fact cannot establish all of a
requirement. Unknown/duplicate IDs remain errors. A direct judgment with unresolved
assumptions is conservatively normalized to inferred, with original basis audited.

Repeat only the two failed coordinator stages, at most four further attempts,
within the remaining **$0.08801453** of the original $0.10 aggregate ceiling.
No additional finalizer call unless its contract changes, and no GPU/retrieval.
No coordination or end-to-end success is claimed yet.


## Completed compact coordinator verification

The final compact wire schema is implemented. Model rows contain only requirement
ID, completeness status and candidate judgments. Host code restores canonical
need text and conflicts and derives support from explicit support judgments.
Missing/partial statuses remain ceilings; explicit supported can advance only
with eligible evidence and no material assumptions/conflicts. Corrections still
decode aliases, validate against native context and invalidate stale support.
Direct-plus-assumptions is retained as inferred with an audited original basis.
Astra caught an audit collision between judgments sharing candidate/fact IDs;
matching now also includes assumptions, rationale, relationships and revision
metadata, with a persistent regression. No task/entity/language exceptions.

Astra's final scoped review found no remaining blocker. Mocked production flow,
domain fallback, corrections, uncertainty/conflict retention and cache replay
passed; cache replay dispatched zero provider calls. Final offline suite:
**903 passed, 1 skipped**. Ruff, diff check and canary strict schema audit pass.
Ten compact-coordinator regression cases are in
`tests/test_v14_compact_coordinator.py`.

Second live probe used the same two saved-v13 initial coordinator boundaries,
current production prompts/validators, no deterministic fallback and no fresh
retrieval/GPU. Both succeeded:

| Boundary | Attempts | Result |
| --- | ---: | --- |
| Arabic coordinator | 1 | Valid focused delegation; all five requirements remain missing, no invented support. |
| Malayalam coordinator | 2 | First attempt output-truncated; existing retry validly delegated. Target and uncertain identity/location links remain missing, conditional support partial, independently supported founding-year clue supported. |

The Malayalam normalized record retained uncertain judgments and assumptions;
one direct-plus-assumptions judgment was audited as inferred. Both assignments
passed parent/eligibility/query validators. This checks contract behavior, not
whether the chosen next search will be useful or yield a correct answer.

Second probe: **$0.00768384**, three provider attempts, zero LLM cache hits.
Including the initial failed coordinator probes and successful finalizer:
**$0.01966931**, eight provider attempts over five logical stages, within the
original $0.10 ceiling. No GPU/retrieval calls. Original failed probes remain
preserved; they are not relabeled successes. The finalizer was not called again
because its contract was unchanged.

Runtime hashes match the final probe snapshot. Private records:
`artifacts/private/v14-repair/probe-compact/` (summary, raw wire responses,
normalized plans, audit, failure capture and cache); full-suite log:
`artifacts/private/v14-repair/offline-compact-final.txt`. Earlier exact runtime
snapshot remains in `first-probe-source/`.

Decision: retain the generic protocol repair. Next validation is a bounded full
research rerun before scale-up. Remaining uncertainty: one live coordinator still
needed the existing output-limit retry, and these initial-stage probes do not
prove later-round retrieval usefulness, final answer accuracy, or absence of
other bugs. No full GPU rerun was performed in this repair.


## Subsequent full-run evidence

The follow-up full run exposed remaining reflection/packet fallback failures,
assignment-link evidence loss and an unsupported final title despite eligible
citations. Checkpoint success above remains valid for those boundaries only;
it did not establish full research reliability. See
[V14 full test](2026-09-17-multilingual-team-canary-v14.md).
