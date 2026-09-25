# Generic evidence repair implementation plan

**Goal:** Correct invented constraints, mixed-candidate support and observation/judgment conflation without case-specific rules.

**Architecture:** Retain focused Luna workers and compact lead. Add audited interpretation revision and explicit candidate-specific evidence dispositions at existing call boundaries. Preserve immutable native question/output and source observations; invalidate superseded assessments.

**Spec:** User-approved Astra recommendation; reports/experiments/2026-09-17-multilingual-team-canary-v10.md records failures.

## Constraints

No language/entity/task hardcoding, new dependencies, paid judge, GPU or retrieval. Preserve cache identity, exact native initial query, bounded retries, 40-search ceiling, best-effort final answer, and existing cost reservations. Replay ceiling $0.25 and at most eight logical calls; provider retries included in monetary safeguard. Raw artifacts remain ignored/local with existing private cache.

## Work and ownership

- [x] Luna worker: reproduce semantic boundary failures, implement coordinated runtime/schema/ledger/prompt changes in run_budgeted_subresearcher_trial.py, run_multilingual_team_canary.py and subresearch.py, with targeted regressions.
- [x] Primary: prepare saved-checkpoint replay from hash-verified v10 artifacts, with preflight/call bounds and source manifest. No external adjudication evidence enters replay.
- [x] Review integrated changes for stale state, candidate joins, cache/schema identity, prompt trimming and cost regressions. Fix findings before replay.
- [x] Run offline suite, strict schema/wrapper checks and bounded Luna replay after source freeze. Report unresolved semantic cases honestly.
- [x] Update experiment record with hypothesis, source/config hashes, costs, observed behavior and retain/reject decision.

## Verification criteria

Invented restrictions can be revised with audit; explicit native conditions cannot silently disappear. Alternative candidates and related-entity evidence remain usable with explicit relationships, but cannot silently support another candidate. Rejected facts/assessments cannot continue as support. Source-linked numeric interval comparison rejects out-of-range values without text heuristics. Include unrelated entities/languages and preserve query/citation/cost invariants. Checkpoint replay demonstrates boundary behavior, not full retrieval accuracy.

## Current status

Bounded implementation/test experiment complete. Final offline suite: 849 passed, 1 skipped. The eight-stage saved-checkpoint replay used 11 provider attempts and $0.02014466, with no GPU or retrieval. Five stages validated; three failed content validation. Worker rejection improved, but bootstrap retained an inferred location and omitted a native interval; Arabic interpretation correction was not demonstrated. The replay also exposed rejection of honest abstention, now fixed offline with five controls. Paid probe and post-probe source hashes are separate.

Retain the generic structural contracts; semantic completion remains unproven. Next work is native-clause versus reader-hypothesis separation and numeric coverage-gap reporting in the existing bootstrap call, plus actionable sanitized validation diagnostics. See the [experiment report](../../../reports/experiments/2026-09-17-generic-evidence-repair-v11.md). No additional paid run launched.
