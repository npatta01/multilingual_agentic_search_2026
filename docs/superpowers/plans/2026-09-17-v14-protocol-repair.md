# V14 protocol repair

User requested Astra advice followed by implementation. Objective: fix generic
prompt/validation inconsistencies and loss of failure evidence revealed by v13,
without weakening provenance or increasing retrieval/model budgets.

Astra read-only review verified: coordinator prompt permits unsupported new
contradictions; final prompt requests fields absent from answer schema; canonical
need echo is redundant model bookkeeping; uncited factual answer accepted with
empty ledger; extraction fallback can repeat invalid candidate metadata; outer
research/finalization catches discard diagnostics. These are reproducible defects,
not proven exact causes of discarded v13 model responses.

Implementation: Luna owns role-specific coordinator/final prompts, canonical need
normalization and citation gate. Primary owns bounded private failure capture,
safe diagnostics, terminal failure records and conservative extraction repair.
No language/entity exceptions, no new judge or GPU. Preserve source-linked
uncertainty, valid inference and explicit corrections.

Verification: targeted negative controls, full offline suite, then at most three
checkpoint-only logical OpenRouter Luna stages, existing two-attempt retry policy,
$0.10 aggregate, cache-aside, no GPU/retrieval. Record exact new outcomes separately
from v13; no semantic completion claims from structural tests.

Status: completed implementation and bounded checkpoint verification; see final evidence below.


## Evidence-driven coordinator interface revision

First checkpoint probe cost $0.01198547 over five attempts. Malayalam finalization
passed first attempt with explicit insufficiency; both coordinators failed.
Captured failures now identify duplicated requirement rows, direct judgments with
unresolved assumptions, and support lists paired only with uncertain judgments.
Astra recommends a compact coordinator wire schema into the existing internal
ledger/plan: model returns requirement ID, completeness ceiling and candidate
judgments; host owns need text, support derivation and existing contradictions.
Strict unknown/duplicate IDs remain rejected; direct-plus-assumptions becomes
inferred with rationale/assumptions retained and normalization audited.
Repeat only the two failed coordinators, at most four attempts, within the
remaining $0.08801453 of the same $0.10 aggregate experiment ceiling. No further
finalizer call needed unless its contract changes. No GPU or retrieval.


## Final evidence and next action

Astra reviewed the compact coordinator integration; its audit-collision finding
was fixed and regression-tested. Final suite: 903 passed, 1 skipped; lint,
strict schema preflight and diff checks pass. Two repeated live coordinator
boundaries validated (Arabic first attempt, Malayalam existing retry after
truncation). Earlier finalizer validated explicit insufficient evidence.
Total verification cost $0.01966931, eight attempts, no GPU/retrieval.
Runtime hashes verified against final probe. Retain repair; next action is a
bounded full research run before scale-up. Boundary success does not establish
answer accuracy or search usefulness. Full evidence:
[repair report](../../../reports/experiments/2026-09-17-v14-protocol-repair.md).
