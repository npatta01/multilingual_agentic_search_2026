# V17 shared evidence contract repair

User authorized Astra's recommendation after the v16 real-data run. Scope is
structural correctness and offline replay, not another GPU/model experiment.

## Decisions

- Known supplied premises and new worker observations are distinct sets. A
  zero-new worker can return judgments about inherited evidence; novelty and
  accepted new observations must never count inherited facts as discoveries.
- Candidate registry references are deterministic per case and exact label.
  Similar labels are never automatically merged. Existing IDs are exposed with
  display labels; unknown reserved IDs fail; finalization cannot invent candidates.
- A shared eligibility predicate governs current requirement assessments and
  final citation binding. An observation subject need not equal an inferred
  target, but cross-subject support needs an explicit inferred assessment,
  rationale and real cited premises. Source rejection/uncertainty cannot be
  erased by changing target; deterministic rejections always remain blocking.
- Semantic auditing remains necessary: structurally authorized inference is not
  proof. Source annotations, related judgments and material assumptions remain
  visible to the audit.
- Internal handoff failures preserve a typed failure outcome and valid evidence,
  then reach protected finalization; do not globally swallow programming errors.

## Ownership and verification

Primary: candidate context, coordinator/final integration, exact Arabic replay,
final integration/review. Luna: worker known/new context, packet variants, typed
handoff recovery, exact Malayalam replay. Writers share runner using focused
patches; no unrelated changes or paid provider calls.

Status: implementation complete. Saved Arabic and Malayalam failing boundaries
pass offline. Normal and injected-failure zero-new coordinator paths finalize;
unknown references and wrong-candidate bindings remain rejected. Cache replay,
943-test full suite (1 skipped), 10 strict schemas, lint and diff checks pass.
Astra's final bounded review found no material blockers.

Evidence: [repair report](../../../reports/experiments/2026-09-17-v17-shared-evidence-contract.md).
Private exact replays live under `artifacts/private/v17-repair/`. Arabic retains
five assumptions and nine related judgments; no semantic correctness claim.

Next action: a separately recorded representative live run can measure answer
quality with these contracts. No GPU/model calls were made in this repair.


Live follow-up completed: all seven workers returned, but all three final answers
failed. Two final prompts exceeded the input bound; Russian empty abstention was
rejected. Offline completion above does not establish live system correctness.
See [live canary evidence](../../../reports/experiments/2026-09-17-multilingual-team-canary-v17.md).
Next: generic evidence-view compaction and abstention-contract repair, with saved
live artifacts as offline regression fixtures before further paid evaluation.
