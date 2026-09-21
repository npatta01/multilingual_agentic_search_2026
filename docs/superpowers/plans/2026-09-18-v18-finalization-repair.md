# V18 finalization repair

Objective: repair all three saved V17 finalization failures offline before any
further paid evaluation. User requested Astra advice and implementation.

Verified failures: AR/ML retain duplicate packet+ledger judgment prose after
facts are removed and overflow the64KB cap. RU drops later supported candidate
facts while retaining early distractors, then rejects a typed abstention with
empty answer text. A clean abstention alone is not a sufficient RU fix.

Design constraints: dedicated bounded final evidence projection, authoritative
eligibility before selection, prioritize eligible source bundles before unrelated
facts, retain whole inferred premise sets, keep material uncertainty/rejection,
explicit omission accounting, no candidate-name fuzzy merge or cap increase.
Original native question and current reasoning/output settings unchanged.

Implementation status: complete and verified offline. Full suite 971 passed,
1 skipped; 10 strict schemas, scoped Ruff, and diff check pass. Saved AR/ML/RU
projections and validator/audit probes pass with zero provider calls. Astra's
final scoped review found no remaining material blocker. No live accuracy claim.

Evidence: `reports/experiments/2026-09-18-v18-finalization-repair.md` and private
replay runner/results under `artifacts/private/v18-repair/`.
Next action: a bounded live canary to measure actual answers; no scaling yet.

Acceptance: actual AR/ML/RU final projections fit64KB with useful quotes and
closed citations; inferred support cannot survive lost premises; no unsupported
identity merging; omitted uncertainty cannot yield an unqualified answer;
production proposal/audit flow and valid abstention/cache replay; full suite,
strict schemas, source lint and independent review.
