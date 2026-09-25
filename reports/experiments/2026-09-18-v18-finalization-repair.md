# V18 finalization repair

Status: implemented and verified offline; unmerged. No paid calls or GPU run.

## Decision

Follow Astra's independent review: finalization receives a deterministic bounded
evidence projection, not a truncated copy of operational history. The full
ledger remains authoritative. Keep the 64KB final input and 32KB audit bounds,
current high lead/medium worker policy, and exact candidate identity rules.

## Verified failures and corrections

V17 AR/ML kept duplicated packet and ledger judgment prose after deleting all
source facts. Russian also discarded all seven structurally eligible exact-label
candidate facts, retaining earlier distractors; the empty abstention error was
not the whole Russian failure. Do not claim an abstention-only repair solves it.

Typed insufficient-evidence responses may have empty answer text, but may not
carry citations/candidates. The host renders the neutral answer and retains
unresolved assumptions. Factual empty answers remain invalid. Fresh and cached
production paths are tested; validator return values are not used as a hidden
normalization mechanism.

The semantic audit deduplicates exact judgments, keeps complete proof premises,
and never deletes an inference's quote while keeping its rationale. Candidate
scoped omission reporting distinguishes omitted alternatives from missing
selected-candidate evidence. Required context too large for an audit cannot be
certified as fully supported; existing conservative unavailable-audit handling
retains explicit uncertainty.

Finalization classification uses visible status/support over immutable original
ledger rows rather than rebuilding source judgments from lossy prompt data.
Capacity abstention is host rendered, records its reason, and makes no final or
audit provider call. Candidate choices constrain final citation eligibility.

## Verification gates

Saved AR, ML and RU reconstruction/replay; useful source quote survival,
inference closure and native-question identity; source-rejection negative
controls; final proposal/audit/render/cache integration; explicit capacity
abstention; full regression suite, strict schemas and scoped Astra review.
The results below establish structural evidence, not a new live answer-accuracy result.

## Additional review corrections

Astra identified source-only adverse observations and transitive revision
premises as mandatory evidence, including when no selected-candidate judgment
copied them. Both final projection and audit must retain the dependency chain.
Unknown subjects are not merged. Exact duplicate judgments are removed, but
material assumptions and opposing quotes survive. Audit capacity errors carry
known unresolved assumptions into conservative host rendering; successful audits
cannot silently clear those assumptions either.

Saved replay reconstruction uses initial-reader facts, matching the live
`_build_pool` implementation; `bootstrap.fact_ids` is not the original-fact pool.
The private replay records question/source hashes and does not mutate saved
inputs. Arabic/Malayalam proposal probes are structural literal-source witnesses,
not model-generated answers to their questions. Russian checks the exact-label
candidate and keeps the differently spelled candidate separate.

## Saved-case replay evidence

Private reproducible runner: `artifacts/private/v18-repair/replay_v17_saved_cases.py`.
No provider calls, paid calls, or GPU allocation. Original saved artifacts were
read-only; results and source hashes are recorded beside the runner.

| Saved case | Final input bytes / 64,000 | Visible facts | Selected probe audit bytes / 32,000 |
| --- | ---: | ---: | ---: |
| Arabic | 63,844 | 28 | 12,400 |
| Malayalam | 63,963 | 33 | 9,426 |
| Russian | 47,329 | 31 | 15,735 |

All three preserve the native question and visible reference closure. The Russian
exact-label candidate retains seven eligible facts and seven assumptions; the
alternate spelling remains separate and ineligible. Both saved blank typed
abstentions validate, while both empty factual-answer negative controls reject.
These are structural probes, not live model answers or accuracy improvements.

## Final verification and decision

- Full offline suite: **971 passed, 1 skipped**, 51 expected warning emissions,
  exit 0. Saved-case replay assertions: exit 0, zero provider calls.
- Ten strict response schema types pass; scoped Ruff and `git diff --check` pass.
- Astra final scoped review: no remaining material blocker after the exact
  premise-free source-subject uncertainty regression passed. The original
  authoritative ledger remains unchanged by projection.
- Tests cover fresh/cache abstention rendering, no-provider capacity handling,
  complete inferred/revision dependencies, unrelated-candidate omission scope,
  source-only opposition, unknown-subject isolation, and uncertainty surviving
  positive and unavailable audits.

Retain the V18 repair for a bounded live canary. Do not infer an accuracy gain,
scale the run, or declare general bug freedom from these offline results. No
reasoning-level, search-budget, output-token, or candidate-alias policy changed.
No commit or publication was performed. Next evidence needed: a fresh bounded
live canary with final answers and semantic audit outcomes measured explicitly.
