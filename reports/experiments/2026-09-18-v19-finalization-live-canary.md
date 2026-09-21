# V19 finalization with full evidence inputs

Status: V20 completed all three cases; execution failed because Malayalam produced a terminal placeholder. Artifacts verified; GPU released.

## User-directed change

Remove the application 64 KB final input and 32 KB audit input caps by default.
Keep source grounding, exact-label candidate identity, uncertainty, and exact
judgment deduplication. Bounded projection remains an explicit diagnostic mode.
Final answer and audit output allowance uses the provider maximum 128,000 tokens
(including reasoning), instead of 8,192. Retries cannot exceed this maximum.
OpenRouter public model catalog verified 2026-09-18 gives Luna 1,050,000 context
and 128,000 maximum completion tokens. Physical provider limits still apply;
no promise of unlimited model context is made.

## Offline evidence

Saved V17 reconstruction with all facts/quotes and native questions preserved:
Arabic 43 facts/96,745 input bytes; Malayalam 62/103,302; Russian 31/68,636.
No provider calls for this check. All exceed the old 64 KB cutoff and now pass
without fact omission or capacity abstention. Private verification runner:
`artifacts/private/v19-final-input-check.py`.

## Live run contract

Cases ar-684,ml-798,ru-10; same pinned corpus/index/image, native initial search,
serial workers, 40 searches maximum per case. High lead and medium other reasoning.
Cache-aside enabled; cache misses depend on changed request identities.
Aggregate model cap $6; GPU ceiling $1.60/hour and 60 min, RunPod only, 10 min bounded
no-capacity retry. Declined preview showed compatible A40/A6000 offers.

Outputs: `artifacts/private/runs/mast-multilingual-team-canary-v19` and private
HF Bucket prefix `multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v19/output`.
Frozen sources/monitor/checksum verifier under `artifacts/private/v19-launch`.
This is a development-case diagnostic, not held-out accuracy measurement.

## Launch verification

Full offline suite: 975 passed, 1 skipped. Scoped Ruff/diff checks pass. Exact wrapper
preflight and ten strict schemas pass. Authenticated dstack/direct HF CLI capability
preflight passes. Runtime transfer: 57 files / approximately 1.45 MB. Frozen source hashes
match before submission. Run submitted once; first observed status: provisioning.
Finalization budget reserve: $2.86176 covers four worst-case physical-limit calls;
this is admission accounting, not charged spend. Aggregate run cap remains $6.

Evaluation targets: Arabic study title; Malayalam institution (including the
1949–1959 founding interval and 2–7 mile distance); Russian artist birthplace
(with the stated death/artwork intervals and musical-role clues). An answer
about a related candidate or a supporting attribute is not task completion.

## First attempt: startup transport failure

GPU compatibility check passed on A40. Query/index input hashes passed, but
`hf buckets sync` exited successfully without placing the retrieval bundle
manifest at the required local path. Bundle restore therefore failed before
any query/model call. The remote bundle still lists its manifest and seven
archives; direct manifest download succeeds. Pinned-client reproduction identified an incorrect config URI: the V19
folder name used the full index hash; the actual stored folder uses its first
16 characters. An absent prefix synced zero files with exit0. This was a launch
configuration/preflight miss, not an answer-generation or HF availability failure.

Workload exit1, sync exit0, verification exit0. Downloaded four output hashes
and 57 frozen source hashes verify. GPU cost $0.0513; model $0. GPU fleet instances
verified empty. First attempt artifacts remain under the V19 output prefix.

## Corrected retry: V20

Corrected the URI to the verified existing folder. The wrapper now explicitly
copies and validates the manifest against the pinned index before downloading
its declared archives. Missing/no-op, partial, failed, and wrong-index downloads
are tested; the existing restore verifies archive/member hashes. Full suite:
980 passed, 1 skipped. Exact wrapper preflight, pinned HF1.28 manifest-copy
smoke check, and a declined GPU preview pass. V20 submitted once under the same
$6 model/$1.60-per-hour/60-minute limits. Runtime source hashes frozen again.

V20 local output: `artifacts/private/runs/mast-multilingual-team-canary-v20`.
Remote output replaces the final run-name segment with
`experiments/mast-multilingual-team-canary-v20/output`; V19 remains unchanged.

## Live diagnosis during V20 (runtime unchanged)

The app reported an unsupported `access_programs` parameter; read-only dstack
checks confirmed the remote experiment continued. No duplicate job was submitted.

Arabic reached typed abstention, rather than the prior finalization crash, but
research stopped on repeated `candidate_support_judgment_required`. The live
failed response emitted no new candidate judgments. Replaying eligibility over
its current ledger gives five support facts when using ID-only synthetic facts,
but only one when using the canonical facts. The wire normalizer uses the former;
the subsequent validator uses the latter. Four uncertain observations therefore
become host-proposed support that the next host stage rejects. This is a confirmed
handoff inconsistency, not a token truncation or provider transport failure.

A separate synthetic reproduction covers reject/other/uncertain and cross-candidate
revision semantics under `artifacts/private/v20-launch/`. No paid calls were used.
Next repair should derive support from canonical metadata once, retain rejection
and uncertainty, and test the actual failing response before another paid trial.
Repeated direct-with-assumptions extraction failures also remain; their repair
normalizer is not applied on the initial extraction validation path.

## Final V20 outcome

| Case | Total searches | Workers | Provider calls | Model cost | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| Arabic | 4 | 1 | 26 | $0.06683585 | Typed insufficient-evidence answer after research handoff failure; unsolved |
| Malayalam | 10 | 3 | 84 | $0.23936697 | Research handoff failure followed by final citation rejection; terminal placeholder |
| Russian | 1 | 0 | 6 | $0.03428118 | Tentative birthplace answer; audit supports value but leaves candidate identity conditional |

Search totals include the untouched native initial query. All three native-query
hashes match the selected questions and saved V17 questions. Malayalam workers
added 0, 1, and 4 accepted facts; Arabic added 5. This is a three-development-case
diagnostic, not an accuracy benchmark. No case is counted as fully verified correct.

There were 41 captured rejected payloads: 29 direct-with-assumptions, 4 unsupported
quotes, 6 coordinator-support failures, and 2 final citations outside the eligible
ledger. All report finish_reason=stop, not output truncation. Malayalam final
requests used max_tokens=128000 and approximately 95 KB serialized message inputs;
the old input cutoff no longer prevents dispatch. The prompt explicitly supplied eligible candidate/fact pairs, but the model cited visible
ineligible evidence twice, so larger inputs/output allowances did not resolve
semantic or contract failures. Russian final audit completed and preserved the
material identity uncertainty instead of overstating confidence.

Run workload exit 2 / summary execution_failed correctly reflects the placeholder;
it does not mean the app interruption killed the job. All three cases started and
completed. Downloaded 182 output hashes and 57 frozen source hashes verified, as did
the launch config hash. GPU fleet instances verified empty after termination.

V20 costs: model $0.340484, GPU $0.3147, total $0.655184. Including the failed V19
startup GPU charge of $0.0513: $0.706484 total. Two LLM cache hits; three embedding
hits and twelve misses. No further paid retry was started.

Retain removal of artificial final/audit size caps and uncertainty-preserving audit.
Do not scale this architecture yet. Next work: repair canonical support derivation,
make final citation eligibility unambiguous to the model, and replay actual failures
offline before another bounded test. Query-hypothesis drift and premature stopping
with unresolved identity clues remain quality concerns; token increases alone are
not a demonstrated solution.
