# V17 live contract-repair canary

Status: completed with execution failures; artifacts verified and GPU released.

## Decision

Retest ar-684, ml-798 and ru-10 with the V17 shared evidence contract. Determine
whether the former candidate binding and inherited fact failures recur, whether
research reaches a final answer, and whether the quoted evidence supports the
answer and native constraints. This is development-case diagnosis, not held-out
accuracy measurement. No application code changes during the run.

## Bounds

Same pinned image, corpus/index and cases as v16. Lead high/16,384; reader
medium/32,768; remaining stages medium/8,192. Original native query first.
Shared aggregate model cap $2; per-admitted-case finalization reserve $0.256228.
Up to 40 searches per case with early stopping; serial workers. Three native
searches minimum, up to 120 total. Provider call count depends on documents,
research depth and bounded retries. Cache-aside enabled; prompt changes may miss.
One RunPod GPU, max $1.60/hour, maximum duration 60m; bounded no-capacity retry
10m, no external resubmission loop. Last matched v16 cost was $1.49103054 combined;
that is a reference, not a guaranteed v17 cost.

## Persistence and verification

Remote output:
`hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v17/output`

Local output: `artifacts/private/runs/mast-multilingual-team-canary-v17`.
Frozen source hashes and monitoring: `artifacts/private/v17-launch/`.

Preflight: real wrapper passed, 10 strict schemas passed, authenticated direct HF
CLI available. V17 repair verification: 943 tests passed, 1 skipped; both saved
failure boundaries replay offline; Astra scoped review no material blockers.
Completion requires downloaded output/source hashes, native-query identity,
source-based answer inspection, actual cost and GPU teardown verification.

## Findings — not a successful canary

Arabic completed four workers and nine follow-up searches; Malayalam completed
two workers and five follow-up searches. Every completed worker returned without
the old uncaught inherited-fact error. Both cases nevertheless failed finalization
at `_coordinated_final_prompt`: retained question/ledger metadata exceeded the
64,000-byte bound even after all fact rows were removed. No final-answer provider
call was made for those cases. Model spend: Arabic $0.34999937, Malayalam
$0.20067004. Neither was budget-stopped.

Saved Arabic replay diagnoses 137,913 initial prompt bytes and 78,019 bytes after
fact removal. Remaining roots include 31,189 bytes of worker packets and 35,217
bytes of requirement ledger. Repeated candidate judgments dominate: 59 ledger
and 55 packet dispositions retain prose after their premise IDs are removed.
This is a host compaction defect, not insufficient reasoning/output tokens.

The Arabic coordinator rejections at `candidate_support_judgment_required` are
separate: model outputs attempted to support source-rejected facts without an
explicit `revises_prior` assessment. Those outputs should remain rejected;
fixing final-view compaction must not weaken source-rejection handling.
Malayalam also had invalid out-of-assignment fact requirement links, which
triggered bounded extraction retries. Several cases attach assumptions to
assessments marked direct, causing further validation retries.

Next repair should construct a bounded final evidence view, deduplicate packet
and ledger judgments, preserve source quotes and material uncertainty, and
explicitly account for omitted premises. Merely increasing output tokens or
removing all facts is not a fix. Reproduce both real oversized ledgers offline
before another paid run. Russian and final verification results follow below.


## Final results

| Case | Total searches | Completed workers | Model cost | Final result |
|---|---:|---:|---:|---|
| ar-684 | 10 | 4 | $0.34999937 | Local final prompt exceeds bound after fact removal. |
| ml-798 | 6 | 2 | $0.20067004 | Same local final-prompt overflow. |
| ru-10 | 3 | 1 | $0.12381925 | Both insufficient-evidence proposals have an empty answer string and fail validation. |

All seven workers completed; no uncaught unknown inherited-fact exception.
All three cases ended with terminal placeholders, not valid final answers. The
retained Russian evidence includes an explicit birthplace, but the final view
had no eligible candidates or support IDs; the model abstained. Both attempts
used `answer_kind=insufficient_evidence` with `answer=""`, rejected by the shared
nonempty-text check. The first preserved an unresolved abbreviated-name identity
link. Fix abstention rendering/validation generically and investigate candidate
eligibility; do not infer identity merely by merging similar labels.

There were 77 captured invalid payloads, all `finish_reason=stop` (no captured
truncations): 39 direct-assessment/assumption conflicts, 11 missing eligible support
judgments, 4 unsupported quotes, and 23 other domain failures. 162 provider calls,
3 LLM cache hits, 4 embedding cache hits / 15 misses. These are failure/retry counts,
not 77 crashed cases. No case was denied admission or stopped by the money cap.

Model cost **$0.67448866**, GPU **$0.4145**, combined **$1.08898866**. The A40
allocation was $0.49/hour. Workload exit 2, sync exit 0, remote verification exit 0.
Downloaded **266 output hashes** and **56 frozen source hashes** verify. Native
question hashes and original-language initial-search flags verify for all cases.
GPU fleet instances are empty. Exact records: `artifacts/private/v17-launch/`.

## Decision

Do not scale or claim this system works end-to-end. The repaired worker contract
survived these trajectories, but finalization remains broken and model metadata
retries remain expensive. Next bounded work: fix and replay both oversized final
views plus Russian's empty insufficient-evidence proposal offline; preserve
material uncertainty and source-rejection constraints. Then repeat a small live
test. The 943 passing unit/regression tests did not cover these real accumulated
ledger sizes, so those fixtures must become explicit end-to-end regressions.
