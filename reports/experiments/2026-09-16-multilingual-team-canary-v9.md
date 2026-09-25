# Multilingual team canary v9

Status: execution failed on German; Hindi generated a supported-target answer. Artifacts/source verified and GPU shut down. Recovery follow-up is separate from this frozen run.

## Decision

Test whether preserving the native question, requested output, and exact fact references fixes the semantic handoff failures observed on de-1110 and hi-1182 in v8. Candidate facts must not rewrite the requested answer target; missing evidence must remain a revisable gap. Same two-case selection, serial dense-only retrieval, and Luna workers. This does not test hybrid retrieval, concurrency, or aggregate accuracy.

## Bounds

Shared $2 model ceiling across the two cases; no fixed per-case monetary allocation. Up to 40 total searches per case with early stopping and protected final synthesis. RunPod only, existing pinned CUDA image, maximum $1.60/hour and 60 minutes. GPU spend is separate. Model-call count depends on document reads, worker rounds, and repairs; exact-request caches apply, but changed prompts may miss. At most 80 searches across this diagnostic; no full benchmark launch.

## Changes and review

Native question context reaches all worker prompts as unverified interpretation context. Bootstrap retains a source-quoted requested-output contract independent of candidate evidence. Coordinator references use case-scoped compact handles with exact canonical mapping and cache identity. Worker source conflicts require two distinct known fact references; packets cannot invent conflicts absent validated reflections. Fallback queries use concrete numeric or quoted native clauses and finalize conservatively when no eligible anchor remains.

Astra implementation review identified four additional integration defects: candidate-biased acceptance conditions surviving target rewrite; alias decoding missing in field-local fallback; coordinator gaps still accepted as sticky conflicts; and arbitrary token-shaped text surviving identifier diagnostics. All four findings are repaired. Astra reran 22 targeted in-memory checks and the real coordinator alias-fallback integration with a fake transport; no remaining blocker found in the reviewed seams. Known-reference pairs do not prove semantic incompatibility, and verbatim question quotes do not prove correct interpretation.

## Persistence and required checks

Remote: `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v9/output`.
Local: `artifacts/private/runs/mast-multilingual-team-canary-v9`.

Before submission: integrated offline tests, independent review, real-wrapper preflight, source hash freeze, capability preflight, declined capacity preview. After execution: native initial-query identity, target fidelity, useful evidence, lead fallback/repair counts, best-effort answer status, cost/cache accounting, output and uploaded-source hashes, workload/sync/readback statuses, and GPU teardown. No accuracy claim without answer adjudication.

## Launch gate

Complete local suite: 758 passed, 1 skipped. Ruff, shell syntax, diff whitespace checks, and real-wrapper preflight passed. Preflight makes zero provider calls and protects $0.1185304 for final synthesis. Frozen 53 runtime source hashes. Capability preflight passed with direct HF mode. Declined preview returned 12 compatible RunPod offers, from $0.53/hour to $1.59/hour, including separate regions/models. No duplicate active run.

## Frozen run outcome

| Case | Searches | Workers | Lead steps / fallbacks | Charged model cost | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| de-1110 | 3 | 1 | 1 / 0 | $0.05226985 | Expected provider failure during document extraction; retained evidence only, no generated answer |
| hi-1182 | 3 | 1 | 2 / 0 | $0.05626100 | Generated person-name answer; answer target supported internally, ancillary clues remain partial |

Total: 6 searches, 34 provider attempts, $0.10853085 charged model cost. A failed dispatched request is conservatively charged at its reservation, so this is not entirely provider-reported billed cost. GPU $0.19 on RTX A6000 at $0.53/hour; combined accounting $0.29853085. Embedding cache: 2 hits, 4 misses; model response cache: 0 hits.

Hindi's first worker made two focused searches, read ten document bundles, and returned 15 accepted facts; multiple distinctive biographical/interview clues converged on the same person. In v8 its facts concerned disparate candidates and no person was identified. This is an encouraging two-case diagnostic observation, not a gold-scored accuracy result. Its final answer was emitted in Hindi rather than the organizer-required English; the final prompt lacked an explicit output-language requirement.

German preserved the requested track-title target and separately researched album identity. Its worker made two focused searches, read seven completed document bundles, and retained three accepted facts. The next document call failed. The existing adapter collapsed transport and response/usage exceptions, so the exact original failure is unknown; an outage cannot be inferred. The coordinator then skipped final synthesis solely because the research stop reason was ProviderTransportError. That is a verified recovery defect: validated evidence and finalization funds were available, but the finalization gate excluded expected provider failures.

Both initial queries match v8 source strings and hashes, with original_query=true. All 56 output hashes and 53 frozen runtime source hashes verified. Wrapper workload_rc=2, sync_rc=0, verification_rc=0; dstack failed/container_exited_with_error faithfully represents the incomplete German case. Final fleet listing has no GPU instance. Runtime source was unchanged throughout execution.

## Follow-up repair

Astra confirmed the finalization gate defect and recommended independent synthesis from retained validated evidence after expected research-call failures, safe failure classification, and one bounded retry only for classified transient failures. Programming/provenance invariants must still fail loudly; every dispatched attempt must be admitted and charged once. Subsequent source changes and any checkpoint-only synthesis test are recorded separately and do not change this frozen v9 outcome.

## Verified recovery follow-up (no GPU)

Implemented independent finalization after expected research transport/response failures while retaining research_stop_reason. Authentication/configuration and unexpected-model provenance remain nonrecoverable. Added fixed failure categories and safe numeric metadata, one same-request retry for classified transient failures within the existing two-attempt allowance, single conservative charging, and cache replay. Failed/partial provider responses are not successful cache entries.

Final complete local suite: **794 passed, 1 skipped**. Ruff, shell syntax, diff checks and real-wrapper preflight passed. Current finalization reserve is $0.118868. Astra independently passed 28 targeted in-memory recovery/HTTP/accounting checks, finding no remaining blocker in the reviewed seams. These checks do not identify the original German failure: its old diagnostic was too coarse.

Two checkpoint-only rounds reused the hash-verified original evidence; no new retrieval or GPU. First round generated both answers with two calls ($0.00256480), but ignored the initial English-output instruction. The second made the output language explicit in the system and final-input contract and required tentative wording for unresolved answer targets. Its two calls ($0.00254160) returned English outputs: German a tentative track-title candidate; Hindi the supported person-name candidate. German's conflicting track numbering remains unresolved; synthesis is not new evidence and this is not a successful full German research rerun.

Both rounds used the same $0.25 follow-up safeguard; the second deducted the first round's spend. Combined model accounting across v9 and both checks: **$0.11363725**; GPU **$0.19**; total **$0.30363725**. Four additional provider calls, no cache hits for the changed final prompts. The original v9 execution_failed result remains unchanged.

Private durable outputs:
- `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-v9-checkpoint-finalization-v1/output`
- `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-v9-checkpoint-finalization-v2/output`

Each follow-up was downloaded and all 10 checksums verified, including the exact four changed runtime source snapshots. Final-round source hashes stayed unchanged during calls. Raw answers and evidence remain in ignored/private artifacts.

Decision: retain the question/target handoff and recovery fixes. Hindi's convergent evidence is encouraging; German still requires further research/adjudication. Do not infer aggregate accuracy, hybrid-retrieval performance, or full patched-run reliability from this diagnostic.
