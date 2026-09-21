# Multilingual team canary v7

Status: diagnostic run finished; execution failed because Hindi could not start its reader within the remaining shared model budget. Artifact synchronization and verification succeeded. GPU teardown verified.

## Question and bounds

Test whether naturally incomplete initial evidence triggers useful multi-round research, without forcing follow-ups on sufficient answers. Cases de-1110 and hi-1182 were selected from initial reader gaps, not gold labels. Original source-language queries remain unchanged for the first retrieval. This is a serial dense-only engineering canary, not a hybrid-retrieval or accuracy evaluation.

User authorized these cases through OpenRouter to OpenAI Luna and a GPU ceiling of $1.60/hour for at most 60 minutes. Lead preflight cost was $0.00499066 under its $0.08 allowance; the remote shared model cap is $0.65. RunPod supplied an A100-SXM4-80GB at $1.59/hour. Each case permits at most 40 searches including its native initial query, three searches per worker, and up to 39 worker assignments under the shared search budget.

## Diagnostic evidence

A read-only Luna review of the first seven German worker checkpoints found:

- Six of seven lead plans used a validated fallback after provider domain validation failed; step 05 was model-led. Exact rejected payloads and validator messages were not checkpointed, so the particular rejected field cannot be established.
- Workers 01, 02, and 05 returned 4, 3, and 6 accepted facts respectively. Workers 03, 04, 06, and 07 added none. These are accepted extraction records, not independent correctness judgments or necessarily unique facts.
- Fallback selection prioritizes previously unresearched requirements, then repeatedly picks the first unresolved requirement once all have been attempted. The canary disables its no-progress stop with a threshold above the maximum worker count. This combination repeatedly researches the answer target after yield stalls.
- The stated 3–24-word initial worker query constraint is absent from assignment validation. Saved queries include 46–64-word queries.
- Across the first seven packets, 80 document reviews covered 67 unique documents. Some re-reading is useful for different needs; late repeated zero-yield reads are the stronger waste concern.
- The lead system prompt asks for an acceptance-condition field absent from its assessment response type. This is a prompt/schema inconsistency; its causal contribution to the observed domain failures remains unproven.

All 53 uploaded source hashes match the local runtime source. No runtime code was modified during this run. Checkpoint backups are stored only under ignored local artifacts.

## Final measured outcome

| Case | Total searches | Workers | Lead steps | Provider calls | Model cost | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| de-1110 | 40 | 17 | 18 | 279 | $0.55082281 | Cited partial answer; 1 supported, 2 partial, 2 missing requirements |
| hi-1182 | 1 | 0 | 0 | 0 | $0 | Reader refused before dispatch by cost reservation; no substantive answer |

German produced 13 accepted worker fact records across workers 01, 02, and 05. Thirteen of 18 lead plans used fallback. The final 12 workers consumed 27 follow-up searches without adding any accepted facts. Follow-up extraction classified 4 of 195 document reviews as relevant; 191 were irrelevant. The candidate album identity became supported, but the duration and track-list constraints remained missing and the composer relationship remained partial. These are internal evidence judgments, not measured answer accuracy.

Hindi's reader required a maximum-request reservation of $0.1754356, exceeding the $0.09917719 remaining under the $0.65 remote cap. The guard correctly prevented an over-budget call, but the shared serial budget left this case untested by Luna. Its summary's `answer_present=true` refers to an explicit cost-stop placeholder, not a generated substantive answer. The overall `execution_failed` status and workload exit 2 correctly expose this incomplete execution.

No model-cache hits occurred remotely. Two initial embedding cache hits and 39 embedding misses were recorded. The expectation that saved initial readers would replay was not met; the exact cache-identity difference has not been diagnosed. This is a separate limitation of the preflight's cost predictability.

Costs: remote model $0.55082281 + lead preflight $0.00499066 + GPU $1.3656 = **$1.92141347** total. All were within the authorized caps. Dstack ended `failed/job_failed`, matching the workload's cost-stopped second case; this was not a provisioning or GPU failure.

## Verification and artifacts

- All 391 output SHA-256 entries verified locally; all 53 runtime source hashes matched the frozen local code.
- Both initial-source question strings matched the selected native questions exactly and their hashes verified. German additionally recorded `original_query=true` in its initial search audit.
- Wrapper: `workload_rc=2 sync_rc=0 verification_rc=0`.
- GPU fleet contained zero instances after termination. No paid process remains running.
- Private output: `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v7/output`.
- Ignored local copy: `artifacts/private/runs/mast-multilingual-team-canary-v7/`.
- The wrapper's human-readable preflight message still says GPU <=$1/hour; the actual dstack configuration enforced the authorized $1.60/hour ceiling. Correct this stale text before the next launch.

## Decision and next action

Retain the isolated reader / compact lead / focused worker architecture for further testing; do not scale this implementation yet. Multi-round execution and the hard search cap worked. Useful early facts were recovered, but continuation was inefficient, validation repeatedly fell back, and Hindi did not receive its planned model test.

Before another paid run: capture sanitized validator failure reasons; align the coordinator prompt and response schema; constrain worker queries; stop repeated zero-yield fallback assignments while allowing productive research up to 40 searches; reserve each selected case's bootstrap allowance and finalization budget. Assess answer sufficiency without automatically making every identifying clue a mandatory proof obligation. Investigate cache-identity differences and then retry Hindi as its own bounded diagnostic. No automatic paid retry or budget increase was launched.
