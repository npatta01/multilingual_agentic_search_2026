# Second advisor bug scan — 2026-09-16

## Outcome

Read-only scan of the current uncommitted implementation after the prior five fixes. Three consequential defects and one minor accounting defect reproduced locally. No runtime source changed and no GPU or live canary launched. Hold the paid retry until the consequential cases are corrected and regressed.

## Multiple rounds confirmed

The current canary performs the untouched source-language initial query, then up to four sequential subresearchers with up to three searches each: 13 searches maximum. The lead reassesses after each worker and can assign an unresolved need again with a new query. Limits are ceilings, not quotas. Parallel worker waves and the broader 40-search/value-based policy remain approved design, not current canary behavior. Source: scripts/run_multilingual_team_canary.py:854 and scripts/run_budgeted_subresearcher_trial.py:2965. Existing synthetic tests exercise multiple workers and three searches within one worker.

## Confirmed findings

### P1 — A status-only contradiction can disappear across rounds

Source: scripts/run_budgeted_subresearcher_trial.py:1478 and :1557; src/mast_retrieval/subresearch.py:200.

RequirementEvidence permits contradicted status with no contradiction strings. Assessment validation persists the strings but not an independent dispute marker. Starting with grounded D0F1 and contradicted status, the real validator and ledger updater accepted partial and then supported, with no new evidence and an empty contradiction list throughout. The coordinator itself may emit the initial status-only contradiction; no invariant rejects it. A direct promotion is also unguarded when no strings exist. This bypasses the intended conservative unresolved-dispute policy.

Correction: persist the unresolved-dispute state across intermediate statuses, or require and retain an explicit grounded contradiction representation whenever contradicted status is admitted. Verify contradicted → partial → supported cannot erase it. Checking only the immediately previous status is insufficient.

### P2 — Failed worker-local answer generation stops useful later rounds

Source: scripts/run_budgeted_subresearcher_trial.py:2707, :2717 and :3171.

The worker checkpoints its valid packet, then makes an additional final_answer call. The coordinator consumes the packet, not worker.answer, yet propagates that optional answer failure to a global stop. Reused the existing two-worker sequential fixture with a synthetic transport failure only for final_answer: one worker and its one accepted fact were retained, but only one coordinator step occurred, the second worker never ran, and no coordinated final generation occurred. Cost was 0.00749866 against a 0.10 fixture cap, so this was not budget exhaustion.

Correction: provide a packet-only coordinated-worker path, avoiding the unused answer call and its cost/failure surface. Keep standalone worker answering if needed. Do not indiscriminately ignore actual packet/research failures or cost caps. Verify the second worker and lead reassessment still occur after the first valid packet without a worker-local final call.

### P2 — Non-budget lead failure omits valid reader evidence from the returned result

Source: scripts/run_multilingual_team_canary.py:779–822.

Ran real reader generation and strict assembly against a synthetic quoted passage, then made the lead provider raise RuntimeError. Result: reader_error null, partial status, answer null, no reader or reader_evidence in the returned trace, zero workers. The stop is lead_bootstrap_invalid, while the nested lead error retains the actual typed error. Reader artifacts/cache may remain; this is returned-result evidence loss, not deletion. The cost-cap path already preserves this evidence.

Correction: generalize the bootstrap terminal helper to retain validated reader facts/citations for expected non-budget lead failures, with accurate incomplete reason and no dispatch. Do not restore the rejected generic lead fallback.

### P3 — Invalid usage metadata drops known response latency

Source: scripts/run_budgeted_subresearcher_trial.py:1085–1094.

A synthetic provider returned malformed usage plus 0.25 seconds latency. The active usage observer recorded one provider attempt but zero latency milliseconds. Conservative cost accounting still occurred. Usage validation raises before latency accumulation.

Correction: account for valid measured latency independently of billing-metadata validation. In the canary adapter, malformed usage can raise before the tuple reaches the structured caller, so verify that boundary separately too.

## Qualified and rejected findings

- Sol suggested duplicate fact IDs across workers. The ordinary local-ID reuse scenario is not established: _namespace_extracted_facts at scripts/run_budgeted_subresearcher_trial.py:2038 prefixes assignment, search and document identity, and coordinator assignment IDs must be unique. No live collision reproduced. Delimiter ambiguity under adversarial IDs is not assessed here; do not present a general overwrite bug as confirmed.
- Sol noted native_finish_reason=max_tokens with absent normalized finish_reason is accepted by the denylist. Source confirms the conditional acceptance, but the pinned OpenAI route emitting that combination is unverified. This is conditional metadata hardening, not a demonstrated production truncation defect.
- The restored assignment ID versus stored worker packet/hash inconsistency is the already-disclosed standalone packet-provenance gap, not a new discovery. Aggregate coordinator hashing is separate.
- Astra noted terminal text excludes facts belonging only to contradicted packets because they are not ledger support. Completed packets and accepted facts remain in the returned coordinator result. Answer-level display policy needs careful treatment of counter-evidence; do not claim complete evidence deletion from that filtering alone.
- Conservative lack of contradiction resolution, serial execution, dense-only retrieval, the 13-search ceiling, and disabled legacy global zero-yield stopping are disclosed canary limitations.

## Verification

Re-ran the prior targeted selection: 311 tests passed, 37 expected synthetic warnings, 1.52 seconds. The new counterexamples are not covered by that passing selection. Synthetic reproduction script and aggregate results are retained locally under artifacts/private/advisor-bug-panel-v2/verify.py and verified-reproductions.json. These reproductions used in-memory caches and fake providers; no dataset, real query, secret or provider log was needed. No fixes were applied in this scan.

## Panel provenance

Requested follow-up used the same explicitly authorized standard panel. Repository default extended-public was overridden; requested and effective runner profile standard, data class private/local, training permission false. Frozen packet: 87,739 bytes. All lanes received identical focus: find new reproducible correctness bugs after the latest fixes, emphasizing multi-round worker orchestration, evidence carryover, stopping conditions and failure accounting; distinguish bugs from disclosed canary limitations.

| Lane | Model / effort | Authentication | Result |
| --- | --- | --- | --- |
| Sol | gpt-5.6-sol / xhigh | ChatGPT subscription | Valid review |
| Astra | gpt-6-astra / xhigh | ChatGPT subscription | Valid review |
| Claude | Opus / max | Claude.ai Max | Timed out |
| Gemini | gemini-3.8-flash-high / high | Antigravity OAuth; billing tier unreported | Invalid required-section format |

All preflights passed. Each lane declared provider_data_use=none; training use was not enabled. No public-use/OpenCode lanes ran; OpenCode cleanup not applicable. Failed lanes were neither substituted nor counted as endorsements. Findings were verified against source and local counterexamples, not accepted by majority vote.

## Next action

Fix the dispute-state bypass, remove coordinated workers' unused final-answer call, and preserve reader evidence on expected lead failures. Add the corresponding offline regressions, then address latency and re-run the bounded suite before a live canary.

## Pre-run fixes completed

The subsequent user request to run authorized the necessary corrections before execution. Three Luna workers implemented independent changes; the primary integrated and reviewed them.

- RequirementEvidence canonicalizes status-only contradictions into a persistent unresolved marker. Merge adds the same marker before a contradicted packet with existing support can become partial. Reassessment cannot silently discard it or promote it to supported.
- Coordinated workers run with generate_answer=False, returning validated packets and no answer/hash/checkpoint. The standalone worker default remains answer-generating. This removes the unused provider call and its global-stop failure surface rather than ignoring errors.
- Non-budget lead failures retain validated reader records, quoted evidence, citations and explicit incomplete text; stop_reason reports the actual typed failure, with bootstrap_reason retaining the legacy category. No coordinator dispatch occurs.
- Structured-call latency is recorded before usage validation, so malformed usage no longer drops a returned measured latency. Transport-adapter failures that do not return latency are not claimed measured.

Integrated verification: 310 passed, 34 synthetic warnings. The count differs from311 because obsolete coordinated worker-final cases were removed along with that call, while standalone tests remain and new regressions were added. Ruff, shell syntax and diff checks passed. Real wrapper preflight passed with zero network/provider calls and the40-search/$0.65 runtime settings.

No model/GPU run has started: automatic approval review rejected the saved-reader live preflight pending explicit payload/destination authorization for OpenRouter → OpenAI Luna. This is separate from local bug verification.
