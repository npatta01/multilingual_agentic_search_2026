# Subresearcher code audit — 2026-09-16

## Decision

Do not start another paid canary until the current-path correctness findings below are fixed and covered by focused regressions. Audit was read-only for runtime source, with two independent Luna reviewers and local synthetic reproductions. No GPU or external model calls were made during the audit. Findings are not fixes.

## Confirmed current-path findings

### P1: Requirement meaning can change under a stable ID

`run_budgeted_subresearcher_trial.py:1317-1356` accepts a replacement assessment need and the subsequent ledger adopts it. Assignment validation at lines 1221-1233 checks the parent ID but does not preserve its need/acceptance contract. The canary encodes acceptance into a mutable need string (`run_multilingual_team_canary.py:336-355`). A synthetic plan changing R1 from “original target” to “unrelated target” passes validation. Downstream evidence remains attributed to R1. Freeze the canonical need and acceptance independently from progress/status and validate assignments against that contract. Focused subquestions may differ in wording; they must not overwrite the obligation.

### P1: Research can consume the funds needed to produce an answer

The coordinator admits workers without reserving final-generation funds, then calls coordinated_final with the same remaining budget (`run_budgeted_subresearcher_trial.py:2702,2902-2915`). A synthetic end-to-end run, with every fake response cost at 80% of its actual reservation, admitted eight calls and denied the ninth/final call. Cap: $0.05909988; spent before final: $0.05594528; required admission threshold: $0.06118488. One worker result and two plan checkpoints existed, but the returned case had no answer and stop_reason CostCapExceeded. Reserve terminal generation capacity or provide a bounded evidence-preserving terminal result.

### P1: Incomplete provider responses can become valid cached results

`run_budgeted_subresearcher_trial.py:825-838` extracts message content without checking finish_reason or refusal. Synthetic valid JSON with finish_reason=length or content_filter was accepted and cached. Reject incomplete/refused provider completions before domain validation/cache insertion; cover cache replay too. The reader already performs comparable checks.

### P2: Failure fallbacks become indistinguishable, sticky cache hits

`run_budgeted_subresearcher_trial.py:966-1031` stores synthesized fallbacks as normal StructuredCallRecord objects; replay at 914-938 treats them as ordinary successes. Two domain-invalid completions produced a fallback, then a subsequent call returned that fallback from cache with zero provider calls. The bootstrap disables this fallback, but worker/coordinator paths retain it. Preserve explicit fallback provenance and avoid caching failed inference as successful model output. Existing tests assert this behavior rather than checking recovery.

### P2: Late failures report zero completed work

`run_multilingual_team_canary.py:707-737` returns subresearchers=0 and coordinator_steps=0 on coordinator exceptions. The budget reproduction above had one completed worker and two plans but reported both counters as zero. Preserve actual progress and cache accounting in failure summaries.

## Additional contract gaps (lower priority than the blockers)

- Worker isolation: only assignment.need and initial_query are scanned for the whole native question. An assignment_id containing it reaches the serialized worker prompt (`run_multilingual_team_canary.py:456-489`; budgeted runner:1472-1509). Generate opaque IDs and validate all worker-visible fields. This is a context-isolation violation, not a claim that the dataset is confidential.
- Packet provenance: EvidencePacket has no explicit qid/language/question hash, and the wrapper restores the bare assignment ID. The current worker cache identity is case-scoped; no current cross-case collision was reproduced. Self-contained packet validation remains missing for later replay/import.
- Exact quote contract: agentic_documents.py:458-461 normalizes whitespace. Source “alpha beta” accepts “alpha  beta” and preserves that non-exact quote. Canonicalize back to the source span or enforce exact matching; this reproduction does not establish fabricated semantic evidence.
- Native-query adapter: run_case checks qid/question hash but not search_audit.original_query. Current SharedRetriever emits the intended native query; an injected adapter with original_query=False passes this boundary. Add a fail-closed contract test, without claiming the current retriever translates queries.

## Adjacent baseline finding

`rag.py:668-710` accepts a typed answer cache record with mismatched model/provider provenance when answer/citations validate. The reviewer reproduced a hit with substituted model/provider and a forbidden provider callback. This function is not invoked by this team canary; address separately in baseline cache validation.

## Rejected or qualified claims

- MODEL_REVISION is a permitted returned alias; MODEL_ID already pins the requested dated model. Changing the alias without changing the requested model is not evidence of an unpinned-model cache collision.
- Serial workers, dense-only retrieval, the 13-search canary ceiling, and the documented stopping policy are intentional canary limitations, not newly discovered defects.
- Missing packet fields are a replay/validation gap; current scoped worker caching prevents the previously observed cross-case collision.

## Verification and missing gates

Existing targeted suite: 102 passed, 15 warnings. Files: test_multilingual_team_canary.py, test_budgeted_subresearcher_trial.py, test_fixed500_english_regression.py, test_subresearcher_architecture_smoke.py, test_lexical.py. Wrapper bash syntax and focused Ruff checks passed. These passes did not exercise the failures above. Synthetic audit reproductions used no network and were not added as permanent tests in this read-only audit.

Before retry: add focused regressions for immutable requirements, final-budget admission, terminal/refusal metadata, fallback cache semantics, and accurate failure accounting; fix them; rerun the representative local flow. The earlier synthetic strict-schema probe established schema acceptance only, not realistic decomposition or full architecture correctness. A real-payload provider check remains a separate externally gated step; no such call occurred in this audit.

## Fix implementation and local verification

The user authorized fixes after this audit. One isolated Astra advisor reviewed the approach and implementation; two Luna workers implemented the structured-cache and requirement-contract streams, with primary integration and budget/accounting work.

- Canonical need and acceptance are separate immutable fields preserved across the lead, ledger, and worker prompts. Focused assignment wording remains allowed. A supported worker packet leaves the parent partial until coordinator reassessment, and does not erase contradictions. Universal requirement immutability deliberately replaces the legacy behavior that allowed rewriting an overspecified requirement under its existing ID; this is a policy change, not behavior-preserving refactoring.
- Cost exhaustion returns an explicitly stopped terminal result with retained completed packets, grounded claims and citations, unresolved work, and no additional provider call. Worker-final denial retains the already validated packet. This is an incomplete result, not a successful answer or an accuracy gain. A worker interrupted before packet validation contributes no new accepted packet facts to the terminal ledger; its diagnostic extraction checkpoints remain available.
- Invocation-local usage observers count provider attempts, token usage, completed retrievals and validated cache hits even when a later retry fails. Shared budget deltas remain authoritative for cost. Completed/dispatched workers and coordinator steps are observed in memory rather than reconstructed from possibly stale checkpoints.
- Structured responses reject explicit incomplete/filter/error metadata and refusals. Completion/fallback provenance is recorded and checked on replay. Both structured-cache namespaces advance to v3, intentionally invalidating potentially unsafe legacy entries. Missing finish_reason remains accepted for compatibility with the existing reader contract; explicit bad metadata never qualifies.
- Synthesized schema/domain fallbacks are returned with provenance but never cached; later attempts may recover using the provider.
- The worker-context guard now inspects assignment IDs, parent IDs, focused need/query, and canonical requirement fields for the complete native question. Initial retrieval rejects an adapter audit declaring a non-original query or a mismatched query hash.

Final local verification: 276 targeted tests passed (30 expected synthetic failure/retry warnings), covering the canary, budgeted runner, new cache/requirement regressions, fixed500 compatibility, evidence contracts, lexical startup, architecture smoke, and research-runner compatibility. Ruff, wrapper shell syntax, and git diff --check also passed. Budget tests deny admission before planning, during extraction, at worker final, during reassessment, and at final synthesis. They also cover charged invalid first attempts followed by denied retries at both final boundaries, and late failure after eight cache hits. No paid provider or GPU calls were made.

Remaining scope: the additional packet self-provenance, exact-whitespace quote, and adjacent baseline answer-cache findings are not claimed fixed by this patch. Serial/dense-only canary limitations remain. Passing local tests does not establish live multilingual answer quality. No paid retry was launched.

Astra final review reproduced correct retry-denial accounting (2 actual/reported calls, $0.002 actual/reported synthetic cost, 200/40 tokens) and found no additional terminal/cache blockers. Its two remaining prompt integration findings were corrected: canonical contracts are serialized into all four worker prompts, and coordinator instructions prohibit rewriting them. Dedicated serialized-prompt tests pass in the final 276-test run.
