# Advisor review of v9 code and research trajectory

Status: bounded verification and repairs complete; v10 submitted once.

## Scope and routing

User requested a panel code/trajectory review and broader query testing. Effective/requested invocation profile: standard (explicitly selected for local unpublished source, overriding repository extended-public default). All lanes received the identical 74,933-byte frozen packet and focus: identify reproducible current code defects and evaluation mistakes, then recommend the smallest non-cherry-picked multilingual test of whether focused subresearchers resolve questions. Private packet; no training/reuse permission; declared provider data use `none` for every selected lane. OpenCode cleanup not applicable: no OpenCode/public-use lanes.

| Lane | Model | Authentication | Status |
|---|---|---|---|
| Sol | gpt-5.6-sol, xhigh | ChatGPT subscription | Answered |
| Astra | gpt-6-astra, xhigh | ChatGPT subscription | Answered |
| Claude | opus | Claude.ai Max subscription | Runtime command failure, exit 1; no review |
| Gemini | gemini-3.8-flash-high | Antigravity OAuth, billing tier unavailable | Answered |

Private packet, source hashes, preflight and result are retained in `artifacts/private/advisor-v9-trajectory/`. No lane was substituted. Raw provider errors are not included.

## Findings and verification

- Confirmed: research interruption survives only in progress, while successful final synthesis clears result stop reason. Added separate durable research stop reason and finalization status; answer audit includes the early-stop condition. Regression failed before the fix, then recovery/structured-response/retry suites passed (42 tests).
- Rejected incomplete-response concern: `_provider_content` rejects non-stop finishes, truncated native finishes, and refusals before decoding. Existing live valid-JSON rejection/cache tests pass.
- Rejected retry double-charge interpretation: each dispatched unknown attempt is conservatively reserved once; a second dispatched request has its own charge. This is unknown billing exposure, not duplicate charging of the same attempt; retry accounting tests pass.
- Confirmed and fixed: packet synthesis could omit validated reflection conflicts. Validator and repair now retain all such conflicts; a non-supported packet requires a nonblank gap. Prompt states the same contract.
- Confirmed and fixed: final-prompt pruning could leave dangling ledger references. The prompt ledger now prunes support atomically, records omitted-support counts, downgrades exposed support, retains contradictions, and preserves the persistent audit ledger. Successful answer status/unresolved fields derive from that actual visible view.
- Rejected permanent single-worker lockout claim: `_eligible_requirements` permits partially answered requirements again until the zero-yield stopping condition applies. Scoped workers retain full immutable native question and requested output.
- Known limitation retained: contradictions and historical support are monotonic in the current contract. There is no evidence-cited resolution/retraction transition; a source conflict remains uncertain rather than silently disappearing. This can prevent a legitimate resolution and needs a separate tested protocol before claiming such capability. Cross-requirement fact relinks and two-ID conflict declarations are structural provenance checks, not semantic truth proofs.
- Integrated verification after final changes: **814 passed, 1 skipped**, 48 expected synthetic warnings; Ruff, shell syntax, diff checks and real-wrapper preflight passed. Frozen 53 runtime-source hashes before submission.

## Research interpretation

Agreement: v9 suggests useful evidence gathering, but repeated cases and internal supported/fact counts do not establish answer accuracy. Saved-checkpoint finalization is not a full patched research rerun. Original generic model failure cannot identify an OpenRouter outage.

Retain native first query, full native question in focused workers, compact lead, Luna reading, dense-first serial diagnostic and existing 40-search ceiling. Do not adopt Gemini's proposed ten-search quota or fixed per-case dollar allocations: those conflict with the user's accepted policy. Frozen four-case selection is deterministic across the eligible development pool, with language/underlying-ID diversity; it happens to contain three gap cases. Do not alter selection after inspecting questions/answers merely to match a panel's proposed two-plus-two composition.

Historical baseline differs in reader/finalization configuration, so comparisons are descriptive and cannot isolate a causal subresearcher effect. Adjudicate from question-specific evidence, report unresolved outcomes and operational failures, and avoid a four-case accuracy claim.

## Bounded next action submitted

The frozen four-candidate list was reduced before new outcomes to the first two gap cases (ar-684, ml-798). Four-case conservative reader/final reservations consumed $1.70367760 of $2; the two-case estimate is $0.86624240. This leaves meaningful research headroom without changing per-question policy or spending ceiling. v10 was submitted exactly once after a declined multi-offer preview. Results pending.

## Live-case semantic finding (v10 still unchanged)

A read-only audit of the first Arabic case exposed a separate, substantive defect. The native question describes a journal by its society affiliation. The initial reader introduced an unsupported named-journal interpretation in an unresolved need; its cited fact did not establish that mapping. Bootstrap copied this interpretation into the canonical requirement. Later workers recovered a strong study candidate but rejected it against the invented journal restriction. This is interpretation promoted to authority, not failure to retrieve any useful candidate.

Luna traced the exact origin; Astra independently confirmed the causal path. Independent public-source adjudication was kept out of the running experiment, model calls, retriever and cache. Private evidence and source URLs live in `artifacts/private/v10-launch/independent-ar-adjudication.json`; no gold labels were opened. Do not retroactively treat this external check as closed-corpus evidence available to the run.

Astra recommends a narrow next change after this frozen run: native question constraints remain immutable, while reader needs and inferred entities are explicitly provisional; add one audited requirement-interpretation correction to the existing lead call, preserving requirement ID/native question/requested output and recording old/new text, reason, native excerpt and fact IDs. Reassess affected support/conflicts; retain history. Exact quotations prove provenance, not that an inferred restriction follows from them.

Offline counterexamples should cover removing an invented interpretation while retaining an explicitly stated native constraint, clearing stale assessments after a valid correction, and unchanged query bytes/cache/cost/citation identity. Then test one bootstrap plus one coordinator call from saved v10 evidence (at most four attempts under existing retries), with no new GPU retrieval or external-adjudication facts injected. This is a recommendation, not implemented capability.

The Malayalam case independently reproduced the same defect family. Its native question does not name a location. The reader extracted a genuine founding/location fact about a retrieved institution, then inserted that institution as the geographic reference point in a focused query. Bootstrap promoted that inference into a mandatory distance condition, and workers pursued it. Correct quote spans for a retrieved entity do not establish that entity's role in the user's question. This strengthens the general correction recommendation; no language-, journal-, or place-specific patch is appropriate.

## Final live diagnostic outcome

V10 completed and GPU shutdown verified. Arabic returns a primary-source-supported title; Malayalam remains unresolved with mixed-candidate final citations and an accepted false date-range claim. Both show interpretation promoted to authoritative requirement. These are remaining semantic defects, not fixed by the structural panel repairs. See the [verified run record](2026-09-17-multilingual-team-canary-v10.md).
