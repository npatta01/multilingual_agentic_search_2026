# Advisor panel bug scan — 2026-09-16

## Decision

Hold another paid canary until the five confirmed findings below have focused fixes and regressions. The panel reviewed the post-fix implementation whose previous local suite passed 276 tests. This request was a read-only scan: no runtime source was edited, no GPU was launched, and verification used synthetic local fixtures without experiment-provider calls.

Three reviewers returned valid reviews: Sol, Astra, and Claude. Gemini returned an invalid response that lacked the required review sections; it is not counted as an endorsement or completed review. Primary verification rejected several panel claims rather than accepting consensus as proof.

## Confirmed findings

### P1 — Non-budget finalization failures omit completed evidence from the returned result

Sources: `scripts/run_budgeted_subresearcher_trial.py:2636` (worker packet checkpoint before final answer), `:3092` (coordinator catches only cost exhaustion), and `scripts/run_multilingual_team_canary.py:733` (failure result).

Reproduced a synthetic final `RuntimeError` after one completed worker and two coordinator plans. The result had `answer=None`, no returned packets, and a RuntimeError stop; the evidence-packet checkpoint remained on disk. This is loss from the returned orchestration result, not deletion of saved evidence. Both Astra and Claude identified this boundary.

Correction: preserve validated completed packets and ledger under a typed incomplete terminal result for expected provider/validation failures as well as budget exhaustion. Retain the actual stop reason and never accept invalid final text. Do not broadly conceal internal programming errors. Verify the worker-final and coordinator-final boundaries independently.

### P1 — Contradictions can disappear without a recorded grounded resolution

Sources: `scripts/run_budgeted_subresearcher_trial.py:1457-1466` and `:1491-1510`.

A ledger row with one unresolved contradiction and an existing supporting fact accepted an assessment with status `supported`, no new support, and an empty contradiction list. The resulting row had zero contradictions and was supported. The schema has no required evidence-linked resolution for this transition. Sol identified the evidence-state issue; the primary reproduced the exact transition.

Correction: preserve counter-evidence unless an explicit resolution references validated facts. Reassessment may interpret existing evidence, but must record why the contradiction is resolved. Add a terminal-path check that disputed claims remain qualified rather than becoming unqualified supporting evidence.

### P2 — Lead IDs can collide after successful validation and caching

Sources: `scripts/run_multilingual_team_canary.py:294-303`; `scripts/run_budgeted_subresearcher_trial.py:77-83`.

`answer-target` and ` answer-target ` passed lead uniqueness checks as two IDs, then materialized into two requirements with only one unique ID because OriginalRequirement strips whitespace. This can cache a payload that fails later in ledger construction. Astra identified it; primary reproduction confirmed it.

Correction: normalize before uniqueness validation, or reject noncanonical IDs before successful cache insertion. Test whitespace aliases and required reader IDs together.

### P2 — Bootstrap cost exhaustion is mislabeled as invalid lead output

Source: `scripts/run_multilingual_team_canary.py:573-678`.

With an actual tiny CostBudget and a forbidden provider callback, reader and lead both hit CostCapExceeded, but the returned stop reason was `lead_bootstrap_invalid`. Zero provider calls occurred. This is a misleading terminal classification and an unnecessary lead attempt, not an overspend in this reproduction.

Correction: handle cost exhaustion explicitly before generic reader/lead errors; stop immediately and retain already validated reader evidence if available. Test denial before reading and between reader and lead.

### P2 — A provenance-invalid cache record aborts bounded recovery

Source: `scripts/run_budgeted_subresearcher_trial.py:989-995`.

A typed cache record with an incorrect provider caused immediate ValueError (`cached structured-call provenance mismatch`) instead of an unusable-cache miss. Neighboring invalid-content paths evict and continue. A seeded local record reproduced the failure; no actual remote cache corruption is alleged. Astra and Claude identified the inconsistency.

Correction: reject the object as evidence, evict its local copy when possible, and continue bounded lookup/recovery. Verify an invalid first entry followed by a valid retry entry needs zero provider calls.

## Lower-priority hardening and conditional claims

- A valid JSON completion with `native_finish_reason="length "` passes the current unstripped denylist. Reproduced locally; occurrence from the pinned provider is unknown. Normalize terminal markers and test live/cache symmetry without claiming observed production truncation.
- An arbitrary injected TimeoutError can escape the canary's RuntimeError/ValueError unknown-cost handler. However, the actual `_openrouter` normalizes httpx timeouts and transport errors to RuntimeError (`run_budgeted_subresearcher_trial.py:3410-3431`). This is an adapter-boundary weakness, not established uncharged production HTTP timeout behavior.
- Reader assembly failure leaves the previously assigned reader object populated. This needs a quarantine regression, but normal generation and assembly both validate the same record; no production path consuming a rejected record was established by the panel.
- Restoring a worker's bare assignment ID leaves its returned packet hash referring to the earlier scoped packet. The coordinator recomputes its own packet hash, so current aggregate corruption was not established. Standalone packet self-provenance remains unfinished.

## Rejected or qualified panel recommendations

- **Native query allegedly treated as text:** rejected. SearchAudit.original_query is a boolean (`src/mast_retrieval/research/contracts.py:45-51`). Actual dense retrieval receives query.text; its UTF-8 hash is checked (`raw_retrieval.py:76,322`). A malicious replacement adapter can lie about metadata, but that is not evidence the current first query is translated.
- **Search/document counters allegedly stay zero:** rejected. Worker events update every active observer at `run_budgeted_subresearcher_trial.py:2338-2339`; omission from the frozen excerpt caused the inference.
- **Missing OpenAI route pin:** rejected. `_provider_route` specifies only OpenAI and disables fallback.
- **Unpinned model revision:** rejected for this canary. MODEL_ID is the dated request model; MODEL_REVISION is the accepted returned alias. Changing an alias is not proof of a changed requested model colliding in cache.
- **Arbitrary ungrounded packet fact IDs:** the suspected path is constrained by relevant_fact_ids and packet validation. No successful escape was demonstrated.
- **Restore generic lead fallback:** not recommended. Failing closed when meaningful decomposition fails was an explicit correction after the previous failed canary. Preserve that policy while accurately handling budget stops.
- **Mandatory exact need echo:** an efficiency/failure-rate concern, not itself a demonstrated new grounding bug; removing the echo while keeping canonical obligations server-owned is a possible later simplification.
- Serial execution, dense-only retrieval, 13 searches, and lack of semantic independence/entailment proof are disclosed canary limits. The panel does not establish live multilingual accuracy.

## Verification and panel provenance

The primary executed `/tmp/mast_panel_verify.py`, retained as `artifacts/private/advisor-bug-panel/verify.py`; aggregate outputs are `verified-reproductions.json` in that directory. Synthetic checks reproduced all five main findings plus the finish-marker variant. No credential, real query, dataset, raw corpus, or provider log was used. The three core source files still matched the frozen packet hashes when verification began.

One shared 81,065-byte frozen packet and one shared focus were sent to all lanes: find remaining correctness defects in orchestration, grounding, isolation, budget termination and cache/accounting before a paid retry. User explicitly approved sending repository material after the initial automatic approval rejection. The same prepared standard profile was used; no extra destinations were added.

| Lane | Model / effort | Authentication | Status |
| --- | --- | --- | --- |
| Sol | gpt-5.6-sol / xhigh | ChatGPT subscription | Valid review |
| Astra | gpt-6-astra / xhigh | ChatGPT subscription | Valid review |
| Claude | Opus / max | Claude.ai Max subscription | Valid review |
| Gemini | gemini-3.8-flash-high | Antigravity OAuth; billing tier unreported | Invalid review format |

The repository default is extended-public; the prepared and effective review profile was standard for unpublished local changes. The packet was classified private/local for routing; the user authorized sharing it with these lanes. Every lane declared provider_data_use=none, and no training-use permission was enabled. No OpenCode lane ran, so OpenCode cleanup does not apply. Raw responses remain in ignored local artifacts; this report contains the reviewed synthesis.

## Next bounded action

Fix the non-budget terminal boundary and contradiction-resolution contract first, with zero-network regressions that preserve evidence without marking failed work successful. Then address ID normalization, bootstrap cap classification and cache recovery. Run the prior 276-test selection plus those new regressions before reconsidering a paid canary. None of these fixes requires a larger model, more searches, parallel execution or hybrid retrieval.

## Fix completion — verified locally

The user subsequently authorized implementation. The five confirmed findings above are fixed in the current worktree. Three Luna workers handled bootstrap, cache, and contradiction changes; the primary integrated terminal/error handling and accounting. Astra independently reviewed the combined changes and confirmed no remaining blockers in the reviewed paths.

- Expected provider transport/provenance/response failures now produce typed incomplete terminal results while retaining completed packets, accepted facts, ledger, citations and observed usage. They retain their actual stop reason. Internal assertion/checkpoint defects are not swallowed by the runner's terminal handler. The canary's returned trace includes completed packets and ledger for inspection.
- Both final-generation calls fail explicitly after exhausted schema/domain validation. They no longer synthesize a fallback that can masquerade as supported/completed research. Rejected answer text is excluded. Packet-synthesis and planning fallbacks remain conservative, labeled and uncached as before.
- Unresolved contradictions are preserved across reassessment and merge; an omission cannot promote a requirement to supported. Automated evidence-linked contradiction resolution is not implemented in this patch: a conflicting need remains partial/contradicted rather than silently being cleared. Terminal evidence carries an explicit disputed qualifier where relevant.
- Lead/reader requirement IDs must already be canonical, so whitespace aliases fail before successful lead caching/materialization.
- Reader/lead cost stops are classified CostCapExceeded immediately. Reader denial does not attempt the lead; lead denial retains already validated reader evidence. Assembly-rejected reader facts are quarantined while usage accounting is retained.
- Provenance-invalid cache objects become bounded misses; valid retry cache entries still give zero-provider replay. Local eviction is best effort for both ArtifactStoreError and actual filesystem OSError/PermissionError. Native finish markers use strip/casefold consistently on live and cache paths.
- Provider transport/usage failures receive one conservative unknown-cost reservation, including when the canary adapter has already charged it. This is a budget reservation, not proof of actual provider billing. Successful calls retain reported usage.

Final local command covered tests/research, the canary, structured/requirement regressions, all three new panel regression files, budgeted/fixed500 runners, architecture smoke, lexical startup and evidence contracts. Result: **311 passed, 37 expected synthetic retry/fallback warnings**. Ruff, wrapper bash syntax and git diff --check passed. No provider or GPU experiment was launched.

Astra's decisive reproduction now returns ProviderResponseError, status stopped, partial evidence and valid retained citations after invalid final generations; all three calls are counted and rejected text is absent. Its other integration findings (renamed bootstrap helper and actual filesystem eviction exceptions) were corrected and regressed before the final check.

Remaining scope: this clears the five local bug findings, not live multilingual quality, parallel worker safety, hybrid retrieval, full packet self-provenance or all adjacent baseline code. The older confirmed packet-hash/provenance and raw-answer-cache gaps were not claimed resolved by this patch. Next execution step is a bounded live preflight/canary using the corrected code and explicit experiment accounting; no such run was started here.
