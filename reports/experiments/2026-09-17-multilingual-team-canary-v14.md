# V14 full-pipeline protocol-repair test

## Decision

User requested an end-to-end test after the v14 repair. Rerun ar-684, ml-798
and ru-10: two prior development failures and the same simpler control.
Native original first search, unchanged pinned corpus/index, isolated reader,
query-only interpretation, compact coordinator, focused workers and finalization.
Check whether repaired boundaries survive real research, preserve uncertainty,
and finish with grounded answers or explicit insufficiency. No gold/holdout.

## Bounds and persistence

Shared $2 model cap, protected finalization reserve, 40 searches per case and
existing early stopping. Three initial searches, at most 120 total; provider
calls depend on research depth and bounded retries. Cache-aside enabled; hits
are not assumed. One RunPod GPU, same pinned image, $1.60/hour ceiling, 60-minute
maximum, native no-capacity-only retry for 10 minutes. Submit once.

Private output:
`hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v14/output`

Local output: `artifacts/private/runs/mast-multilingual-team-canary-v14`.
Launch record: `artifacts/private/v14-launch`, with 53 frozen runtime hashes.
Verify downloaded checksums, source identity, native queries, traces, costs and
GPU teardown. No application edits during the run.

## Preflight

Prior final full suite 903 passed, 1 skipped. Fresh targeted wrapper/budget/compact
checks: 24 passed. Real launcher preflight, nine strict schemas, shell syntax and
diff checks passed. Capability preflight verified direct HF authentication.
Declined preview: 17 eligible offers, displayed A40 $0.49/hour and A6000
$0.53/hour, max $1.59/hour. No provider/resource/budget expansion.

Status: submitted once, completed and verified; GPU fleet empty. See results below.


## Results: finalization recovered, research remains unreliable

| Case | Total searches | Workers / lead turns | Outcome | Model cost |
| --- | ---: | --- | --- | ---: |
| ar-684 | 2 | 1 / 1 | Research interrupted; tentative title is unsupported by its cited facts. | $0.02496626 |
| ml-798 | 4 | 1 / 1 | Research interrupted after three worker searches; explicit insufficient evidence. | $0.07375013 |
| ru-10 | 1 | 0 / 1 | Directly cited birthplace; one identifying music-role clue still under-supported. | $0.00227654 |

All cases were admitted; all finalizations completed. Model total **$0.10099293**,
GPU run cost **$0.1864**, combined **$0.28739293**. Seven searches, 44 provider
attempts, seven LLM cache hits, five embedding hits and two misses. The $2 model
cap did not cause either interruption. No price, search or retry limits changed.
Model costs include cache reuse and are not fresh-compute cost estimates.

The repaired Arabic coordinator delegated without fallback; Malayalam's first
coordinator used a conservative fallback after output truncation and duplicate
requirement IDs. Neither hard case completed a second coordinator turn.
Malayalam did exercise three sequential worker searches, but successful multi-round
lead research is still unproven here. Russian finalized from initial evidence.

## Verified remaining failure boundaries

1. **Reflection/packet fallback repeats invalid uncertainty metadata.** Arabic's
   worker reflection and its fallback both rejected direct candidate judgments
   with unresolved assumptions (`candidate_direct_has_assumptions`,
   `subresearch.py:__post_init__:143`). Malayalam's evidence packet and its
   fallback failed the same rule. The extraction/coordinator repairs do not
   cover these independent handoff paths. Retained observations survived and
   finalization ran, but research ended with `ProviderResponseError`.
2. **Assignment-scoped linking discards useful observations.** Arabic extraction
   responses included links to `rq4` while the worker owned `rq3`; rejected
   records include title/venue evidence. Malayalam responses linked `R2`/`R3`
   while the worker owned `answer-target`. The exact rule was
   `agentic_documents.py:validate_extraction:532` (invalid obligation links).
   Invalid annotations and source truth need separate treatment; this run does
   not validate the discarded observations merely because they were emitted.
3. **Eligible citations do not establish the answer text.** Arabic's output title
   occurs only in the final answer, not its accepted cited facts. The citations
   establish candidate methods/results (including MRC-5), not that title. Same-
   candidate binding permits the unsupported title. Tentative wording preserves
   uncertainty but does not make it an evidence-supported answer. No gold-based
   assertion that the title is wrong is made.
4. **Compact coordination is not reliably validated on all full contexts.**
   Malayalam still produced a duplicate requirement row after a truncated first
   response. The earlier saved-checkpoint pass did not establish full-run
   reliability. Other recovered reflection failures included an invalid fact
   reference; exact private response capture now makes these diagnosable.

Arabic retained ten worker observations, three designated positive support.
Malayalam retained six observations, zero designated positive support; its
final answer explicitly says evidence is insufficient, with no citations or
candidate guess. Do not conflate retained observations with answer support.

Russian's citation F001 directly states the candidate was born in Mbem, Cameroon.
Other source spans match the death year, artistic style, artwork, career and
influence clues. However, F006 says he played guitar in a reggae group; it does
not establish the native question's band-leader role. The coordinator marked all
clues direct without assumptions and the final answer lost the qualification
present in v13. The birthplace is source-supported for that candidate; complete
identity-clue entailment is not established. This is corpus review, not accuracy
against gold.

Luna independently reviewed Arabic's answer/failure boundary and the remaining
case outputs. Primary verified runtime diagnostics, hashes, accounting and source
identity. No application code was changed during the experiment.

## Verification and teardown

Downloaded and verified **94 output checksums**, **53 frozen runtime hashes**,
and all three original-language initial query identities. Wrapper reports
`workload_rc=0 sync_rc=0 verification_rc=0`; dstack reports `done`,
`done_by_runner`. This means execution and finalization completed, not that the
hard questions were solved. The summary correctly reports `partial`, while
inner `research_stop_reason` records both interruptions. Outer `stop_reason=null`
and `answer_kind=generated` are insufficient by themselves to assess success.
The GPU fleet has no remaining instances. Private verification record:
`artifacts/private/v14-launch/verification.json`.

## Decision

Do not scale or increase search/model budgets. Retain the diagnostic capture and
safe finalization improvements. Next repairs should address the shared uncertainty
contract across reflection and packet recovery, separate quoted observations from
assignment-link errors, and require evidence for the actual proposed answer value.
Also preserve material identity uncertainty through finalization. First reproduce
these newly captured boundaries offline and on saved responses before another
GPU run. The full test materially narrows the claims from the checkpoint-only
repair report; it is not an overall success.
