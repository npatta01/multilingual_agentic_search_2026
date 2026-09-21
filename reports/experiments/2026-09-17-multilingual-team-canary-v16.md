# V16 higher-reasoning real-data canary

## Decision and scope

User requested an actual data test after increasing reasoning/output allowances.
Retest development cases ar-684, ml-798 and ru-10 against the frozen corpus/index.
Lead high/16,384 tokens; initial reader medium/32,768; other structured stages
medium/8,192. Inspect answers, native constraints, real research rounds, failures
and costs. This is not held-out accuracy evaluation.

## Bounds and persistence

Shared $2 model cap; $0.255972 finalization reserve per admitted case. Up to 40
searches per case with early stopping; native initial query unchanged. Serial
workers, cache-aside enabled, no assumed hits for changed model request settings.
Three native searches minimum; up to 120 total. Model calls depend on reads,
research depth and bounded retries.

One RunPod GPU; pinned image; $1.60/hour ceiling; 60-minute maximum. Native retry
only for no-capacity, bounded to 10 minutes. Submitted once.

Remote output:
`hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v16/output`

Local outputs: `artifacts/private/runs/mast-multilingual-team-canary-v16`.
Frozen source hashes, monitor, verification: `artifacts/private/v16-launch`.

## Preflight and launch

926 tests passed, 1 skipped after reasoning policy update. Actual wrapper and
10 strict schemas passed. Capability preflight confirmed authenticated direct
HF CLI. Declined preview: six eligible offers, maximum $1.59/hour.

Automatic review initially rejected launch as unauthorized sensitive egress.
Read-only checks proved identical prior query hashes and unchanged destinations,
GPU/model limits; dstack status confirmed no v16 submission. Review then accepted
standing explicit repo/OpenRouter/GPU authorization and latest test instruction.
No duplicate run was submitted.

Status: submitted; verification pending. Freeze application code. Completion
requires downloaded hashes, exact runtime/native-query identity, source-based
answer review, costs and teardown; process exit alone is insufficient.

## Results — multi-round execution improved; two hard cases still failed

| Case | Total searches | Lead turns | Workers started / completed | Result | Model cost |
|---|---:|---:|---:|---|---:|
| ar-684 | 7 | 3 | 2 / 2 | Source-quoted title found, but final candidate identifier mismatched citation binding; no final answer. | $0.15194263 |
| ml-798 | 14 | 5 | 5 / 4 | Local unknown-fact-reference error after fifth worker reflection; no final answer. | $0.31657383 |
| ru-10 | 1 | 1 | 0 / 0 | Tentative birthplace with explicit unresolved identity clues. | $0.03661408 |

Model total **$0.50513054**, 164 provider attempts, zero application LLM cache hits.
Embedding cache: 3 hits, 19 misses. GPU run cost **$0.9859**; combined
**$1.49103054**. All cases admitted under $2 model cap; no budget-caused stop.
22 searches total. Four completed Malayalam workers plus the interrupted fifth
must not be reported as only four dispatched workers.

All nine lead plans validated without coordinator fallback. Arabic completed two
workers; Malayalam completed four and started a fifth. This establishes actual
multi-round lead/worker operation on these trajectories, not answer correctness.
All 41 captured rejected payloads ended with `finish_reason=stop`; none was output
truncation. Rejections: Arabic 7 extraction, 2 reflection, 2 final proposal;
Malayalam 23 extraction and 7 reflection. Larger limits did not remove metadata
and evidence-reference errors.

### Arabic

The final proposed title was explicitly quoted in retrieved source evidence,
with the same source connecting the study to bleomycin and MRC-5. This is stronger
value grounding than v14's unsupported title. However, the citation was bound to
a DOI/PMID-based descriptive candidate handle, while both final attempts selected
a title-based handle. Strict equality at
`_validate_coordinated_answer_payload` rejected it as a candidate/citation mismatch.
The same article appeared under multiple descriptive handles in the ledger.

The title's existence is grounded; its complete match to the native question is
not established. Mechanism/drug/pathway links and the contamination-free detail
remained incomplete, and journal identity required inference. Alias reconciliation
alone would not justify unqualified certainty. The fallback emitted a terminal
placeholder and collected facts, not a successful final answer.

### Malayalam

The lead investigated alumni, founder birthplace, distance, direct answer target,
then alumni again. First three worker packets contained no positive support for
their assigned needs. The fourth returned two supported facts after two searches;
the fifth had two zero-yield searches before an uncaught `ValueError` stating
`candidate disposition cites an unknown fact ID`. It bypassed finalization.
Thirty-seven quoted observations were retained across 65 worker document reads;
that observation count is not evidence of a solved question.

### Russian

Returned a tentative birthplace, directly supported by its quoted source. Both
proposal and final audit preserved uncertainty: group participation does not
establish leadership, and the environmental artwork claim lacks a fully sourced
date/artwork link. The audit marked identity and value conditional. This is an
appropriate qualified response based on the available evidence, not a gold-scored
accuracy claim.

## Verification and teardown

Downloaded and verified 246 output hashes and 54 frozen runtime hashes. All three
native question hashes match the prior selected cases; Arabic/Russian complete
traces retain the native-initial-search flag. Malayalam's error trace omits that
flag; its initial source and error trace agree on the native question hash.
Wrapper: `workload_rc=2 sync_rc=0 verification_rc=0`. dstack exited with code 2
because the workload correctly reported execution failure. GPU fleet instances
are empty. Private records: `artifacts/private/v16-launch/`.

## Decision

Keep the more generous limits for diagnosis, but do not scale this configuration
or claim the system is fixed. The experiment did not isolate reasoning effort:
code repair, prompt limits and reasoning differ from v14, and cache reuse differs.
Next work should address stable candidate identity/binding and the unknown-fact
exception that bypasses best-effort finalization, then replay these exact failures
before another paid run. Higher reasoning alone did not fix these contracts.
