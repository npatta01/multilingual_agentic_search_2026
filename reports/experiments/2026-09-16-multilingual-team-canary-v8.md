# Multilingual team canary v8

Status: execution completed; both cases generated partial answers. Artifacts and source hashes verified; GPU teardown verified. Neither case was solved confidently.

## Question

Do repaired coordination and budget controls reduce repeated zero-yield research while producing best-effort answers for de-1110 and hi-1182? Same selected cases as v7, no new gold-label selection. Native source-language initial queries remain unchanged. This is a serial dense-only diagnostic, not a hybrid retrieval, concurrency, or aggregate accuracy result.

## Authorized envelope

$2 total model ceiling shared across cases, without equal per-question caps. At most 40 searches per case including native retrieval; early finalization when evidence is sufficient or progress stalls. Final synthesis is protected from research spending. GPU: RunPod only, pinned existing CUDA image, maximum $1.60/hour and 60 minutes. GPU cost is separate.

Cache reuse is exact-request only; changed prompts and repair requests can miss. No cache-hit assumption is used to promise cost or completion. Output destination: `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v8/output`. Local destination: `artifacts/private/runs/mast-multilingual-team-canary-v8`.

## Required result checks

Record per-case search counts, useful facts, lead fallback/repair counts, final-answer status and missing evidence, model cost, cache behavior, GPU cost, native-query identity, remote artifact hashes, uploaded source hashes, and final fleet status. Search limits should end research and permit a best-effort final answer; no local test establishes factual accuracy.

## Launch verification

205 integrated offline regressions passed; Ruff and diff checks passed; real wrapper preflight passed with zero provider/network calls. Astra reviewed shared accounting and native query preservation without blocking findings. Root additionally fixed lead request refusal to retain fallback evidence when finalization funds remain. Per-case admission prices the actual native retrieval packet before provider work. Startup admission is conservative and does not assume cache hits. Frozen source manifest contains 53 files.

Declined preview immediately before submission showed 10 eligible offers ($0.49–$1.59/hour). Submitted `mast-multilingual-team-canary-v8` once with native no-capacity retry limited to 10 minutes. No external submission retry loop.

## Verified outcomes

| Case | Total searches | Workers | Lead steps / fallbacks | Model cost | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| de-1110 | 18 | 6 | 7 / 0 | $0.25373950 | Generated partial answer; conflicting track numbering and unverified clues |
| hi-1182 | 7 | 2 | 3 / 2 | $0.10912574 | Generated partial answer explicitly unable to identify one person |

Total: 25 searches, 175 provider calls, $0.36286524 model cost under the $2 ceiling. GPU cost: $0.7756 on RunPod L40S at $1.09/hour. Combined run cost: **$1.13846524**. No model cache hits; embedding cache had 2 hits and 23 misses. No new separate paid lead gate was used.

German worker accepted-fact counts were 2, 0, 0, 1, 0, 0 across 85 document reads. Its last two workers used five zero-yield searches; then the lead finalized at the no-progress stop. This replaces v7's 27-search zero-yield tail and 40-search total, but the smaller accepted-fact count (3 versus 13) and still-partial answer do not demonstrate better accuracy. Three answer-target workers each returned no accepted facts: revisits remain a quality concern even without invalid-plan fallback.

Hindi completed the work that v7 could not fund. Its workers returned 8 and 9 accepted facts across 30 document reads, but those facts concerned disparate candidates. Counts therefore overstate useful identity resolution. Step 2 used domain fallback after two attempts with unknown support fact IDs (`coordinator_support_not_grounded`). Step 3 first hit output length, then unknown support IDs again; the bounded fallback finalized because no unresearched canonical requirement remained. It did not stop because the $2 budget was exhausted.

## Remaining quality defects exposed by this run

1. **Worker assignments can lose decisive clues.** Hindi's fallback assignment contained only the generic instruction to name the described person, without the descriptive anchors. The worker explicitly reported that the original clues were unavailable, then searched unrelated candidates. This is an observed handoff defect, not evidence that more money was required. Preserve source-question clues in every focused assignment or provide an immutable question/clue context alongside it. This can stay inside the cheap worker context without adding raw document history to the lead.
2. **The answer target can be misframed.** The German question asks for a track, but the bootstrap framed its target as album identification tied to an initial candidate. Subsequent workers repeatedly pursued that candidate despite conflicting numbering. Preserve the requested output type and distinguish candidate hypotheses from verified anchors.
3. **Lead support-ID repair still fails on Hindi.** Diagnostics now expose the category, but rejected response contents are not cached, so this run alone cannot reconstruct the exact invalid IDs. Retain validated IDs in a compact, unambiguous worker-to-lead interface and reproduce this failure before another paid run.

Retain the shared experiment cap, protected finalization, native first query, and bounded continuation. **Do not scale yet or raise the budget based on these results.** The next experiment should follow fixes to assignment context and answer-target fidelity, then assess whether facts resolve the actual question. Dense-only retrieval and serial workers remain limitations; this run does not test hybrid BM25 or parallelism. No gold-score or aggregate-accuracy claim is made.

## Artifact and runtime verification

- Remote listing, download, and all **230 output SHA-256 entries** verified.
- All **53 uploaded runtime source hashes** match the frozen tested source.
- Both initial query texts and search-audit hashes match the original source-language questions; `original_query=true` for both.
- Wrapper: `workload_rc=0 sync_rc=0 verification_rc=0`. Dstack: `done`, `done_by_runner`.
- Pinned runtime CUDA gate passed on NVIDIA L40S, capability 8.9, driver 580.159.04.
- Final fleet listing contains no GPU instances.
- No runtime source was modified during execution. Raw questions, answers, document extracts, and traces remain only in ignored/private artifacts.
