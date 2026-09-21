# New-case multilingual diagnostic v10

Status: completed; outputs, source identity, native queries, costs and GPU shutdown verified.

## Decision

Test the patched focused-subresearcher approach on two previously unused development questions, selected from a frozen four-candidate list after budget feasibility checks. This is a small diagnostic, not an accuracy estimate or a hybrid/parallel experiment. Keep native first queries unchanged, Luna reading and workers, compact lead, dense-first retrieval, serial execution, up to 40 searches per case, and protected best-effort final synthesis.

## Selection fixed before question inspection

Use the persisted Task 11 development partition, validated non-English baseline reader envelopes with no validation errors, and exclude underlying numeric IDs 58, 354, 1110, 1182 in every language. Rank by SHA256 of `mast-panel-selection-v1:` plus qid; greedily select the first four with distinct languages and numeric IDs. The 418 eligible cases produce this order:

| QID | Language | Baseline facts | Baseline unresolved needs | Requested output |
|---|---|---:|---:|---|
| ar-684 | Arabic | 1 | 1 | Scientific paper title |
| ru-10 | Russian | 7 | 0 | Artist birthplace |
| ml-798 | Malayalam | 0 | 1 | Institution identity |
| de-469 | German | 5 | 2 | Hardcover ISBN-13 |

Selection used baseline metadata only. Native questions were inspected after freezing selection. No gold answers or holdout text used. Baseline need counts do not establish correctness; the zero-need case checks whether unnecessary research is avoided. The private selection manifest records source/envelope hashes at `artifacts/private/v10-launch/selection.json`. Development partition digest: `e665bd4831f37a2b17159f5ed59c82943d956e1b63c14757731f9249d51408de`.

## Bounds and persistence

One RunPod-only task, pinned existing CUDA image, maximum $1.60/hour and 60 minutes. Shared $2 model safeguard; no per-case allocation or guarantee all four cases are admitted. Up to 80 total searches, variable provider calls bounded by model budget and early stopping. Prior two-case v9 used 34 provider attempts; the two new cases may require tens to hundreds, and cache hits are not assumed. Cache-aside remains enabled. No increased price/provider/runtime allowance.

Local output: `artifacts/private/runs/mast-multilingual-team-canary-v10`.
Remote: `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v10/output`.

Before submission: assess standard advisor panel, verify any decisive findings, real-wrapper preflight with four qids, regression checks, runtime source freeze, declined capacity preview. After execution: remote download/hash check, source/native-query identity, question-by-question evidence assessment against original requested output, searches/useful facts/cost, honest unstarted/interrupted cases, GPU teardown. Distinguish evidence-supported, incorrect, and unresolved; internal support status alone is not accuracy.

## Pre-run budget feasibility adjustment

Current-reader plus repair plus final-synthesis reservations estimated from the saved baseline packets total $1.70367760 for four cases, leaving $0.29632240 for all lead/research work. Before observing new outcomes, reduce by a fixed rule: run the first two baseline-gap cases in the frozen rank order, **ar-684 and ml-798**. Their combined reservation is $0.86624240, leaving $1.13375760 within the existing $2 safeguard. Actual admission is recomputed from the live native packet. Russian/German controls remain queued and must not be counted as run cases. This is a two-case mechanism diagnostic, not a balanced accuracy sample; up to 80 searches, variable provider attempts and early stopping. The original four-candidate selection remains preserved.

## Submission gate

814 offline tests passed, 1 skipped; lint, shell syntax, diff and real-wrapper preflight passed after panel repairs. Frozen 53 runtime source hashes. Declined exact-envelope preview showed 14 offers across the approved pool, $0.49–$1.59/hour. Submitted `mast-multilingual-team-canary-v10` exactly once on 2026-09-17; native no-capacity retry remains bounded to 10 minutes, with no workload retry. See the [panel record](2026-09-17-advisor-trajectory-review.md).


## Verified result

| Case | Searches | Workers | Lead fallbacks | Accepted worker facts | Model cost | Assessment |
|---|---:|---:|---:|---:|---:|---|
| ar-684 | 17 | 6 | 0 | 11 | $0.23897140 | Final paper title matches independent primary-source adjudication; internal status partial |
| ml-798 | 17 | 6 | 1 | 16 | $0.23358399 | Tentative institution answer; unresolved, not counted as solved |

229 provider attempts, zero model-response cache hits. Both finalizations completed; neither reported a research interruption. No provider transport failure recorded. Malayalam's final lead attempt had an incomplete response, followed by a rejected ungrounded contradiction update; bounded fallback and final synthesis still completed. Arabic also required one repair for an ungrounded contradiction update. These model/validation failures are distinct from an OpenRouter network outage.

Model cost $0.47255539; dstack final GPU cost $0.5912; combined $1.06375539. Run exited 0, status done, GPU marketplace fleet instances empty. Download verified 317 artifact checksums, all 53 frozen runtime source hashes, and both unchanged native first-query identities. Final offline verification before submission: 814 passed, 1 skipped. No runtime changes during the run.

## Semantic findings and decision

Both cases promoted an inferred restriction into an authoritative requirement. Arabic invented a journal name absent from the native question, then rejected retrieved evidence for the actual candidate because it used a different journal. Malayalam invented a geographic reference point absent from the question, directing early workers toward unrelated institutions. The native question remained present; interpretation and acceptance-state handling were the failure.

Malayalam also accepted a quoted 1854 founding date with the false claim that it falls within 1949–1959. Its tentative final answer cites facts about two different institutions. Exact quote spans and valid fact identifiers establish provenance, not entailment or consistent candidate identity. Sixteen accepted facts therefore do not establish progress toward a solved question.

Arabic's title and experimental details were checked independently against the [primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9614651/) and the society's [official-journal description](https://sfrbm.org/blog/sfrbm-unveils-new-logo/). This external adjudication was not injected into the running system. No gold or holdout was opened. Historical baseline packets differ from live packets, so this is not a matched causal comparison or an aggregate accuracy estimate.

Retain the focused-worker architecture and structural repairs, but defer scaling. Astra recommends separating immutable native constraints from revisable working interpretations, with an explicit audited correction operation and reassessment of affected support. Next: implement that bounded repair with offline negative controls, then replay saved checkpoints without GPU or new retrieval. Candidate identity and claim entailment require explicit checks as well. None of these newly recommended semantic repairs is implemented or validated by v10. Dense-only serial execution means hybrid retrieval and worker concurrency remain untested here.
