# Experiment history

This is the human decision ledger for merged MAST 2026 experiment evidence.
Per-experiment records under `reports/experiments/` remain the source of truth.
Active or unmerged work is labeled separately.

## Current retained configuration

- Retrieval baseline: `Qwen/Qwen3-Embedding-8B` at revision
  `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`.
- Passage construction: 2,048 model tokens with 256-token overlap using
  `semantic-text-splitter==0.32.0` and the pinned Hugging Face tokenizer.
- Runtime query path: native multilingual query; English is diagnostic only.
- Diagnostic end-to-end candidate boundary: exact top 500 documents, up to
  eight passages per document, `Qwen/Qwen3-Reranker-0.6B` at revision
  `e61197ed45024b0ed8a2d74b80b4d909f1255473`, then the best 100 original
  passages for cited answer generation.
- Retrieval policy: retain the untouched organizer query. Always-on one-shot
  planning is not promoted; source-language follow-up retrieval remains future
  work.
- Evidence policy: raw top-100 RAG is the default. Nuggetization is not
  promoted. Evidence-coverage checking is retained only as a future design
  candidate.

The embeddings cover the complete released corpus, but the end-to-end answer
findings are selected diagnostics rather than an organizer-comparable accuracy
estimate. The final holdout remains unopened.

## Merged experiment chronology

| Date | Experiment | Status | Decision evidence |
|---|---|---|---|
| 2026-08-18 | Multilingual Qwen retrieval baseline v1 | Retained baseline | [`reports/experiments/mast-multilingual-qwen-retrieval-baseline-v1/notes.md`](reports/experiments/mast-multilingual-qwen-retrieval-baseline-v1/notes.md) |
| 2026-08-19 | Embedding cache smoke v1 | Passed | [`reports/experiments/mast-embedding-cache-smoke-v1/notes.md`](reports/experiments/mast-embedding-cache-smoke-v1/notes.md) |
| 2026-08-20 | Shard-0000 retrieval regression v1 | Passed | [`reports/experiments/mast-shard-0000-regression-v1/notes.md`](reports/experiments/mast-shard-0000-regression-v1/notes.md) |
| 2026-08-21 | Full-corpus embedding v1 | Passed | [`reports/experiments/mast-full-corpus-embedding-v1/notes.md`](reports/experiments/mast-full-corpus-embedding-v1/notes.md) |
| 2026-08-23 | Original vs planned-query evaluation | Do not promote planner | [`reports/experiments/mast-issue7-planning-eval-expansion-v1/notes.md`](reports/experiments/mast-issue7-planning-eval-expansion-v1/notes.md) |
| 2026-08-23 | Raw-query RAG structural smoke v1 | Retain baseline design | [`reports/experiments/mast-issue13-raw-rag-v1/notes.md`](reports/experiments/mast-issue13-raw-rag-v1/notes.md) |
| 2026-08-24 | Grounded nuggetization v1 | Do not promote | [`reports/experiments/mast-issue14-grounded-nuggetization-v1/notes.md`](reports/experiments/mast-issue14-grounded-nuggetization-v1/notes.md) |
| 2026-08-26 | Multilingual raw-query expansion v1 | Retain deeper diagnostic pool | [`reports/experiments/mast-issue14-multilingual-expansion-v1/notes.md`](reports/experiments/mast-issue14-multilingual-expansion-v1/notes.md) |
| 2026-08-26 | Retrieval attribution v1 | Candidate truncation identified | [`reports/experiments/mast-issue14-retrieval-attribution-v1/notes.md`](reports/experiments/mast-issue14-retrieval-attribution-v1/notes.md) |
| 2026-08-29 | Evidence-coverage closure spike v1 | Retain as future design candidate | [`reports/experiments/mast-issue14-coverage-controller-closure-v1/notes.md`](reports/experiments/mast-issue14-coverage-controller-closure-v1/notes.md) |

## Active / unmerged

- The approved multilingual subresearcher architecture is captured in
  [the architecture document](docs/subresearcher-architecture.md). Its active
  engineering canary uses Luna for reading, compact lead decisions, scoped
  workers, and final synthesis; the first search preserves the original
  source-language query. The two-case dense-only serial run is tracked in
  [the live run card](docs/superpowers/plans/2026-09-16-multilingual-team-live-canary.md).
  It is not an accuracy comparison or a replacement submission. Parallel
  scheduling, hybrid-first retrieval, and the complete stopping policy remain
  separate validation steps.

- The v4 multilingual team canary completed its engineering execution but
  failed the architecture gate. It used 22 searches (11 per case including
  native), 8 workers, 106 provider calls, and cost `$0.17857037` in model
  usage plus `$0.3879` GPU cost. Both cases reached four worker assignments
  and 50 follow-up documents, accepted 15 worker facts, and ended with 0
  supported and 1 partial requirement under the same lead error:
  `lead requirement IDs do not match reader needs`. All four worker
  assignments, attempted queries, and accepted fact IDs were identical across
  the German and Hindi cases, so this is not independent multilingual
  evidence. The 217-file private output passed checksum verification and both
  native query hashes matched; `SearchAudit` recorded `original_query=true` for
  both. Cumulative model spend was `$0.24230692`, cumulative GPU/dstack cost
  was `$0.5258`, and combined observed cost was `$0.76810692`. See the
  [sanitized canary report](reports/experiments/2026-09-16-multilingual-team-live-canary.md).
  A local decomposition and case-identity fix passed 101 focused tests but has not been live
  validated; do not promote the architecture to a pilot.

- The serverless interactive retrieval contract is now passage-first: retrieve
  128 dense passages and up to 32 positive-scoring BM25 passages, deduplicate
  exact passage IDs, rerank the complete remaining union with Qwen, then group
  by document and return up to 10 documents with up to 3 passages each. The
  earlier pre-rerank document aggregation and equal-weight document RRF path is
  removed. Its first live German canary returned 10 documents and 19 passages
  without underfill in 7.368 seconds of service time, but the top candidate
  failed an explicit track-23 constraint and the result was not answer-ready.
  Keep this as a focused-researcher retrieval tool and measure warm latency
  before changing depth. See the
  [`canary record`](reports/experiments/mast-serverless-passage-first-canary-v1/notes.md).
- The optimized RunPod load-balanced retrieval endpoint passed its smoke and
  five-query warm canaries against the immutable full-corpus release. The five
  searches all returned HTTP 200, eight documents, and no underfill; external
  latency ranged from 1.429 to 2.130 seconds with a 1.798-second mean. Mean
  service compute was 1.393 seconds, about 88% of it reranking. Application
  readiness varied from 69 to approximately 99 seconds after worker start;
  regional `US-IL-1` capacity can add scheduling delay. Retain minimum zero,
  maximum five, one GPU execution slot per worker, and the 180-second idle
  timeout. Defer concurrency changes. RunPod returned no Serverless GPU/VRAM
  telemetry for this worker. See the
  [`five-query record`](reports/experiments/mast-serverless-retrieval-canary-v3/notes.md)
  and the earlier
  [`optimized smoke`](reports/experiments/mast-serverless-retrieval-canary-v2/notes.md).
- The Luna reader baseline completed 1,050 query-language rows across 21
  languages using one untouched native-language search, top-500 dense
  retrieval and reranking, one question-aware reader over the top 50 passages,
  and one answer stage, each with one permitted repair. It is retained as the
  single-query baseline, not as evidence that retrieval is solved: valid reader
  audits recorded an unresolved evidence need for 653 cases (62.19%), while 181
  invalid-reader cases had no valid needs assessment. The corrected V2 artifact
  revision removed six automatically injected fallback citations without new
  provider calls, preserved the other 1,044 case envelopes byte-for-byte, and
  passed strict validation for all 24 track-language files and both archives.
  See the
  [visual overview](docs/luna-reader-baseline.md),
  [`notes`](reports/experiments/mast-luna-reader-baseline-v1/notes.md),
  [`manifest`](reports/experiments/mast-luna-reader-baseline-v1/manifest.yaml),
  [`metrics`](reports/experiments/mast-luna-reader-baseline-v1/metrics.json),
  [archived run configs](configs/archive/mast-luna-reader-baseline-v1/README.md),
  and [submission ledger](submissions/mast-2026/SUBMISSION_LEDGER.md).
- English agentic-search development is now closed on the released questions.
  The corpus-only raw top-100 path is frozen as the default; parametric fallback
  is rejected, and fixed-500 subresearch remains an optional English diagnostic
  rather than a promoted answer path. This permits a bounded native-query
  multilingual pilot while making no claim that agentic recovery beat the
  control. See
  [`reports/experiments/mast-english-agentic-phase-closure-v1/notes.md`](reports/experiments/mast-english-agentic-phase-closure-v1/notes.md).
- The stricter sequential fixed-500 English development run is complete on all
  18 cases that the raw-query control did not mark answer-ready. It recovered
  new grounded facts for 9 cases and ended with 2 internally supported and 16
  partial cases. Only 33 of 480 read documents yielded accepted evidence. The
  stricter audit corrected a prior false-positive support label, but did not
  improve the supported count or retrieval efficiency. Retain the generic
  subresearcher mechanics and evidence contract; do not promote the current
  dense-only recovery policy or increase its budget. See
  [`reports/experiments/mast-fixed500-english-development-closure-v1/notes.md`](reports/experiments/mast-fixed500-english-development-closure-v1/notes.md).
- The generic evidence-obligation contract spike passed seven heterogeneous
  synthetic question shapes and a real zero-provider non-entity CLI smoke. It
  retains immutable intent, versioned needs with acceptance conditions,
  persistent grounded evidence relations, validated JSON-resumable state,
  optional cited derivations, hard global 8/40 and five-document ceilings, and
  optional entity strategies. Independent adversarial review findings were
  repaired with regression coverage.
  Stored `en-1174` evidence remained validator-compatible, but the old LLM
  responses were missing from durable cache, so a current credential-free model
  replay was not claimed. See
  [`reports/experiments/mast-generic-evidence-contract-v1/notes.md`](reports/experiments/mast-generic-evidence-contract-v1/notes.md).
- The budgeted subresearcher calibration is complete on four previously
  consumed English failures. It recovered answer-relevant identity/linkage
  evidence for one case and candidate-elimination evidence for one case; two
  cases recovered nothing new and none became fully supported. Retain isolated
  extraction, compact packets, adaptive stopping, and mandatory evidence
  indicators, but revise broad single-worker assignments into narrow delegated
  needs and test real full-corpus follow-up retrieval before promotion. See
  [`reports/experiments/mast-budgeted-subresearcher-english-v1/notes.md`](reports/experiments/mast-budgeted-subresearcher-english-v1/notes.md).
- The all-English agentic document stress test is complete as a bounded
  exploratory treatment. It produced 32 structurally cited answers from 50
  queries and stopped after round six because searches five and six added only
  one answer. The design is not promoted over raw RAG; token-aware document
  windows, compact fact memory, and unresolved-query attribution come first.
  See [`reports/experiments/mast-agentic-doc-english-stress-v1/notes.md`](reports/experiments/mast-agentic-doc-english-stress-v1/notes.md).
- Issue #13's reusable raw-query RAG implementation remains open and is not
  included in this documentation-only Issue #14 closure.
- A bounded English iterative-retrieval implementation now exists, with fixed
  candidate depth, isolated document extraction, compact worker packets, and
  hard per-case budgets. It has not been promoted for multilingual use or as
  the default English answer path.
- All released English queries have now been consumed for exploratory
  development. The final holdout remains unopened.

## Tried, learned, rejected, retained

- **Tried:** Qwen 8B at 1,024, 2,048, and 4,096 tokens; KaLM 12B and Harrier
  27B challengers; native-to-English alignment diagnostics; always-on English
  planning; raw top-100 RAG; package-backed and custom nuggetization; deeper
  multilingual retrieval; and a three-case evidence-coverage controller.
- **Learned:** Qwen 2,048 versus 1,024 is statistically unresolved on this
  screen, while 4,096 is directionally worse on all six native headline metrics
  and costs more. Model-to-model differences are also unresolved at 30 source
  qids. The one-shot planner changed English reranked P@10 by only `+0.0091`
  with a confidence interval crossing zero. Multilingual failures were often
  caused by candidate-depth and per-document passage caps rather than a proven
  global embedding failure. Nuggetization compressed evidence but did not
  improve the observed answers over raw top-100. Bounded subresearchers can
  recover new evidence without placing raw documents in main context, but the
  stricter fixed-500 treatment's 6.9% useful-document yield is too low for
  default use.
- **Rejected:** Qwen 4,096, a permanent dual-index ensemble, English translation
  as the primary query path, and parametric/world-knowledge fallback. Do not
  promote the one-shot planner or nuggetization from the current evidence.
- **Retained:** Qwen 8B with 2,048/256 passages as the single reversible
  retrieval baseline; Qwen 0.6B reranking; raw top-100 cited RAG as the answer
  default; and the fixed-500 subresearcher implementation only as an optional
  bounded recovery path. KaLM remains a saved challenger rather than a second
  production index.

## Next action

V13 full run completed on ar-684/ml-798/ru-10 with frozen v12 runtime. Arabic abstained after 3 searches; Malayalam interrupted and failed finalization after 3 searches; Russian returned a source-supported birthplace, qualified by a remaining identity/clue assumption, after 1 search. Three coordinator turns fell back across the first two cases. Retained native intervals and rejection observations are positive mechanism evidence, not overall success. 46 provider attempts cost $0.1570607; GPU $0.1649; total $0.3219607. Verified 66 output hashes, 53 source hashes and native first queries; sync succeeded, workload exited 2, GPU terminated. Do not scale: first recover actionable validator diagnostics and reproduce/fix coordination and finalization failures with saved checkpoints. [V13 evidence](reports/experiments/2026-09-17-multilingual-team-canary-v13.md).

## 2026-09-16 — 40-search multilingual team canary v6

Completed de-58/hi-354 with pinned Luna, native first query and40-search ceiling after pre-run fixes. Both returned internally supported cited answers after1search and0workers; this validates startup/caching/early-stop behavior, not live multi-round recovery or organizer accuracy.21artifact checksums and53source hashes verified. Total incremental spend$0.1262236 including lead preflight; no GPU remains. Next case selection must include unresolved initial evidence. [Detailed report](reports/experiments/2026-09-16-multilingual-team-canary-v6.md).

## 2026-09-16 — Multilingual team v7 diagnostic

Retain the architecture for development, do not scale this implementation yet. German exercised 40 searches / 17 workers and returned a partial answer with 13 accepted worker fact records, but 13/18 lead plans used validation fallback and the last 27 follow-up searches produced zero accepted facts. Hindi's reader was cost-stopped before any provider call because German consumed the shared allowance; this is not a completed two-case quality test. Total observed spend including gate and GPU was $1.92141347. Artifacts and teardown verified. See [v7 evidence and next actions](reports/experiments/2026-09-16-multilingual-team-canary-v7.md).

### 2026-09-16 — Astra-guided v7 repair

Retain the focused subresearcher architecture; repair coordination and budget failures before increasing search volume. Implemented cross-need evidence links, bounded guided repair, nonrepeating fallback, plateau stopping that preserves untried needs, per-case budgets with finalization reserve, interrupted evidence retention, partial-passage coverage, compact lead context, exact quote provenance, and honest terminal summaries. Integrated offline verification: 202 passed; lint, shell syntax, and diff checks passed. Evidence and limitations: [Astra repair record](reports/experiments/2026-09-16-astra-v7-fixes.md). Proposed next diagnostic: $0.50 model allowance per case / $1.00 aggregate; not launched. No claim of live accuracy improvement.

### 2026-09-16 — v8 budget policy and launch

User approved $2 aggregate model ceiling for two questions, superseding equal per-case caps. Search/continuation limits govern research; model costs share one ledger with protected final synthesis. Admission checks actual native retrieval packet cost before model calls. Verified 205 offline tests and wrapper preflight; submitted v8 once under unchanged RunPod $1.60/hour / 60-minute limits. Outcomes pending in [v8 report](reports/experiments/2026-09-16-multilingual-team-canary-v8.md).

### 2026-09-16 — v8 result: retain controls, fix semantic handoff before scaling

Execution succeeded and generated two partial answers: 25 total searches, $0.36286524 model + $0.7756 GPU. German stopped at 18 searches (v7: 40), Hindi completed 7 searches (v7: no model work). Hashes and teardown verified. Neither answer is confidently resolved. The limiting defects are clue loss in a generic Hindi worker task, a misframed German answer target, and remaining lead support-ID validation failures—not the $2 cap. Retain graceful finalization/shared budgeting; defer scale-up. [Verified v8 evidence](reports/experiments/2026-09-16-multilingual-team-canary-v8.md).

### 2026-09-16 — v9 handoff and recovery result

Native question context, candidate-independent target acceptance, compact fact handles, and validated-conflict-only lead state implemented. Live diagnostic: 3 searches per case, no lead fallbacks; Hindi generated a supported-target person answer, German stopped at a provider failure with retained evidence. Patched the exposed finalization gate and failure classification, then verified English best-effort synthesis from both saved checkpoints without GPU. German remains tentative. Final local verification: 794 passed, 1 skipped; Astra review and private artifact/source readback passed. Total charged models plus GPU across the run and follow-ups: $0.30363725. Retain repairs, do not scale or claim aggregate accuracy. [Full evidence](reports/experiments/2026-09-16-multilingual-team-canary-v9.md).

### 2026-09-17 — v10 new-case diagnostic and panel review

Three panel lanes returned reviews; Claude failed. Fixed disappearing conflicts, dangling final-prompt support and masked research interruption; 814 tests passed, 1 skipped. Arabic and Malayalam each completed 17 searches / 6 workers; Arabic title independently source-supported, Malayalam unresolved. Structural validity does not establish semantic entailment: inferred constraints, date comparison and candidate mixing remain defects. Verified 317 artifact hashes, 53 source hashes, native queries and GPU shutdown. Combined model/GPU cost $1.06375539. Retain architecture, repair semantics before scaling. [Evidence](reports/experiments/2026-09-17-multilingual-team-canary-v10.md).

### 2026-09-17 — v11 generic evidence contracts and checkpoint probe

Implemented audited interpretation corrections, candidate-specific support, retained observations, numeric comparison metadata and robust interruption/finalization handoffs. Final offline verification: 849 passed, 1 skipped. Eight-stage Luna probe: five validated, three exhausted content-validation retries, 11 provider attempts, $0.02014466, zero GPU/retrieval. Rejection survived, but bootstrap still inferred a reference entity and omitted a native interval; Arabic correction was not demonstrated. Fixed the discovered honest-abstention gate offline afterward. Retain structural fixes, reject semantic-completion/scale-up claims; bootstrap provenance and coverage are next. [Detailed evidence](reports/experiments/2026-09-17-generic-evidence-repair-v11.md).

### 2026-09-17 — v12 uncertainty-preserving handoffs

Implemented query-only native interpretation and uncertainty-preserving evidence handoffs with Astra review. Final offline suite: **881 passed, 1 skipped**; lint, shell syntax and diff checks passed. Two logical query-only OpenRouter Luna probes made four provider attempts for **$0.0047636**, no GPU/retrieval. Both initially failed a duplicated answer-target ID requirement; the generic host-derived target repair now passes saved-response replay offline. Original live failures remain recorded. Malayalam retained both numeric intervals and an ambiguous location reading. No full research rerun or accuracy improvement is claimed. Next: bounded unresolved-case coordinator/worker/final verification before scaling. [Detailed evidence](reports/experiments/2026-09-17-uncertainty-handoffs-v12.md).

### 2026-09-17 — V13 full uncertainty diagnostic

V13 full run completed on ar-684/ml-798/ru-10 with frozen v12 runtime. Arabic abstained after 3 searches; Malayalam interrupted and failed finalization after 3 searches; Russian returned a source-supported birthplace, qualified by a remaining identity/clue assumption, after 1 search. Three coordinator turns fell back across the first two cases. Retained native intervals and rejection observations are positive mechanism evidence, not overall success. 46 provider attempts cost $0.1570607; GPU $0.1649; total $0.3219607. Verified 66 output hashes, 53 source hashes and native first queries; sync succeeded, workload exited 2, GPU terminated. Do not scale: first recover actionable validator diagnostics and reproduce/fix coordination and finalization failures with saved checkpoints. [Detailed evidence](reports/experiments/2026-09-17-multilingual-team-canary-v13.md).


### 2026-09-17 — V14 protocol repair verified at saved boundaries

Astra-guided generic repair moved coordinator bookkeeping to host code, retained
uncertainty and correction provenance, fixed uncited-answer and extraction-repair
gaps, and preserved safe failure diagnostics. Full offline suite: 903 passed,
1 skipped. Both repeated saved coordinator boundaries validated; Malayalam used
the existing retry after output truncation. Finalizer separately validated
explicit insufficiency. Total live verification $0.01966931, eight provider
attempts including initial failures; no GPU/retrieval. Retain repair, then test a
bounded full run before scaling. Boundary success is not answer accuracy.
[V14 evidence](reports/experiments/2026-09-17-v14-protocol-repair.md).


### V14 full test verified — repair incomplete

Same three cases rerun with frozen repaired runtime. Arabic: 2 searches, worker
reflection interrupted, unsupported tentative title. Malayalam: 4 searches,
packet interrupted, finalization safely abstained. Russian: 1 search, directly
supported birthplace with an under-supported band-leader clue not qualified in
its final answer. Both hard cases ended before a second coordinator turn.
All finalizers completed; no budget exhaustion. Model $0.10099293 + GPU $0.1864
= $0.28739293. Verified 94 output hashes, 53 source hashes, native first queries,
zero workload/sync/verification exit codes and empty GPU fleet. Do not scale:
reflection/packet fallback, assignment-link evidence loss and answer-value
entailment remain unresolved. No application code changed during this test.
[V14 full evidence](reports/experiments/2026-09-17-multilingual-team-canary-v14.md).


## 2026-09-17 — V15 evidence contract repair (active, unmerged)

Retain generic worker-handoff repairs and the bounded Luna final value/identity
audit at medium reasoning for the next end-to-end experiment. Full suite: 926
passed, 1 skipped. Medium saved-evidence probes passed 5/5; low passed 4/5 and
missed a material identity-role distinction. Ten paid attempts cost $0.0063472,
with no GPU use. Cache replay and offline production integration passed. This is
not a benchmark accuracy claim or a completed v15 GPU run. Details and limits:
[repair report](reports/experiments/2026-09-17-v15-evidence-contract-repair.md).


## 2026-09-17 — User-directed reasoning and output allowance increase

Supersedes the earlier v15 low/medium stage allocation. Initial canary reader:
medium, 32,768 output tokens. Lead coordinator: high, 16,384. Bootstrap,
assignment, extraction, reflection, evidence packet, final proposal and final
audit: medium, 8,192 each. Structured retries retain the existing 2x output
allowance. Finalization reserves the larger proposal/audit calls and retries.
The standalone reader keeps its existing 65,536 ceiling but now uses medium.
Cache request identities include these settings; old requests are not equivalent
hits. No paid run was launched for this policy change. Previous v15 live results
apply to their recorded settings, not these increased limits.


## 2026-09-17 — V16 higher-reasoning real-data run (active, unmerged)

Three development cases completed processing; two failed to finalize. Arabic:
7 searches, 3 lead turns, source-grounded title but candidate-ID mismatch.
Malayalam: 14 searches, 5 lead turns, unknown-fact ValueError bypassed finalization.
Russian: 1 search, tentative cited birthplace with identity uncertainty retained.
No captured output truncation; 41 domain-rejected payloads. Model $0.50513054,
GPU $0.9859, total $1.49103054. 246 output/54 source hashes verified, GPU empty.
Do not scale; fix identity/reference boundaries and replay before another run.
[Full evidence](reports/experiments/2026-09-17-multilingual-team-canary-v16.md).


## 2026-09-17 — V17 shared evidence contract repair (active, unmerged)

Repaired the v16 worker known/new premise mismatch and coordinator/final candidate
binding mismatch. Candidate IDs are case-scoped exact-label references; inferred
targets remain distinct from observation subjects. Audit context retains related
premises and uncertainty. Narrow typed packet recovery reaches finalization.
Saved Arabic and Malayalam failure boundaries replay offline; production-path
normal/injected-failure tests and cache replay pass. Full suite: 943 passed,
1 skipped; strict schemas: 10. Astra scoped review: no material blockers after
follow-up fixes. No paid calls/GPU use, no accuracy claim. Reasoning/output policy
unchanged. [Evidence](reports/experiments/2026-09-17-v17-shared-evidence-contract.md).


## 2026-09-17 — V17 live canary: all three final answers failed

Ran ar-684/ml-798/ru-10 with the shared evidence repair, high lead and medium
workers. Seven workers completed across 19 total searches without the old
inherited-fact crash, but all cases emitted terminal placeholders. Arabic and
Malayalam final prompts overflowed the 64 KB cap because duplicate judgment
metadata survived removal of every fact. Russian abstention used an empty answer
string and failed validation. 162 provider calls; 77 captured invalid payloads,
all finished normally (not truncated). Cost $0.67448866 model + $0.4145 GPU =
$1.08898866. Verified 266 output/56 source hashes and original native searches;
GPU empty. Do not scale: repair final-view compaction and abstention handling,
then replay these real fixtures before another paid run.
[Full evidence](reports/experiments/2026-09-17-multilingual-team-canary-v17.md).


## 2026-09-18 — V18 finalization repair verified offline

Replace fact-deleting history compaction with a deterministic bounded evidence
projection that retains complete candidate/revision dependencies, source-only
opposition, and material uncertainty. Preserve the full authoritative ledger;
use explicit capacity abstention when required evidence cannot fit. Accept empty
typed abstentions and render them on the host. Audit keeps related proof chains
and uncertainty through successful and unavailable review paths.

Saved Arabic/Malayalam/Russian final projections fit their bounds with source
quotes retained; Russian keeps all seven eligible exact-label facts without
merging the alternate name. Structural proposal/audit probes pass. Full suite:
971 passed, 1 skipped; ten strict schemas, scoped Ruff and diff checks pass.
Astra final scoped review: no remaining material blocker. Zero paid/provider
calls or GPU use. Retain for bounded live evaluation; no live accuracy claim.
[Evidence](reports/experiments/2026-09-18-v18-finalization-repair.md).


## 2026-09-18 — V19/V20 uncapped finalization live diagnostic

Removed default final/audit byte caps and increased completion allowances to the
provider maximum 128,000 tokens. Full offline suite: 980 passed, 1 skipped.
V19 startup failed on an incorrect bundle prefix; corrected V20 completed three
cases: Arabic abstained, Malayalam returned a terminal placeholder, Russian
returned a tentative birthplace with conditional identity. 15 searches and
116 provider calls; no fully verified correctness claim. Repeated coordinator
failure is reproduced as ID-only versus canonical eligibility disagreement;
Malayalam final citations were outside the eligible ledger. Larger token limits
alone do not resolve these bugs. Retain cap removal; do not scale before repair.
Verified 182 output/57 source hashes and native initial queries; GPU released.
Total including failed startup: $0.706484 ($0.340484 model, $0.366 GPU).
[Evidence](reports/experiments/2026-09-18-v19-finalization-live-canary.md).

## 2026-09-19 — V21 V20-boundary replay and offline release gate

Replayed all 41 saved V20 structured failures from
`artifacts/private/runs/mast-multilingual-team-canary-v20` through production
normalization, canonical transition, final citation validation, proposal, and
total-finalization boundaries. The run layout matched the brief: 29
direct-with-assumptions payloads, 4 unsupported quotations, 6 coordinator
support-judgment failures, and 2 final citations outside eligible ledger
support. All 29 safe annotations normalized locally; all 4 unsupported quotes
remained rejected; all 6 coordinator payloads agreed with a second canonical
reducer replay; both final citation failures remained rejected. Sanitized
literal fixtures cover the Arabic five-versus-one, Malayalam zero-support,
host-derived final citation, and Russian conditional-value boundaries.

Hypothesis: with the pinned V20 envelopes and host-owned scopes, V21 should
locally normalize all 29 safe annotations, reject all 4 unsupported quotations
and both invalid citations, and produce coordinator support identical to a
second canonical reducer replay for all 6 coordinator cases. The result is
structural evidence for that hypothesis and makes no multilingual accuracy
claim.

Focused V21 gate after the final audit-outage repair: **69 passed, 6 expected
warnings**. Full offline suite: **1054 passed, 1 skipped, 54 warnings**. The
V20 `SHA256SUMS` manifest was
verified before replay with `sha256sum -c SHA256SUMS` (exit 0). Compile,
repository-wide Ruff with `--no-cache`, and diff checks passed; Ruff required
only the two authorized line wraps at `tests/test_v9_question_contract.py:118`
and `tests/test_v9_worker_context.py:45`. Incremental cost **$0.00**;
provider/GPU calls **0**. Retain V21 and mark it ready for a separately
authorized bounded paid canary; do not launch one from this gate. A separate
saved-evidence reconciliation test remains permitted by the offline design
under fresh authorization and its one-reconciliation/final/audit bounds.
Detailed evidence: [V21 Task 4 report](reports/experiments/2026-09-18-v21-canonical-evidence-state.md).

## 2026-09-19 — V21 paid three-case canary

Ran the authorized Arabic, Malayalam, and Russian cases on a RunPod A40 with
OpenRouter Luna. The workload exited 0 and released the GPU. V21 completed all
three cases without a provider stop, terminal placeholder, or uncaught
finalization failure: Arabic and Malayalam returned typed insufficient-evidence
answers; Russian returned an audited tentative birthplace with the unresolved
identity assumption preserved. Two subresearcher rounds ran for Arabic and two
for Malayalam; Russian required no follow-up beyond the original source-language
search.

The run used 13 searches, 65 provider calls, and $0.20591229 model cost. GPU
cost was $0.2285, for approximately $0.4344 direct spend. Compared with V20,
provider calls fell from 116 to 65 and model cost fell by 39.5%. All downloaded
artifact checksums passed. Four Arabic structured payloads were safely rejected:
two unsupported quotations and two out-of-scope fact references.

Decision: retain V21 as the safe operational baseline, but revise before
scaling. The next bounded change is to make coordinator narrative, decisions,
and proposals compile from the canonical requirement state and preserve valid
partial support across rounds. Then replay V21 offline before another paid run.
[Full evidence](reports/experiments/2026-09-19-multilingual-team-canary-v21.md).
# V22 thin evidence repair — 2026-09-21

Retain the generic thin-controller evidence repair for bounded validation.
Coherent fact provenance, cited candidate comparisons, typed stopping, English
output declaration and repair, one-document reader isolation, and deferred L2
publication passed the complete offline gate (1,163 passed, 1 skipped). An
independent final review found four important contract gaps; conflict-aware
stopping, lead-to-finalizer stop metadata, separate initial reader needs, and
same-key cache publication ordering now have passing regressions. The
five-case live set must be independently adjudicated before it is used as an
accuracy gate. Detailed evidence: `reports/experiments/2026-09-21-v22-thin-evidence-repair.md`.

## 2026-09-21 — Serverless thin-controller canary

The CA-MTL-3 retrieval endpoint returned 10 documents and 19 unique passages
in 4.417 seconds. The `de-1110` agentic canary used 5 searches, 5 reads, one
research wave, 28 model calls, and `$0.24722265`; it ended best-effort after a
second researcher reader interruption and did not resolve the case. The audit
found an omitted public-bucket visibility setting that forced zero cache hits,
plus loss of the reader's typed provider failure at the controller boundary.
Retain the regional retrieval path, require explicit cache identity, and retain
typed interruption codes before another paid trial. The endpoint was scaled to
zero and no live pods remained. [Full evidence](reports/experiments/2026-09-21-serverless-thin-controller-canary.md).
