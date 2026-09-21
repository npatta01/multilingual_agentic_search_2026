# Multilingual Team Live Canary Run Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run one bounded dense-first multilingual team canary on `de-58` and `hi-354` after a real runtime and private-artifact preflight.

**Architecture:** The canary uses the approved lead-researcher architecture with an isolated Luna reader, compact evidence packets, and serial subresearchers for the initial live arm. Round 1 always uses each untouched source-language query. The wrapper downloads plaintext queries only under `decrypted-queries/`, restores the pinned retrieval bundle, runs the actual team CLI in the foreground, and synchronizes hashed output while preserving workload and sync failures.

**Tech Stack:** dstack task, pinned private CUDA image, Python 3.12, PyTorch 2.10.0+cu128, CUDA 12.8, transformers 5.15.1, Qwen3 dense retrieval/reranking, Luna, Hugging Face Buckets.

**Spec:** `docs/subresearcher-architecture.md`

## Search ceiling correction — 2026-09-16

User requested more research capacity after confirming the organizer baselines use more than 20 searches. Verified the [official leaderboard](https://mast-benchmark.github.io/#leaderboard) on 2026-09-16: multilingual gpt-oss-20b averages 27.79 search turns and Tongyi-DR-30B 26.04; their English averages are 28.46 and 30.60. These are observed means, not required quotas or proven optimal budgets for our architecture.

Current canary code now allows **40 total searches including the untouched native initial query**, three per focused worker, and up to 39 serial worker assignments so one-search workers cannot prematurely exhaust a separate worker-count cap. The global search budget remains authoritative: this does not allow 39 × 3 searches. Follow-up document capacity is 39 × 5, plus initial exposed documents. Lead finalization and the existing provider dollar cap still terminate early. No paid run was launched and no provider/GPU cost cap was raised.

This supersedes the historical 13-search/four-worker descriptions below or in prior reports. It implements the expanded capacity only, not the full proposed value-based continuation/checkpoint policy or parallel waves. The second advisor scan's bugs remain open; fix and regress them before a live retry.

## Global Constraints

- Canary lineage: `mast-multilingual-team-canary-v1` (failed admission),
  `mast-multilingual-team-canary-v2` (remote preflight failure),
  `mast-multilingual-team-canary-v3` (alias failure), and
  `mast-multilingual-team-canary-v4` (engineering execution complete;
  architecture gate failed), and `mast-multilingual-team-canary-v5` (schema
  failure before workers); qids: `de-58,hi-354`.
- Initial arm: dense-first, with serial workers explicitly enabled; no parallelism proof is required in this canary.
- Round 1 sends the untouched original query in its source language; the original query is never translated to English.
- Provider cost ceiling: `$1.00` total for the canary; GPU ceiling: `$1.00/hour`; dstack runtime ceiling: `60m`.
- Cost accounting uses the current Luna defaults of `$0.40` per million input
  tokens and `$1.80` per million output tokens; the CLI's `$1.00` cap remains
  authoritative for the canary.
- Cumulative model spend after v4 was `$0.24230692`, leaving approximately
  `$0.75769308` under the `$1.00` provider ceiling. Cumulative GPU/dstack cost
  was `$0.5258`, for a combined observed total of `$0.76810692`.
- v5 recorded GPU cost `$0.1027`. Its `cost_usd` value of `$0.0195556` is a
  conservative unknown-charge reservation, not confirmed provider billing:
  both lead requests returned HTTP 400 before usage was reported.
- The wrapper performs one workload attempt and has no whole-run automatic
  retry. The v2, v3, v4, and v5 dstack configs use native `no-capacity` admission
  retry only for `10m`; this does not retry workload or synchronization
  failures.
- Before the workload starts, the wrapper writes SHA-256 entries for every transferred source/config file to the private run output and records the GPU model, compute capability, driver, and tensor-operation result in a private runtime file.
- Secrets are referenced only by dstack names: `ghcr_read_token`, `OPENROUTER_API_KEY`, and `hf_token`.
- Plaintext queries are downloaded only under `decrypted-queries/`; metadata may be kept under `artifacts/private/research-input/`; run output is under `artifacts/private/runs/<runid>`.
- Remote output is private and uses `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/<runid>/output`.
- No final holdout, cross-language evidence sharing, public publication, or unrelated source transfer.

## Frozen provenance

- Input: `mast-luna-native-baseline-input-v1`.
- Query source SHA-256: `ebf92d888f6ab1dfa21fd4f56a42f4590b62f4611ed8730f388f1cfca38b6625`.
- Index-input SHA-256: `2d9663d5908b8fcd77280cf5fd12c2dfa86821295b1b4f6bc5097b518fd5978f`.
- Retrieval bundle: `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/artifacts/retrieval-bundles/mast-retrieval-bundle-v1-index-2d9663d5908b8fcd`.
- Image: `ghcr.io/npatta01/mast-retrieval-gpu@sha256:bdc13568a66a67c9bb6d75729e4857de7b843faf16a9bbcdad748942609fa9cf`.
- Runtime `PYTHONPATH`: `/dstack/run/mast/src:/dstack/run/mast`.
- Model configuration: `configs/research/luna-baseline-canary.toml` and `configs/models.toml`.

The input metadata and seven-shard retrieval bundle were verified as present in
the private Hugging Face storage before this run card was drafted. The earlier
local-environment blocker is superseded: the actual dstack/Hugging Face
preflight passed in direct `hf` mode, and dstack exposes the three secret names
needed by the task. Their values are never written into this repository or
printed.

## CLI and wrapper contract

The live CLI is `scripts/run_multilingual_team_canary.py`. The wrapper invokes:

```text
python3 scripts/run_multilingual_team_canary.py \
  --queries decrypted-queries/<runid>/queries.jsonl \
  --index-inputs artifacts/private/research-input/<runid>/index-inputs.json \
  --run-dir artifacts/private/runs/<runid> \
  --qids de-58 hi-354 \
  --max-cost-usd 1.0
```

Its cheap preflight invokes the same CLI with `--preflight`, the qid list, and
the cost ceiling while omitting remote input paths. The actual workload call is
foregrounded and its output is redirected to the private run directory, so
plaintext query-bearing logs do not reach stdout. The wrapper records status,
creates `source-manifest.sha256` and `SHA256SUMS`, records `runtime-gpu.txt`,
syncs private output, downloads it to a separate verify directory, and runs
checksum verification. A workload failure remains a workload failure even
when synchronization succeeds; the same applies to sync and readback
verification failures.

The current coordinator uses one shared `LocalFullCorpusRuntime` and a
fixed-500 worker path, a cached 16,384-token reader, a cached compact bootstrap,
  and an actual lead/coordinator handoff. Its current bound is 13 searches per
  case: one native search plus up to four serial workers with three focused
  searches each. A cold theoretical provider-attempt count is 176 per case, or
  352 for two cases, before the `$1.00` cost cap and cache hits reduce actual
  work. v4 observed 22 searches total (11 per case including the native
  search), 106 provider calls, 8 workers, and 50 follow-up documents.

The transferred remote mount does not contain the repository's `.git`
directory, so the artifact store's Git-ignore check has no repository root to
validate. The local `.gitignore` already covers `decrypted-queries/`,
`artifacts/private/`, and `/tmp`-style caches; transferring `.gitignore` is not
needed for this task.

## Preflight and execution

- [x] Confirmed dstack/Hugging Face capability preflight in direct `hf` mode.
- [x] Confirmed dstack secret names: `ghcr_read_token`, `OPENROUTER_API_KEY`,
  `hf_token`.
- [x] Confirmed the canary name is unique among the current dstack configs.
- [x] Confirmed the input metadata and seven retrieval-bundle shards exist in
  private storage.
- [x] Run the local wrapper preflight against the actual CLI; it passed for the
  dense-first serial canary configuration.

  ```bash
  bash scripts/run_multilingual_team_canary_dstack.sh --preflight
  ```

- [x] Previewed the task without submission. The declined preview showed four
  eligible RunPod offers: A40 `$0.49/hour`, A6000 `$0.53/hour`, L40
  `$0.82/hour`, with maximum observed offer `$0.84/hour`.

  ```bash
  echo "n" | dstack apply -f configs/dstack/multilingual-team-canary-v3.dstack.yml
  ```

- [x] Submitted v1 once at `12:25:05Z`; admission failed with
  `failed_to_start_due_to_no_capacity`, cost `$0`, and no workload start.
- [x] Submitted v2 once at `12:26:50.847781Z` with the same pinned image,
  pool, and price ceiling plus a native ten-minute `no-capacity` retry. The
  remote preflight stopped before downloading queries or making provider calls
  with `ModuleNotFoundError: bm25s`; dstack's final cost was `$0.0579`.
- [x] Fixed the startup dependency boundary by making the `bm25s` import lazy
  inside the lexical index constructor, so dense-only startup does not require
  BM25. A simulated missing-`bm25s` preflight and lexical tests passed, and a
  regression test now covers missing-BM25 startup.
- [x] Submitted v3 around `12:37Z` under a new namespace with the same pinned
  image, input, worker, cost, GPU, and native ten-minute capacity-retry bounds.
  The unchanged preview was accepted. v3 completed with process exit `0`, but
  both cases failed before worker dispatch with `ValueError`: there were two
  native searches, seven provider calls, zero workers, and zero answers. The
  observed model alias was `openai/gpt-5.6-luna` for the pinned reader request;
  the legacy coordinator rejected that alias while both `MODEL_ID` and
  `MODEL_REVISION` were pinned. Model cost was `$0.06373655` and GPU cost was
  `$0.08`. Twelve downloaded output files passed checksum verification.

- [x] Corrected the returned-alias boundary by allowing the observed alias
  while retaining pinned request and cache identity. A fake-provider alias
  test and cache replay passed. The runner now exits `2` when any case has no
  answer or an error, preventing a false successful job status.

- [x] Submitted v4 under a fresh namespace with the same GPU, runtime, and
  native ten-minute capacity-retry bounds. v4 completed with workload exit
  `0`; the final summary status was `partial`. Across both cases it recorded
  22 searches (11 per case including native), 8 workers, 106 provider calls,
  and model cost `$0.17857037`; GPU cost was `$0.3879`. The de-58 case used 91
  provider calls (`$0.14125187`, 1 cache hit); hi-354 used 15 calls
  (`$0.0373185`, 67 cache hits).

- [x] v4 downloaded 217 files and verified every SHA-256 checksum with zero
  failures. The source-language query hash matched for both cases, and
  `SearchAudit` recorded `original_query=true` for both.

- [x] v4 reached all four worker assignments in both cases, but the worker
  assignments, attempted queries, and accepted fact IDs were identical across
  de-58 and hi-354. This is therefore not independent multilingual evidence.
  Both cases ended with 15 accepted worker facts, 50 follow-up documents, 0
  supported requirements, and 1 partial requirement, with the same lead
  validation error: `lead requirement IDs do not match reader needs`.

  ```bash
  dstack apply -f configs/dstack/multilingual-team-canary-v4.dstack.yml -y -d
  dstack ps -v
  ```

- [x] Verified the v4 remote output listing, downloaded 217 files, and ran
  `sha256sum -c SHA256SUMS` with zero failures. Final artifact checks passed,
  but the architecture gate failed and no answer-quality interpretation is
  permitted.

- [x] Submitted v5 once after the v4 issues review. The scheduler tried four
  of four offers at `10:08:22 EDT`, all failed with a provider-supply
  condition; a retry job was submitted within the same run at `10:08:54 EDT`,
  provisioning began at `10:09:00 EDT`, and the workload was running at
  `10:15:01 EDT`. These timestamps describe this run's offer events and do not
  support a general GPU-shortage conclusion.
- [x] v5 finished with workload exit `2` and GPU cost `$0.1027`. Both cached
  readers hit. The run made two native searches and two HTTP 400 lead attempts,
  then dispatched zero workers and produced zero answers. Thirteen downloaded
  files passed SHA-256 verification. The reported `cost_usd` `$0.0195556` is
  retained only as a conservative unknown-charge reservation; the HTTP 400
  responses reported no provider usage and confirmed provider billing is
  unknown.
- [x] A local synthetic probe reproduced the schema failure:
  `invalid_json_schema: required must include every properties key`, with
  `acceptance_condition` missing. The source default `''` made that field
  optional. The required-field fix is implemented with a recursive strict
  schema preflight guard covering eight schema types. The fixed synthetic
  provider probe returned HTTP 200 with one call and reported `$0.0000632`; its
  summary is cached privately at
  `artifacts/private/schema-probe-synthetic-fixed/summary.json`. The approved
  probe contains only a synthetic literal request.
- [ ] Run the corrected real lead on both saved reader packets with cache and
  no GPU. This probe was blocked before execution by automatic review because
  explicit user approval for private questions and compact evidence to
  OpenRouter/OpenAI is still pending. This is an authorization gate, not a
  technical failure. No v6 has been submitted.

- [x] Focused canary checks passed: four tests covering the real reader,
  compact bootstrap, delegated worker/coordinator path, and zero-provider
  cache replay. The startup regression for a missing `bm25s` dependency and
  lexical checks also passed. The post-fix focused suite reported 102 passed
  with 15 expected warnings, and Ruff passed; this includes the returned-alias
  regression, recursive strict-schema checks, and cache replay checks. The
  strict `required`/`properties` rule follows the
  [OpenAI structured-output requirements](https://developers.openai.com/api/docs/guides/structured-outputs).

The v4 engineering execution completed with valid runtime and artifact
handling, but the architecture gate failed. Both cases reproduced the same
lead requirement-ID mismatch and therefore do not provide independent
multilingual evidence or an answer-quality result. The v5 retry failed earlier
at strict lead JSON schema validation, before workers or answers. The v2
failure was an environment startup failure, and the v3 failure was a pinned
model-alias compatibility failure. User-requested issues were acknowledged as
adapter bugs plus a mocked-test gap; no provider response or raw query is in
Git. The required-field and recursive-schema fix now passes locally, while the
real-question GPU-free validation is awaiting explicit user approval for the
private evidence transfer; no v6 has been submitted.

## Acceptance and interpretation

The canary is operationally valid only when the runtime tuple passes, both qids
are present, the first query is source-language and byte-identical to the input,
the worker mode is serial, the provider cost is at or below `$1.00`, the run
output is private and checksum-verified, and all organizer-facing records are
structurally valid.

This two-row canary was an engineering check for live adapter binding, native
query provenance, isolated context, cost controls, and artifact handling. It
was not the 24-row A/B/C pilot and cannot establish multilingual accuracy or a
BM25/parallel-worker decision. Do not promote the architecture to that pilot
until the reader-to-lead requirement contract is fixed and live-revalidated.

Known implementation limitations remain part of the canary record: the live
coordinator is serial and does not exercise parallel-worker behavior or BM25;
its legacy global zero-yield policy is not enabled, and the legacy local helper
can permit a third search through `new_strategy_proposed`. A local fix for the
lead decomposition and case-identity contracts is implemented and covered by
local regressions, but has not been live-validated. These policy paths are not validated by this canary.


## Authorized corrected retry: v5

User authorized fix and retry after the v4 report. The smallest decision test
remained de-58 and hi-354 with untouched native initial queries and serial Luna
workers. v5 used the same pinned input, corpus, CUDA image, retrieval
configuration, 13-search/four-worker caps, GPU price ceiling, and 60-minute
deadline.

The scheduler tried four of four offers at `10:08:22 EDT`, all failed with a
provider-supply condition. A retry job was submitted within the same run at
`10:08:54 EDT`, provisioning began at `10:09:00 EDT`, and the workload was
running at `10:15:01 EDT`. These timestamps describe this run's offer events;
they do not support a general GPU-shortage conclusion.

v5 completed with workload exit `2` and GPU cost `$0.1027`. Both cached readers
hit. It made two native searches and two HTTP 400 lead attempts, then
dispatched zero workers and produced zero answers. Thirteen downloaded files
passed SHA-256 verification. Its `cost_usd` value of `$0.0195556` is a
conservative unknown-charge reservation, not confirmed provider billing: the
HTTP 400 responses reported no usage.

A local synthetic probe reproduced the failure as
`invalid_json_schema: required must include every properties key`, with
`acceptance_condition` missing. The source default `''` made that field
optional. The worker fix is in progress: require the field and add a recursive
strict-schema preflight guard. The corrected real lead will be tested locally
on both saved reader packets with cache and no GPU before a fresh full retry.
No provider response or raw query is in Git. No larger pilot is authorized by
a successful process exit alone.


### Post-v5 correction and current blocker

The required-field fix passed 102 tests and the CLI now audits eight strict
schemas. A live synthetic-only API check returned HTTP 200 ($0.0000632), using
private typed cache storage. The real saved-reader-packet lead check was
rejected before execution by automatic approval review, which requires explicit
authorization for the private questions/evidence and OpenRouter/OpenAI
destination. That approval is pending; no further GPU retry has started.

## Pre-retry code audit — 2026-09-16

Retry is held pending the confirmed correctness fixes and regression gates in [the code audit](../../../reports/experiments/2026-09-16-subresearcher-code-audit.md). Existing 102 passing tests do not clear these newly reproduced failures. No runtime source was changed and no paid work was launched during this audit.

## Audit fixes — local verification

The five principal audit findings have implementation fixes and 276 passing targeted local tests. See the audit report's fix section for semantics, cache-v3 migration, and remaining scope. Budget-stopped outputs retain completed evidence but are explicitly incomplete. No paid retry has been launched; live quality remains unverified.

## Independent panel scan after fixes

Sol, Astra and Claude returned valid reviews; Gemini's response failed the review format check. Primary local reproductions confirmed five remaining issues. Another paid canary remains on hold pending non-budget evidence-preserving termination, contradiction resolution, lead ID canonicalization, bootstrap cost-stop classification and invalid-cache recovery. See [the verified panel scan](../../../reports/experiments/2026-09-16-advisor-panel-scan.md). No runtime source was modified during the scan.

## Panel fixes verified

The five confirmed panel findings are now fixed; 311 targeted local tests, Ruff, wrapper shell syntax and diff whitespace checks pass. Astra confirmed no remaining blockers in the reviewed fix paths. Expected provider failures retain completed evidence under explicit stopped results; exhausted final-answer fallbacks cannot report success. Contradictions remain unresolved until an explicit evidence-linked resolution capability exists. See the panel report's fix completion section for exact scope and verification. Live answer quality remains unverified; no paid retry was launched.

## Authorized 40-search run: v6 preparation

User requested a run of the updated diagram/40-search configuration. Objective: establish that the corrected reader → lead → repeated focused-worker → final-answer path runs on de-58 and hi-354 without lost evidence or unused worker-answer failures. This is a two-case engineering canary, not an accuracy estimate.

- Local preparation: fix status-only contradiction persistence, non-budget lead evidence retention, and packet-only coordinated workers with targeted regressions.
- Pre-GPU live lead gate: two saved reader packets, normally two calls / at most four with repair, cache-aside, $0.08 cap. Automatic review rejected this gate before execution and requested payload/destination-specific consent. An explicit question is pending for German/Hindi queries and retrieved evidence via OpenRouter → OpenAI Luna. No attempt will bypass that rejection.
- Remote run: unique mast-multilingual-team-canary-v6, 40 searches per case including original native query, at most three searches per worker, serial/dense-only; model cap $0.65; RunPod only, same pinned CUDA image, GPU <=$1/hour, max60m, bounded10m no-capacity retry only. No submission yet.
- Artifact destination: hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v6/output. Verify downloaded SHA256SUMS, source manifest, case traces, search counts, costs and actual answers before declaring success.
- Expected cache behavior: reuse persisted retrieval bundle and initial reader entries where identities match; changed orchestration prompts may miss. New worker calls depend on early stopping. A fully expanded two-case run could request hundreds of Luna calls (up to roughly632 without repairs); the monetary cap can stop it well before that ceiling. No claim of reaching40 searches is made.
- Capability preflight passed with direct hf. Prior v5 is terminal failed, not running. Declined v6 preview found two distinct offers: A40 and RTX A6000 in RunPod EU-SE-1. Offers are observations, not reserved capacity.
- Pinned OCI image is not present in the local container store; reuse prior verified remote compatibility evidence for the unchanged image/dependencies and enforce its CUDA gate again remotely. Local source/wrapper preflights remain required before launch.

### v6 local gate complete

All three consequential v2 scan findings fixed, plus known response latency accounting. Integrated bounded suite:310 passed; Ruff, wrapper shell syntax and diff checks passed. Packet-only coordinated workers omit the unnecessary answer call. Actual wrapper preflight passed with40 total searches,39 possible serial assignments,3searches/worker, pinned Luna and$0.65 cap.

Ready next step: upon the pending explicit OpenRouter→OpenAI payload approval, run the saved-reader lead gate (up to$0.08); inspect its sanitized results and cache/cost counters; refresh declined capacity preview if needed; submit v6 exactly once if lead gate passes; monitor and download/hash-verify results. No paid work has been executed in this turn.

### v6 authorization and live lead gate

User explicitly approved the payload/destination and budget with “go ahead.” Initial real lead probe returned four HTTP200 responses but all omitted literal answer-target ID. Added explicit required_requirement_ids and literal ID wording to the lead prompt, preserving validation.31 affected local tests and Ruff passed. Corrected probe passed both saved reader cases on first calls (one requirement each) and published cache entries. Total probe spend:0.005546 +0.0010364 =$0.0065824, below$0.08. Capacity preview refreshed with two eligible RunPod offers. Submitted v6 once after passing the gate; outcome verification pending.

### v6 completed and verified

Run done; workload/sync/verification all0.21 downloaded files passed checksums;53source files matched. Both questions internally supported with citations,1search each,0workers. Model$0.0027412 + GPU$0.1169 + preflight$0.0065824 = $0.1262236 total this attempt. Fleet has no remaining instances. See [v6 report](../../../reports/experiments/2026-09-16-multilingual-team-canary-v6.md).

Decision: runtime/early-stop gate passed, but multi-round live gate remains unexercised. Next action is select development cases with unresolved initial-reader evidence and run a bounded follow-up; do not infer recovery quality from these two early-finalization cases. No further run submitted.

## Unresolved-evidence canary v7 — prepared

User agreed early stopping was appropriate for v6 and requested testing other examples. Select de-1110 and hi-1182 from existing baseline reader audits, without using gold labels or judged answer scores. German has one fact (candidate track name) but two unresolved needs establishing album identity/runtime/release and track23. Hindi has four disparate biographical fragments and two unresolved needs establishing the same person's identity and career start. Each case has a validated reader record and concrete missing evidence.

Selection provenance is retained in artifacts/private/gap-canary-selection-v1/selection.json; original case envelope hashes are3932a7613eda77178e7fc1858017d746270d27eb63606c770a85ab7d2d153fbd and8ec0990a2dd08a02e1dfed0bd6826e928c9fd42ca3751dc9a66f6a94525044c3. Historical artifacts were read from the d5a5 worktree, but current a888 code remains authoritative.

Objective: determine whether natural unresolved evidence triggers focused workers and whether returned evidence closes those gaps. Keep reasonable early stopping; never force rounds just to hit a search quota. This is a purposively selected two-case diagnostic, not aggregate accuracy.

User explicitly approved these specific cases to OpenRouter→OpenAI Luna after automatic review requested renewed payload-specific approval. Lead gate <=$0.08, remote model <=$0.65, GPU <=$1/hour,60m,40total searches/case,3/worker, serial/dense-only. Expect two lead calls, at most four with repair; initial readers should replay if identity matches; worker/coordinator misses depend on new search results, with monetary cap authoritative.

Artifact destination: hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v7/output. Local wrapper preflight passed with zero network/provider calls. Runtime and source are unchanged from v6 except selected qids and run ID; prior verified image/GPU contract reused and checked again remotely. Lead check and declined capacity preview in progress; no GPU submitted yet.

### v7 lead gate passed; capacity pending

Lead check validated de-1110 on one call and hi-1182 on the repair call,3calls total,$0.00499066. German requirements:2partial/2missing; Hindi:3partial/4missing. Both answer-target requirements are incomplete. Cache entries published. This confirms suitable model-identified gaps without forcing research or altering evidence.

Declined dstack preview and a separate exact-envelope offer query both returned no matching RunPod offers under the existing$1/hour,48GB GPU/RAM,8CPU,100GB disk,on-demand constraints. No submission, provider change, resource reduction or price increase occurred. Next action: bounded read-only capacity refresh, then exactly one v7 submission if an acceptable offer becomes available.

### v7 capacity diagnosis and pending budget choice

Read-only exact-hardware query with a wider diagnostic price filter found compatible A10080GB offers in RunPod EUR-IS-1 and US-MD-1 at$1.59/hour. The actual run config remains capped at$1.00/hour and was never submitted. Asked user whether to authorize$1.60/hour for this single60-minute run, keeping the total model cap$0.73 unchanged, or keep$1/hour and wait. This is a new spending choice, not a request to repeat the approved data-transfer consent. No GPU spend incurred for v7; only the completed$0.00499066 lead gate.

### v7 GPU authorization confirmed

User explicitly approved the GPU run after the$1.59/hour offer and$1.60/hour ceiling were explained. v7 max_price updated to1.60;60m duration,RunPod-only pool,$0.65 remote model cap and$0.08 lead-gate cap unchanged. Data transfer approval for de-1110/hi-1182 remains in force.

### v7 submitted once

Fresh capability preflight passed. Declined preview showed two A10080GB offers in RunPod US-MD-1 and US-MO-1 at$1.59/hour; submitted v7 once with approved$1.60/hour max. First check: provisioning. Prior v6 remains done. No duplicate run. Final artifact/quality checks pending. The wrapper's human-readable preflight sentence still contains the historical$1/hour GPU text; actual dstack config/offer cap is$1.60/hour. This text does not enforce pricing.

### v7 complete: repeated fallback research and shared-budget starvation

Verified final artifacts in [the v7 report](../../../reports/experiments/2026-09-16-multilingual-team-canary-v7.md). German used 40 total searches, 17 workers, and 18 lead steps; 13 lead steps fell back after validation failures. It returned 13 accepted worker facts and a partial answer. The final 27 follow-up searches added no accepted facts. Hindi performed its native retrieval, then the reader reservation ($0.1754356) exceeded the remaining shared model budget ($0.09917719); no Hindi provider call or worker ran. Overall execution_failed/workload exit 2 correctly represents this incomplete test.

Remote model $0.55082281, lead gate $0.00499066, GPU $1.3656; total $1.92141347. All 391 output hashes and 53 source hashes verified, both native question strings unchanged, sync/readback exit 0, fleet empty after termination. No GPU remains running.

Next: fix invalid-plan diagnostics/prompt-schema consistency, repeated zero-yield fallback continuation, missing query-length enforcement, and per-case bootstrap/finalization reservation before another paid test. Investigate missing initial-reader cache replay. Hindi still requires a model-backed test; no retry or budget increase authorized by this result itself. Existing user authorization covers task-scoped OpenRouter use; do not re-request data-transfer permission for routine tests within agreed scope and spend.

### Astra-guided v7 fixes — in progress

User requested comprehensive bug diagnosis and implementation. Canonical repair evidence: [Astra v7 repair record](../../../reports/experiments/2026-09-16-astra-v7-fixes.md). Scope includes lead contract/relinking, fallback and plateau behavior, focused queries, per-case budgets and final reserve, partial document coverage, interrupted evidence retention, exact quote provenance, compact context, strict cache replay, and honest outcome summaries. No paid retry or budget increase launched. Next: complete integrated local regressions and independent review, then prepare a bounded next experiment.

### Astra-guided v7 fixes — verified locally

Implementation complete: 202 integrated offline regressions passed; Ruff, shell syntax, and diff whitespace checks passed. Offline preflight confirms $0.50 per case / $1.00 aggregate with $0.1184 protected finalization reserve per case and 40-search maximum. Confirmed fixes and limits are in the Astra repair record above. No paid retry launched. Next experiment should measure useful evidence gained per search, fallback/repair frequency, per-case costs, and actual Hindi completion; local tests do not establish answer accuracy.

### v8 authorized — turn-limited research, shared emergency cap

User approved a two-case diagnostic with a $2 aggregate model ceiling, no fixed per-question monetary allocation, up to 40 searches per case, and protected best-effort final synthesis. Reuse de-1110 and hi-1182; native first queries unchanged. Preserve RunPod-only pinned runtime, $1.60/hour maximum and 60-minute duration; GPU cost is separate.

Decision: check whether the repaired coordinator stops unproductive searches, retains useful evidence, and completes both cases. This remains serial/dense-only, not a test of hybrid retrieval or parallel workers. Bounds: at most 80 total searches, model calls variable within $2; cache hits depend on exact request identity and are not guaranteed. Stop early for sufficient evidence or lack of useful progress. Before another case, check bootstrap and finalization admission.

Persistence: local artifacts/private/runs/mast-multilingual-team-canary-v8; remote hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v8/output. Verify output/source hashes, native query identity, per-case search/fact/answer outcomes, cost, and GPU teardown. Capability preflight passed. Declined preview found multiple eligible RunPod offers ($0.49–$1.59/hour). Submission pending final local policy tests; no GPU submitted yet.

### v8 submitted once

Shared aggregate policy implemented and verified: 205 offline tests passed, lint/diff checks passed, real wrapper preflight passed. Admission prices the actual native retrieval packet; bootstrap and research protect final synthesis. No per-case monetary cap. Frozen 53 runtime source hashes. Fresh declined preview found 10 eligible offers; one v8 submission succeeded. Next: verify runtime/GPU gate, inspect per-case outcomes, download and hash-check outputs, record cost and teardown.

### v8 complete — graceful execution, unresolved answer quality

Both cases generated partial best-effort answers without cost interruption: German 18 searches / $0.25373950; Hindi 7 searches / $0.10912574. Model total $0.36286524; GPU $0.7756; combined $1.13846524. All 230 output hashes and 53 frozen source hashes verified, native query identities preserved, workload/sync/readback all zero, run done, fleet empty.

The run exposed semantic handoff defects: Hindi's generic fallback task omitted the descriptive clues; German's answer target shifted from requested track to candidate album. Hindi also had two lead fallbacks from unknown support IDs (one preceding length failure). Neither case was solved confidently. Next: preserve question/clue context in worker assignments, preserve requested answer type, reproduce support-ID failures, then rerun a bounded diagnostic. Do not scale or raise spending yet. Details: [v8 report](../../../reports/experiments/2026-09-16-multilingual-team-canary-v8.md).

### v9 approved — preserve task meaning across handoffs

User approved Astra's five-part repair and bounded rerun. Implement immutable native-question context at every worker model seam; preserve source-quoted requested output separately from candidate hypotheses; replace generic fallback searches with concrete native anchors; use compact case-scoped coordinator fact handles with exact provenance mapping and bounded rejection witnesses; distinguish evidence gaps from source-backed conflicts. Keep first retrieval unchanged, cheap Luna workers, compact lead, 40-search ceiling, shared $2 model safeguard, and protected final synthesis.

Ownership: Luna workers own canary bootstrap/worker-boundary changes and coordinator fact-reference changes; primary owns prompt context, fallback anchor selection, conflict validation, integration, review, and run verification. No new dependencies or standalone parsing framework. Next: integrated offline regressions and Astra review, then one v9 submission under the established RunPod $1.60/hour / 60-minute limits.

### v9 verified locally

758 tests passed, 1 skipped; lint, shell syntax, diff checks, and real-wrapper preflight passed. Astra's four implementation findings fixed and independently rechecked. Native question, requested-output acceptance, alias fallback/cache identity, and validated-conflict-only lead state covered. Frozen 53 source hashes. Declined preview shows 12 eligible RunPod offers ($0.53–$1.59/hour); one submission next.

### v9 complete — improved Hindi identification, German interrupted

Verified 56 output hashes, 53 frozen source hashes, both unchanged native initial queries, successful artifact sync/readback, and GPU shutdown. Hindi generated a person-name answer after 3 searches / 15 worker facts / no lead fallbacks, with internally supported target but partial ancillary clues. German stopped after 3 searches / 3 worker facts at a provider failure, retaining evidence without final synthesis. Total charged model $0.10853085 plus GPU $0.19 = $0.29853085. Overall execution_failed correctly reflects the missing German answer.

Next: repair the expected-provider-failure finalization gate, distinguish safe HTTP/network/response/usage failure classes, preserve bounded accounting, explicitly require English final output. Offline regressions first, then saved-checkpoint final synthesis without GPU under the remaining shared $2 model envelope. Details in the v9 report; do not relabel original run as successful.

### v9 recovery follow-up complete

Fixed independent finalization after expected research-call failure, safe provider failure classification, one bounded transient retry, single charging, and English/tentative final output. Authentication/configuration/provenance failures still stop. 794 offline tests passed, 1 skipped; lint/wrapper checks and Astra's 28 targeted checks passed. Saved-checkpoint synthesis generated both English answers without GPU or new retrieval; German remains tentative. Both follow-up artifact sets downloaded and 10 hashes each verified, including changed source snapshots. Total v9 plus follow-ups $0.30363725 including GPU; no GPU running.

Next research decision: retain these repairs, assess German's unresolved track/album evidence and run a representative patched multi-round diagnostic before scale-up. The approved implementation/test task is complete; neither aggregate accuracy nor a successful full German rerun is claimed.

### New-case diagnostic v10 — 2026-09-17

User requested clarification of the prior model-call failure, broader query testing, and optional panel code/trajectory review. Standard four-lane read-only panel launched with one frozen packet. Original v9 failure cannot be narrowed beyond a model request through OpenRouter; new typed diagnostics will classify future failures.

Metadata-only development selection fixed four new distinct-language/distinct-ID cases: ar-684, ru-10, ml-798, de-469. Three have unresolved baseline needs, one has none. Native questions inspected only after selection; no gold/holdout opened. Existing $2 model aggregate / RunPod $1.60 per hour / 60-minute envelope retained. No GPU submitted yet. Canonical run record: [v10 diagnostic](../../../reports/experiments/2026-09-17-multilingual-team-canary-v10.md). Next: assess review findings, verify launcher selection expansion, then one bounded run if no blocker.

### v10 submitted once after panel verification

Sol, Astra and Gemini answered the standard read-only review; Claude runtime failed. Verified/fixed conflict disappearance, final-prompt support pruning and separate research/finalization reporting. Retained explicit no-conflict-resolution limitation. Final 814 tests passed,1 skipped; wrapper/lint checks passed,53 runtime hashes frozen. Reduced the frozen cohort before outcomes to ar-684/ml-798 to leave research headroom within $2. Submitted v10 once after declined 14-offer preview; results and shutdown verification pending.

### v10 complete — semantic repair before scale-up

Both new cases completed 17 searches / 6 workers and best-effort synthesis. Arabic's final title matches independent primary-source adjudication; Malayalam remains tentative and unsupported across all clues. Model $0.47255539 + GPU $0.5912 = $1.06375539. Verified 317 output hashes, 53 runtime hashes, native first queries, run exit 0 and empty GPU fleet. Panel structural fixes passed 814 tests, 1 skipped before launch. New semantic defects: inferred restrictions promoted to native requirements, false date entailment, and mixed-candidate citations. Next: audited interpretation correction plus candidate/entailment checks, offline first and saved-checkpoint replay before another GPU run. This recommended next repair is not yet implemented.

### v11 checkpoint probe complete — bootstrap semantics still unresolved

Generic evidence contracts and recovery handoffs implemented; 849 offline tests passed, 1 skipped. Saved-checkpoint probe completed eight logical stages / 11 provider attempts for $0.02014466, no GPU or retrieval. Five stages validated; three content-validation failures. Candidate rejection was retained, but bootstrap still promoted an inferred location and omitted a numeric clue; Arabic revision was not demonstrated. Honest abstention was incorrectly rejected by the final gate and has now been fixed offline. Retain contracts, do not scale; next repair native-clause/hypothesis separation and numeric coverage gaps. [V11 report](../../../reports/experiments/2026-09-17-generic-evidence-repair-v11.md).

### v12 implementation and query-only probe complete

Implemented query-only native interpretation and uncertainty-preserving evidence handoffs with Astra review. Final offline suite: **881 passed, 1 skipped**; lint, shell syntax and diff checks passed. Two logical query-only OpenRouter Luna probes made four provider attempts for **$0.0047636**, no GPU/retrieval. Both initially failed a duplicated answer-target ID requirement; the generic host-derived target repair now passes saved-response replay offline. Original live failures remain recorded. Malayalam retained both numeric intervals and an ambiguous location reading. No full research rerun or accuracy improvement is claimed. Next: bounded unresolved-case coordinator/worker/final verification before scaling. [V12 report](../../../reports/experiments/2026-09-17-uncertainty-handoffs-v12.md).

### V13 three-case full run submitted

User requested a few full cases. Submitted ar-684/ml-798/ru-10 once with tested v12 runtime, $2 total model cap and existing $1.60/hour / 60-minute GPU envelope. Preflight and source-hash comparison passed. Results and teardown pending in [v13 report](../../../reports/experiments/2026-09-17-multilingual-team-canary-v13.md).

### V13 verified and terminated

V13 full run completed on ar-684/ml-798/ru-10 with frozen v12 runtime. Arabic abstained after 3 searches; Malayalam interrupted and failed finalization after 3 searches; Russian returned a source-supported birthplace, qualified by a remaining identity/clue assumption, after 1 search. Three coordinator turns fell back across the first two cases. Retained native intervals and rejection observations are positive mechanism evidence, not overall success. 46 provider attempts cost $0.1570607; GPU $0.1649; total $0.3219607. Verified 66 output hashes, 53 source hashes and native first queries; sync succeeded, workload exited 2, GPU terminated. Do not scale: first recover actionable validator diagnostics and reproduce/fix coordination and finalization failures with saved checkpoints. [V13 report](../../../reports/experiments/2026-09-17-multilingual-team-canary-v13.md).


### 2026-09-17 — V14 protocol repair verified at saved boundaries

Astra-guided generic repair moved coordinator bookkeeping to host code, retained
uncertainty and correction provenance, fixed uncited-answer and extraction-repair
gaps, and preserved safe failure diagnostics. Full offline suite: 903 passed,
1 skipped. Both repeated saved coordinator boundaries validated; Malayalam used
the existing retry after output truncation. Finalizer separately validated
explicit insufficiency. Total live verification $0.01966931, eight provider
attempts including initial failures; no GPU/retrieval. Retain repair, then test a
bounded full run before scaling. Boundary success is not answer accuracy.
[V14 evidence](../../../reports/experiments/2026-09-17-v14-protocol-repair.md).


### V14 full run

User requested testing the completed protocol repair. Same three-case cohort,
$2 model aggregate and existing GPU envelope. Preflight and 24 targeted checks
pass; 53 source hashes frozen. Results and shutdown verification pending in
[V14 full-run report](../../../reports/experiments/2026-09-17-multilingual-team-canary-v14.md).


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
[V14 full evidence](../../../reports/experiments/2026-09-17-multilingual-team-canary-v14.md).
