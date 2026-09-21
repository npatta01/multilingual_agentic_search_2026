# Multilingual team live canary

## Status

**Engineering execution through v5 complete; architecture gate remains
failed.** The v5 attempt was a bounded engineering canary on `de-58` and
`hi-354`. No accuracy result or pilot-promotion decision is recorded. The
corrected real-question retry is awaiting explicit approval for private
question and compact-evidence transfer; no v6 has been submitted.

This report is a sanitized companion to the [live canary run plan](../../docs/superpowers/plans/2026-09-16-multilingual-team-live-canary.md).
Plaintext queries, documents, provider responses, generated answers, and
execution traces remain in private ignored artifacts.

## Purpose and scope

The canary tests whether the approved isolated-reader and lead/coordinator
architecture can bind to the pinned GPU runtime, preserve native-language
query provenance, perform bounded dense retrieval, and persist private,
checksum-verified artifacts. It is an engineering gate for the next experiment;
it is not an accuracy evaluation and does not establish a production-ready
multilingual system.

The initial arm is dense-first with serial workers. Each case begins with its
untouched source-language query. The intended worker boundary receives compact, need-specific
assignments and packets rather than the complete question; this run failed
to produce those focused assignments. The intended live
bound is one native search plus up to four workers with three focused searches
each, or at most 13 searches per case.

## Frozen inputs and runtime

- Input bundle: `mast-luna-native-baseline-input-v1`.
- Query source SHA-256:
  `ebf92d888f6ab1dfa21fd4f56a42f4590b62f4611ed8730f388f1cfca38b6625`.
- Index-input SHA-256:
  `2d9663d5908b8fcd77280cf5fd12c2dfa86821295b1b4f6bc5097b518fd5978f`.
- Retrieval bundle: private HF Bucket URI recorded in the run plan; seven
  shards were verified before execution.
- Image: digest-pinned `mast-retrieval-gpu` CUDA image.
- Runtime: Python 3.12, PyTorch 2.10.0+cu128, CUDA 12.8, Transformers 5.15.1.
- Retrieval: Qwen3 dense retrieval/reranking through the shared local full
  corpus runtime and fixed-500 worker path.
- Generation: pinned Luna request through the existing cache-aware provider
  adapter.
- Bounds: provider cost below `$1.00` cumulative, GPU ceiling `$1.00/hour`,
  and 60-minute runtime ceiling. Cumulative model cost through v4 was
  `$0.24230692`; v5 added `$0.1027` GPU cost, taking cumulative GPU/dstack
  cost to `$0.6285`. Combined observed model plus GPU/dstack cost through v5
  was `$0.87080692`. v5's `cost_usd` `$0.0195556` is a conservative
  unknown-charge reservation, not confirmed provider billing; both HTTP 400
  requests reported no usage.

## Attempt history

| Attempt | Outcome | Evidence | Cost / artifacts |
| --- | --- | --- | --- |
| v1 | Admission failed | No workload started. | `$0` |
| v2 | Remote preflight failed | Stopped before query download or provider calls with missing `bm25s`. | dstack final `$0.0579` |
| v3 | Workload reached the model but produced no answers | Both cases failed before workers with `ValueError`; 2 native searches, 7 provider calls, 0 workers, 0 answers. The reader observed alias `openai/gpt-5.6-luna`; the legacy coordinator rejected it while `MODEL_ID` and `MODEL_REVISION` were pinned. | Model `$0.06373655`; GPU `$0.08`; 12 downloaded files checksum-verified |
| v4 | Engineering execution complete; architecture gate failed | Workload exit `0`; 22 searches total (11 per case including native), 8 workers, and 106 provider calls in total. Each case recorded 15 accepted worker facts, 50 follow-up document reads, 0 supported requirements, and 1 partial requirement. Both cases reproduced the same lead validation error. | Model `$0.17857037`; GPU `$0.3879`; 217 downloaded files, all checksums verified |
| v5 | Strict schema failure before workers | Workload exit `2`; both cached readers hit, 2 native searches, 2 HTTP 400 lead attempts, 0 workers, and 0 answers. | GPU `$0.1027`; 13 downloaded files, all checksums verified; provider billing unknown |

The v3 process exited `0` even though both cases had errors. The runner was
subsequently changed to exit `2` whenever a case has no answer or an error, so a
future job cannot report false success. The returned-alias boundary was fixed
by allowing the observed alias while retaining pinned request and cache
identity. A fake-provider alias test and cache replay passed.

## Observed behavior

The v3 path reached the model but failed before any worker or coordinator plan
with the pinned model-alias compatibility error. It therefore produced no
decomposition or worker facts.

The v4 `de-58` path reached four workers and ten follow-up searches over 50
documents. It accepted 15 facts and ended with a partial state containing 0
supported and 1 partial requirement. The exact lead validation error was
`lead requirement IDs do not match reader needs`. The reviewer also confirmed
that no requested target was supplied. This is a decomposition-contract
failure, not an accuracy result.

The lead prompt asks the model to concatenate acceptance conditions into each
need; it does not ask the model to concatenate facts. The v4 lead validator
required exactly the answer target and reader-emitted need IDs, preventing new
atomic need IDs when the reader missed them. The v4 Hindi case also reached a
generic fallback. Across both cases, all four worker
assignments, attempted queries, and accepted fact IDs were identical. The Hindi
case therefore does not provide independent multilingual evidence. The v4
architecture gate failed even though runtime and artifact handling completed.

The v5 retry failed earlier at strict lead JSON schema validation. Both cached
readers hit; the run made 2 native searches and 2 HTTP 400 lead attempts, then
dispatched 0 workers and produced 0 answers. A local synthetic probe reproduced
`invalid_json_schema: required must include every properties key`, with
`acceptance_condition` missing because the source default `''` made the field
optional. This exposed an adapter bug and a mocked-test gap, not a provider or
answer-quality result. The fix now requires `acceptance_condition` and adds a
recursive strict-schema preflight guard. The corrected synthetic API check
passed; the real-packet check awaits the explicit data-transfer approval
described below.

The live implementation remains dense-only and serial for this canary. BM25,
parallel workers, and a 24-row A/B/C comparison are outside its evidence.
The 13-search bound is an operational cap for this run, not a claim that the
organizer baseline's search needs have been solved.

## Verification

Completed checks include:

- dstack/Hugging Face direct-mode preflight and private input metadata checks;
- actual CLI local preflight for the dense-first serial configuration;
- real reader and compact bootstrap checks;
- delegated worker/coordinator contract checks;
- zero-provider cache replay;
- missing-`bm25s` startup regression and lexical checks;
- returned-alias compatibility and cache replay checks; and
- Ruff validation.

The post-fix focused suite reported **101 passed** with **15 expected warnings**;
Ruff, the zero-network CLI preflight, and whitespace checks also passed.
The v3 wrapper downloaded 12 files and verified their checksums. v4 downloaded
217 files and verified every checksum with zero failures. The source-language
query hash matched for both cases and `SearchAudit` recorded
`original_query=true` for both. v4 recorded 91 provider calls and `$0.14125187`
with 1 cache hit for de-58, and 15 calls and `$0.0373185` with 67 cache hits
for hi-354. v5 downloaded 13 files and verified every checksum. Its reported
`cost_usd` `$0.0195556` remains an unknown-charge reservation rather than
confirmed provider billing because both HTTP 400 requests reported no usage.
Final accuracy remains unmeasured. No provider response or raw query is in Git.

## Interpretation and next action

No accuracy number, multilingual improvement, or retrieval-quality conclusion
may be drawn from v1--v5. The observed failures were admission, environment
startup, model-alias compatibility, lead-decomposition contract, and strict
schema failures. The local decomposition and case-identity fixes are
regression-tested but have not been live-validated. The v5 worker fix is in
progress: require `acceptance_condition` and add a recursive strict-schema
preflight guard. The corrected real lead must pass on both saved reader packets
with cache and no GPU before another full retry. The existing local fixes also
reject the generic fallback and full-question leakage, while structured cache
schema v2 and case-bound worker identities prevent cross-case worker-response
reuse; same-case replay remains cached. Do not promote the architecture to a
larger pilot until that gate passes.


## Corrected retry v5

Following user authorization, `mast-multilingual-team-canary-v5` was submitted
once with the same two cases, dense/serial setup, pinned CUDA image and input,
and search/GPU limits. The scheduler tried four of four offers at `10:08:22
EDT`, all failed with a provider-supply condition; a retry job was submitted
within the same run at `10:08:54 EDT`, provisioning began at `10:09:00 EDT`,
and the workload was running at `10:15:01 EDT`. These timestamps describe this
run's offer events and do not support a general GPU-shortage conclusion.

v5 finished with workload exit `2` and GPU cost `$0.1027`. Both cached readers
hit; it made 2 native searches and 2 HTTP 400 lead attempts, then dispatched 0
workers and produced 0 answers. Thirteen downloaded files passed SHA-256
verification. The reported `cost_usd` `$0.0195556` is a conservative
unknown-charge reservation, not confirmed provider billing, because both 400
responses reported no usage. The 101-test suite, no-network wrapper preflight,
capability check, Ruff, and focused read-only review passed before submission.

The local synthetic probe reproduced the exact schema failure. The field is
now required and the actual CLI preflight recursively audits eight response
schemas. The corrected code passed 102 focused tests, Ruff, and whitespace
checks. A live synthetic-only request then returned HTTP 200, made one provider
call, and cost $0.0000632; its validated response was cached privately.

The subsequent lead-only check using the two real saved reader packets was
rejected before execution by automatic approval review. Its stated reason was
insufficient explicit authorization to send private questions and compact
evidence to OpenRouter/OpenAI. User approval for that precise transfer and the
full corrected retry has been requested and is pending. No further GPU was
launched. The synthetic pass proves schema compatibility, not real-case
reasoning or architecture acceptance.
