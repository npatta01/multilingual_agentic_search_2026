# Isolated-reader validation, 2026-09-25 UTC

Status: component trials and independent semantic review completed. One live
controller query was interrupted by a retrieval-service error; the other nine
were not launched. This is not an end-to-end accuracy result.

## Frozen scope

- Reader/controller revision: `65bb67e2f3e8c6c62f00f55532feb13b617288c1`.
- Same two-stage reader, pinned Luna model, medium reasoning, full source input,
  and configured 65,536-token ceiling. No reader prompt or architecture change.
- Eight saved question/document pairs from consumed Hindi and German cases.
  Seven contain source text absent from the previous five-pair trial; `de-58/37`
  repeats the source used by `de-58/35` and is explicitly a cache control.
- Three focused-researcher trials use saved search snippets with live model
  calls. Each allows one search and one read; these do not test live retrieval,
  later research waves, lead stopping, or final answers.
- Reader and focused-researcher batches each had a $0.50 model ceiling.
  Queries, documents, requests, responses, and detailed traces remain ignored.

## Reader results

| Pair | Source chars | Findings | New calls / cache hits | Model USD | Provider seconds |
|---|---:|---:|---:|---:|---:|
| hi-354 / 108 | 2,958 | 3 | 2 / 0 | 0.00146520 | 13.17 |
| hi-354 / 200 | 9,350 | 8 | 2 / 0 | 0.00180975 | 11.42 |
| hi-354 / 208 | 9,464 | 1 | 2 / 0 | 0.00110550 | 3.39 |
| hi-354 / 158 | 13,428 | 5 | 2 / 0 | 0.00188320 | 9.18 |
| hi-1182 / 35 | 18,253 | 12 | 2 / 0 | 0.00328315 | 14.67 |
| hi-1182 / 10 | 115,377 | 0 | 1 / 0 | 0.00909885 | 27.78 |
| de-58 / 37 | 56,548 | 1 | 0 / 2 | 0 | 0 |
| de-58 / 47 | 9,576 | 5 | 2 / 0 | 0.00207995 | 10.62 |

All eight completed with no source-integrity errors or reader failures.
They produced 35 findings. The largest source returned an empty selection;
the writer was correctly skipped. Thirteen fresh request traces passed the
full-document isolation check: source text appeared only in selector requests.
An offline repeat, with provider calls forbidden, reused all 15 stage outputs
and made zero provider calls. Provider-reported cached prompt tokens were zero;
these application-cache hits are separate from provider prompt caching.

Two independent Luna reviews checked all 35 findings against their complete
attached source excerpts and found no unsupported strengthening or false
identity joins. Several outputs are only candidate profiles, partial clues,
or evidence against a candidate; they are not recovered benchmark answers.
The empty selection on the largest source is consistent with its unrelated
content. One modest coverage miss remains: `hi-354/158` omitted an additional
spouse/business clue present elsewhere in the document. That clue does not
establish the missing causal link or identify the answer. Exact grounding
does not guarantee exhaustive extraction.

## Focused-researcher results

| Pair | Searches / reads | Exported quotes | New calls | Model USD | Provider seconds |
|---|---:|---:|---:|---:|---:|
| hi-354 / 108 | 1 / 1 | 3 | 4 | 0.00460170 | 36.573 |
| hi-1182 / 35 | 1 / 0 | 0 | 2 | 0.00359280 | 24.770 |
| de-58 / 47 | 1 / 1 | 2 | 4 | 0.00392460 | 20.679 |

All three returned reports accepted by the controller's report validator.
Their citations reference tool evidence and source offsets matched.
The Hindi 1182 researcher chose not to read the available document; this is
not counted as a reader invocation. The short Hindi 354 source triggered the
diagnostic's full-document visibility flag in read selection. A byte-for-byte
audit confirmed its single saved search passage already equals the complete
2,958-character document, and the selection request used exactly that passage.
This is normal short search-result visibility, not a raw-source fallback from
the reader. The initial and final researcher requests did not contain the full
source. The harness's original exit code 1 and flag are preserved alongside
`isolation-audit.json`; they are not presented as an unqualified green run.

Semantic review found one truthful-reporting defect outside the reader:
the no-read/no-quote case reused a host fallback saying validated quotes had
been retained. The correction selects an explicit no-evidence message for
empty evidence, preserves the unresolved assignment, and adds no model call.
All three reports were then replayed from 12 local cache hits with zero provider
calls. The reports and citations remained valid, and the empty-evidence message
was verified in the serialized output. Two targeted researcher checks and Ruff
passed, in addition to the two startup-accounting checks below.

Total reported model spend: **$0.03284470**, across 23 fresh calls. No unknown
provider charges were reported by these component trials.

## Live startup and accounting failure

The stopped A40 Pod could not resume: RunPod reported insufficient GPUs on its
existing host. No new Pod was created. The existing load-balanced endpoint
`0qwhxnc618yehd` then stayed at zero workers. The canonical runner failed after
300.138 seconds, before any search, read, or model call. Its teardown was
verified: zero workers, minimum zero, maximum one. A separate task's Pod was
left untouched. Retained storage costs are not attributed to this trial.

The stored RunPod credentials were stale; the inherited runtime credential
passed authentication and was used for the endpoint attempt.

The failed run exposed a reporting defect: before the live controller existed,
`failure.json` contained empty metrics, so the batch reserved the full $6 case
cap as unknown spend. The trace proves no model dispatch occurred; that $6 is
not a provider bill. The small fix writes the existing CostBudget's call count
and spend on this failure path. Unknown/unreported costs still retain the
conservative reservation. Both targeted regressions and Ruff passed.

Ten consumed input files were validated for a later live trial: `de-58`,
`hi-354`, `hi-1182`, `ru-10`, `ar-684`, `bn-679`, `cy-1037`, `en-943`,
`es-166`, and `ml-798`. Their saved Luna answers are comparison outputs,
not gold labels, and were not supplied to model calls.

Local evidence: `traces/simple-reader-validation-20260925-v1/`, its `-offline`
repeat, `traces/simple-reader-focused-validation-20260925-v1/`, and
`traces/simple-reader-e2e-20260925-v1/`. The original failed-run artifacts are
preserved rather than rewritten after the accounting correction.

## Subsequent shared-service canary

The separate task's existing Pod became ready later in this session. Its
`/ready` response matched the pinned corpus release
`sha256:426dda40585d07488bb7369fa03686f53f72179be681209009c3272974f73c1d`.
The committed canonical canary (`a6ee162`) ran `de-58` with its supported
endpoint URL override, using the original-language query and unchanged
retrieval options. No Pod configuration or lifecycle setting was changed.

The first search failed after 41.779 seconds. A single direct diagnostic request
confirmed an HTTP 503 `SEARCH_DEPENDENCY_FAILED` response in 1.837 seconds;
this is a service failure, not a successful response rejected by the client
schema. The service maps both retrieval and reranker exceptions to that code
and discards their causes, so these artifacts cannot identify which dependency
failed. Readiness alone did not establish a working search path.

The controller recorded `initial_search_interrupted`: one attempted search,
zero reads, zero research waves, and no evidence citations. Its finalizer
reported the missing evidence. The single finalizer call cost **$0.00340120**.
The other nine cases were not launched after this failed one-query gate.
Raw evidence is under `traces/simple-reader-e2e-pod-20260925-v1/`.

Total reported model spend for this validation session is **$0.03624590**
(24 fresh calls, including the interrupted live case). No new GPU allocation
was made; the shared Pod remains owned by the other active task. Its GPU billing
is not separately attributed here. Our serverless endpoint remains at zero
workers, minimum zero and maximum one; our earlier A40 Pod remains stopped.

## Decision

Retain the small isolated-reader design for the next bounded evaluation.
Do not add another verifier, repair loop, or architecture layer on this sample.
Keep the missed partial clue visible as a recall limitation. Full-controller
quality, later waves, and stopping remain unvalidated with this reader revision;
the ten-query live trial still requires a retrieval service that passes search,
not only readiness.


## Bounded retrieval retry and Pod fallback

A subsequent retry at revision `195af716d1f11ba0af66932594eec2fa88336364`
again failed before retrieval or model dispatch. The serverless startup check
ran for 300.128 seconds (300.135 seconds overall), with zero workers and zero
provider calls. The corrected failure artifact reports model cost $0.

Read-only endpoint inspection exposed a placement restriction not displayed
by the CLI endpoint summary: GPU pool `HOPPER_141` only, minimum CUDA 12.8,
and network volume `3x6eequvgw` in CA-MTL-3. This was not a broad GPU-capacity
attempt. These settings were not changed during the retry.

The existing stopped A40 could not restart because its host had no free GPU.
Two fresh Pod allocation requests also failed without returning a Pod ID:

- A100 80GB PCIe, Secure Cloud, existing CA-MTL-3 network volume, advertised
  $1.59/hour. The catalog reported low stock, but allocation rejected the
  requested specifications.
- A40, Secure Cloud, no network-volume or data-center restriction, 50 GB
  persistent Pod disk, advertised $0.49/hour. Allocation likewise rejected
  the specifications.

Both fresh requests used the serverless image's pinned RunPod PyTorch base,
CUDA 12.8 minimum, one GPU, and SSH port 22. Neither reached provisioning.
No model calls or successfully allocated GPU runtime resulted from these
attempts; existing storage charges are separate and were not measured.

Final live verification returned an empty Pod list and zero endpoint workers,
with minimum zero and maximum one. No new volume or Pod was created.
Sanitized local evidence is under `traces/retrieval-retry-20260925-v2/`,
`traces/pod-retrieval-retry-20260925-v1/`, and its `-v2` counterpart.

Deployment parity: Pods can run the same HTTP serving application, model
registry, corpus release, retrieval configuration, and controller adapter as
serverless. The serving source, configuration, and entrypoint show no changes
between the earlier Pod source revision `ffba61b` and this retry's revision.
The earlier manually prepared A40 runtime was nevertheless a different
Python/container environment; it is not proof of identical runtime behavior.
The legacy batch-only Dockerfile is not the HTTP service path.

Pod stop/start preserves persistent disk files but releases the GPU and does
not preserve process or GPU-memory state. Restart still depends on capacity;
it is not guaranteed by retaining the disk. Full end-to-end validation remains
blocked on obtaining a service that passes a real search request.

The subsequent Serverless placement fix and completed current-branch canary are recorded in [Serverless–Pod parity](serverless-pod-parity-20260925.md). The failed retry above remains historical evidence.
