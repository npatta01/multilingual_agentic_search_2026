# A40 SSH Pod agentic canary (2026-09-24)

## Decision tested

Can the current agentic controller use a single SSH-accessible A40 Pod for retrieval, with the existing Qwen3 release and full-document reads, while producing useful traces on consumed multilingual cases?

## Pinned inputs and setup

- Controller source: `ffba61b` on `codex/agentic-on-main`; clean worktree before and after the trial.
- Corpus release: `sha256:426dda40585d07488bb7369fa03686f53f72179be681209009c3272974f73c1d`.
- Retrieval config: `configs/serverless/browsecomp-plus.toml`, interactive profile (128 dense and 32 BM25 candidate passages, passage reranking, ten returned documents with up to three passages each), Qwen3-Embedding-8B and Qwen3-Reranker-0.6B on CUDA.
- Pod: one NVIDIA A40 in EU-SE-1 at $0.49/hour, 50 GB persistent local volume, private SSH tunnel to the service; real SSH login, CUDA import, and `/ready` 200 were verified.
- Runtime caveat: the pinned GCR serverless image did not start SSH. The successful Pod used RunPod's SSH-ready Ubuntu base plus the checked-out source, locked Python dependencies, and `torch==2.9.1+cu128`. Thus this tests the service code/config/release, not byte-for-byte container equivalence with the pinned image.
- Source artifacts: 13.6 GB release and 16.4 GB Hugging Face model cache copied from the existing EU-RO-1 network volume. A metadata-safe second rsync completed with exit 0; source and destination byte sizes matched.
- Controller traces are private and ignored: `traces/pod-a40-hi354-20260924-v3/`, `traces/pod-a40-de-58-20260924-v1/`, and `traces/pod-a40-hi-1182-20260924-v1/`.

## Results

| Case | Elapsed | Searches | Counted reads | Model calls | Reported model cost | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `hi-354` | 559 s | 9 | 9 | 44 | $0.2348 | Final answer matched the previously known baseline. |
| `de-58` | 133 s | 2 | 2 | 13 | $0.0594 | Final answer produced; no interruption codes. |
| `hi-1182` | 1,132 s | 10 | 10 | 54 | $0.3600 | Final answer produced; one pathological reader generation and one reader timeout. |

Reported model cost totaled $0.6542. During this session the RunPod account balance fell $0.6302; that balance change includes existing storage and is not an exact attribution to these Pods. The first failed, empty A40 Pod has an itemized charge of $0.0625; billing for the subsequent Pods had not yet appeared at inspection time. After teardown, account spend rate was $0.047/hour versus $0.033/hour before; the retained stopped Pod's local disk accounts for approximately the $0.014/hour difference. No GPU Pod or serverless worker remained running.

## What the traces show

- The architecture performed follow-up searches and isolated full-document reads. Each case ended after one discovery wave, though the lead took multiple turns on the hard cases. This trial does not prove later-wave behavior.
- Retrieval was not the main latency source: cumulative service search/read times were about 119/27/138 seconds for `hi-354`/`de-58`/`hi-1182`, versus about 438/105/993 seconds in model calls.
- In `hi-1182`, a medium-reasoning Luna reader request with a 13,982-character user message generated exactly 65,536 completion tokens, hit `finish_reason=length`, and took 369 seconds. Its output repeated invisible `U+200E` and `U+200D` characters tens of thousands of times; neither character occurred in the request. The incomplete output was rejected and the controller continued, but this one call dominated latency and cost $0.0795. This is a reader-generation loop, not RunPod search latency.
- The `hi-354` and `de-58` leads attempted a `supported` stop while filling `conflict_quote_ids`; the host rejected both as `supported_stop_inconsistent_fields`, then the finalizer answered best-effort. The field appears to mix contradictions to the selected answer with evidence against discarded alternatives. `hi-1182` instead tried to inspect a report with no unseen quotes twice.
- One `hi-354` reader record failed validation and was repaired; `hi-1182` had an incomplete reader response and a timeout. These failure categories are visible in `trace-summary.json`.

## Retain / change

Retain the SSH Pod route as a working low-cost diagnostic option. For repeatable deployment, use a Pod-compatible service image that starts SSH and the API, and keep the 30 GB release/model cache on a reusable network volume; stopping a local-volume Pod releases its GPU slot and can prevent restart on that host. Before broader evaluation, give isolated readers a compact, configurable output ceiling and a generic repair for malformed/repetitive output, and clarify the lead's `conflict_quote_ids` contract. Recheck those two behaviors on saved traces before another paid batch.
