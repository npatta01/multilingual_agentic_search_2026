# RunPod serverless retrieval five-query canary v3

## Outcome

Five sanitized representative queries were sent sequentially to one warm
load-balanced worker. All five requests returned HTTP 200, eight documents,
and no underfill. External latency ranged from 1.429 to 2.130 seconds, with a
1.798-second mean and 1.778-second median. This passes the five-second warm
search gate.

The queries did not have gold relevance labels, so this run validates the live
serving path and latency, not retrieval recall or answer quality. No query,
passage, document, credential, token, cursor, or response body is retained.

## Timing evidence

| Query | External | Service total | Retrieval | Fusion | Reranking |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.130 s | 1.463 s | 165 ms | <1 ms | 1.297 s |
| 2 | 2.023 s | 1.339 s | 222 ms | <1 ms | 1.117 s |
| 3 | 1.778 s | 1.387 s | 166 ms | <1 ms | 1.220 s |
| 4 | 1.632 s | 1.483 s | 169 ms | <1 ms | 1.314 s |
| 5 | 1.429 s | 1.292 s | 137 ms | <1 ms | 1.154 s |

Mean service compute was 1.393 seconds. Reranking used about 88% of service
compute and remains the clearest latency optimization target.

For this placement, the worker started at `2026-09-20T15:29:45.654Z` and the
application became ready approximately 99 seconds later. RunPod reported the
worker ready before `/ready` succeeded, so platform readiness must not be used
as application readiness.

## GPU observation and scaling decision

One NVIDIA RTX 6000 Ada Generation worker served the run. CUDA-backed vector
loading was visible in the privacy-safe startup logs, but RunPod's GraphQL
`latestTelemetry` field returned null for the Serverless worker. Exact GPU
utilization and peak VRAM are therefore unknown and are not estimated here.
A future utilization experiment should add a small NVML sampler around search
execution rather than a general monitoring stack.

Keep one GPU execution slot per worker and scale out for GPU-bound searches.
The live endpoint can scale to five workers under the current account quota;
the configured in-worker admission limit is two searches, with only one search
executing on the GPU at a time. No concurrency change is included in this PR.

The endpoint was restored to minimum zero, maximum five, and a 180-second idle
timeout with FlashBoot enabled. Final health showed zero idle, initializing,
ready, running, throttled, and unhealthy workers. The benchmark was bounded to
one worker. Exact billed amount was not available when this record was written.

## Decision

Retain the current search path and deployment settings. Warm latency is within
the interactive gate. Defer concurrency tuning and GPU-utilization
instrumentation until observed workload requires them.

