# Serverless–Pod parity canary — 2026-09-25

## Outcome

The deployment-parity helper created private Pod template `u0pspei2v1`. It matches the Serverless image pin and all 17 effective environment keys, including endpoint-level overrides; the Pod volume mount is `/runpod-volume`. No environment values or credentials are recorded here.

The endpoint GPU pool was widened from H200-only to 48 GB and 80 GB options: A40, RTX A6000, RTX 6000 Ada, L40S, A100 80 GB PCIe, and A100 SXM4 80 GB. The idle timeout changed from 1 to 180 seconds. The endpoint was kept at minimum zero and maximum one worker for the bounded check.

The cache uses the CA-MTL-3 volume `3x6eequvgw` and the added US-TX-3 40 GB volume `g7kfdww5gz`. Cache preparation completed in 87.15 seconds, verifying nine release files and populating two pinned model revisions.

Pod `2pi47zg8zt7rm7` used an L40S at a displayed $1.09/hour. Its deployed image, registry reference, startup arguments, ports, disk size, mount, and all 17 effective environment values matched. The real image runtime reported Python 3.12.3, Torch 2.8.0+cu128, Transformers 5.15.1, and PyArrow 21.0.0. The older manually prepared Pod environment was not reused.

Pod serving did not become ready: `/live` responded, but `/ready` remained 503 for more than 16 minutes with no GPU memory allocated. A separate instrumented release-load reproduction remained in PyArrow's Parquet read. Copying the 1,771,009,654-byte document file to local storage took 0.59 seconds, but the local Parquet read also exceeded 60 seconds; a single-thread `ParquetFile.read` exceeded 50 seconds. This does not establish a network-volume throughput cause or pinpoint the original service thread's stack. The source file has 100,195 rows and one row group. No serving-code or dependency change was made on the strength of these diagnostics.

The Pod was deleted at 09:07:18 UTC after 1,402.46 seconds since allocation. Charging that entire lifetime at the displayed GPU rate gives an upper estimate of $0.4246, not an invoice. Only an unrelated stopped Pod remained in the account. The temporary CPU cache helper was also deleted; its first startup had omitted required sync-image variables and was an avoidable setup failure. The reusable Texas cache volume and private Pod template remain.

## Bounded Serverless canary

The canary used the managed endpoint `0qwhxnc618yehd.api.runpod.ai` and pinned image digest `e99196a5e439158c9ad5944ae9870d4de8b992517ad8ecfcde9903d9332868b7`. Readiness took 140.009 seconds and the run took 246.138 seconds total. It made two searches across one follow-up wave, with ten documents returned by each search. The controller used two read budget units, including one full-document HTTP read that completed in 38 ms.

All 12 provider calls completed, with reported model cost of $0.03853211 and no run interruption. The initial reader salvaged findings while rejecting one copied excerpt; the later full-document read returned findings without rejection. The English final answer cited the exact funding-section span; its two citations resolve to the same source span, and the answer appropriately notes that the expanded grant name is unavailable. This is a serving and evidence-path check, not a gold answer-quality evaluation; no per-case Luna answer was available in this worktree.

The teardown supervisor timed out while setting the worker ceiling to zero. Root independently verified all worker-health counters were zero and restored `workersMin=0`, `workersMax=1` at 09:01 UTC. A subsequent teardown check briefly reported a throttled allocation; setting the ceiling to zero cleared every worker counter, after which minimum zero / maximum one was restored again. No active GPU workers remained at final verification. The $0.03853211 figure is model cost only; Serverless GPU billing and storage charges were not measured.

Private, ignored aggregate evidence: `traces/deployment-parity-20260925/canary-multiregion/de-58/sanitized-summary.json` and `traces/deployment-parity-20260925/canary-multiregion/de-58/trace-summary.json`. The raw query, source documents, provider requests, and provider responses are not included in this report.

## Retain and next check

Retain the broader GPU pool, both verified cache regions, 180-second idle timeout, and the reusable Pod-template sync helper. This is one successful current-branch end-to-end Serverless check, not evidence that all reader behavior or Pod startup is fixed. Before relying on the Pod fallback, isolate its slow corpus-load behavior and require a real search plus full-document read.

The sync helper passed ten targeted tests, Ruff checks, and a live read-only parity check returning `matches=true`. It mirrors the effective endpoint environment, including endpoint overrides, and prevents changing a Serverless template through the Pod update path. The current template is `u0pspei2v1`. Raw traces and final teardown evidence remain ignored under `traces/deployment-parity-20260925/`.

## Subsequent four-case validation attempt

At the user's request, a bounded batch selected previously consumed cases de-58, ru-10, hi-354, and hi-1182, with a $2 model ceiling, one worker, and a 20-minute stage deadline. Preflight removed run-output metadata from the de-58 replay input to satisfy the strict three-field case contract; no provider call occurred during that correction.

The first case failed the existing 300-second readiness check before any search or model call. RunPod health initially showed zero workers, then one throttled allocation and no ready worker. The batch stopped without dispatching the remaining three cases. Model cost was $0 with zero provider calls. This is an infrastructure startup failure, not additional answer-quality evidence; the earlier successful canary does not establish reliable cold-start availability. The batch teardown completed. Final control-plane state and traces are in ignored `traces/serverless-four-validation-20260925/`, including `cleanup.json`.

## Authorized warm-worker attempt

The user next approved keeping one Serverless worker warm for testing. The endpoint was restricted to A40/A6000 (published compute rate about $1.22/hour), with min=1/max=1 during the bounded batch; both verified cache volumes remained attached. The same four consumed cases, image, retrieval settings, $2 model cap, and 20-minute batch deadline were retained. Live readback confirmed the warm-worker settings.

No worker became ready during the 300-second startup deadline, and no search or model call was made. The first case failed readiness; the remaining cases were not dispatched. Recorded model charge was $0. The supervisor scaled down, and final independent verification confirmed min=0/max=1 and every worker counter zero. The endpoint retains the cheaper A40/A6000 selection. Evidence is ignored under `traces/serverless-warm-four-20260925/`. Keeping a worker warm remains unvalidated because allocation never completed in this attempt.
