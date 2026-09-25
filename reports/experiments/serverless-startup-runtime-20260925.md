# Serving startup runtime — 2026-09-25

## Diagnosis

The earlier 300-second readiness timeout did not establish GPU scarcity. A subsequent warm-worker diagnostic allocated workers and captured container-layer downloads, including 4.0 GB and 3.2 GB layers. Another worker emitted a platform `model ready` message, without verified application readiness. These observations do not prove an application crash or identify why worker turnover occurred. The diagnostic ended at minimum zero with all health counters zero.

## Change and local verification

Source revision: `11d5a4e`. Replace the inherited RunPod/PyTorch development image with an immutable Python 3.12 Bookworm slim base plus Torch 2.8.0+cu128 and its CUDA libraries. Keep Transformers 5.15.1, PyArrow 21.0.0, retrieval settings, and model revisions unchanged. Local image size decreases from 19,632,977,139 to 7,263,010,594 bytes (63.0%). These are local image sizes. Registry manifests independently show compressed layers decrease from 10,836,616,291 to 4,382,847,501 bytes (59.6% less cold-pull data).

The entrypoint emits startup events before importing the application. Application logs identify config, corpus, embedding, reranker, index, and warmup phases with elapsed time, followed by readiness or sanitized failure metadata. Logs use the configured Uvicorn logger and never print environment values or exception messages.

Validation: 74 focused serving/container tests passed; Ruff and shell syntax checks passed. A network-disabled container smoke verified imports and exact Torch/CUDA versions. A real HTTP subprocess inside the container returned liveness, rejected readiness with a deliberately missing corpus, and emitted the expected sanitized failure-stage logs.

## Live verification

Published image: `gcr.io/np-public-training/mast-retrieval-serverless@sha256:4f16544d2e98721a0c1497f2b1e1c3c288908a2dc6beb5f91c770ddd49794d9c`. The embedded source revision is verified. Canonical template `ib6ydag428` uses this digest, and Pod template `u0pspei2v1` parity was verified. The controller image pin is updated. Seven config/container tests passed after the pin change.

The bounded ten-minute warm-worker check requested min=1/max=1 and verified that setting by API readback. All 28 sampled worker inventories were empty (first sample at 1 second, last at 589 seconds), and HTTP readiness probes timed out. No container logs, retrieval result, or model calls were produced. Account balance was sufficient; that does not establish the provider-side cause. The new image therefore remains unverified on a live GPU. This attempt must not be described as an application crash or proven marketplace shortage.

Cleanup set min=0/max=0, verified every health worker counter was zero, then restored min=0/max=1. A final independent readback confirmed the configuration. No OpenRouter calls were made ($0 model cost); GPU billing was not independently reconciled. Keep the prior image for rollback. Ignored evidence lives in `traces/startup-slim-20260925/`.

## Explicitly requested retry

The same image and endpoint were retried with min=1/max=1 and a ten-minute startup bound. A worker record first appeared at the 240-second sample. System logs showed image download, then `image ready, initializing model files` at 12:19:20 UTC and `model ready` at 12:19:34 UTC. These are platform preparation events, not proof that the application or GPU execution started. No `entrypoint_started` event was observed.

A live `/health` snapshot after preparation showed `throttled=1` and `initializing=ready=running=0`. RunPod's [cold-start measurement guidance](https://www.runpod.io/blog/cut-vllm-cold-starts-runpod-serverless) explicitly identifies throttled time as waiting for GPU capacity rather than booting. This supports a placement/capacity wait for this attempt, unlike the earlier ambiguous transport timeout. The available GPU pool is still constrained by the three attached cache regions and CUDA requirement; this is not a claim that RunPod has no GPUs globally. A direct POST search also timed out. No model-provider calls were made.

Ignored retry evidence: `traces/startup-retry-20260925/`, including sanitized worker inventories, platform logs, and `throttled-health.json`.

Retry teardown independently verified min=0/max=1 and all worker counters zero. Retrieval and live GPU validation remain incomplete.
