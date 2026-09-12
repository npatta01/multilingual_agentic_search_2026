# Portable GHCR + HF Bucket canary: RunPod v1

## Decision

Can a dstack task run the exact private MAST CUDA image without installing
project dependencies at worker startup, execute a real GPU operation and the
MAST fixture, and persist verifiable results through a private Hugging Face
Bucket?

This is the smallest acceptance test for the portable runtime. It does not run
the English question set, download a reranker model, or call an LLM provider.

## Bounds

- One on-demand NVIDIA GPU; no concurrency.
- Maximum price: `$1.00/hour`.
- Maximum duration: 15 minutes.
- Selected offer: RunPod CA-MTL-1 NVIDIA A40 at `$0.49/hour`.
- Stop after one successful canary. A failure would block an evaluation run on
  this image.

## Immutable inputs

- Source revision baked into the image:
  `13e7c68867987463b3a0a4f4c561b58ce6572a23`
- GHCR image:
  `ghcr.io/npatta01/mast-retrieval-gpu@sha256:bdc13568a66a67c9bb6d75729e4857de7b843faf16a9bbcdad748942609fa9cf`
- Base image digest:
  `sha256:b85566342b86d13a67712e9315d40cdc2dad7f8d86df1aff3831f80835edbcca`
- dstack configuration:
  `configs/dstack/mast-portable-ghcr-hf-runpod-v1.dstack.yml`
- Runtime tuple: Python 3.12.3, PyTorch 2.10.0+cu128, CUDA runtime 12.8,
  Transformers 5.15.1, uv 0.8.17.

The task references project-scoped dstack secrets for private GHCR read access
and private Hugging Face Bucket access. Secret values are not present in this
record or the committed configuration.

## Persistence

Private artifact URI:

`hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-portable-ghcr-hf-runpod-v1/output`

The task uploaded nine files, including `runtime.json`, the image build
manifest, the MAST fixture manifests, and `SHA256SUMS`. It then downloaded the
bucket prefix into a clean directory and verified every checksum. A separate
host-side download repeated the checksum verification successfully.

## Result

- Submitted: `2026-09-06T13:09:53.755507Z`.
- Finished: `2026-09-06T13:13:32.891801Z`.
- Final status: `done`; workload exit status `0`.
- Termination reason: `all_jobs_done`.
- dstack-reported cost: `$0.0298`.
- GPU: NVIDIA A40, 47,708,110,848 bytes visible to PyTorch.
- CUDA tensor operation checksum: `1099064147968.0`.
- MAST fixture: passed and wrote its verified manifest.
- HF upload status: `0`.
- Clean HF download verification status: `0`.
- Original RunPod pod ID: `8kkfo5s6nazd4w`.
- Provider teardown check: `runpodctl pod get 8kkfo5s6nazd4w` returned
  `not_found` (HTTP 404).

## Decision outcome

Retain the digest-pinned GHCR image and private HF Bucket path for subsequent
RunPod experiments. The prior Python/PyTorch interpreter mismatch is resolved,
and worker startup no longer installs project dependencies.

The equivalent Vast.ai configuration passed local contract validation, but the
preview returned no matching 48 GB on-demand offer on 2026-09-06. Vast.ai is
therefore **not yet runtime-verified**. Do not describe the image as validated
on both marketplaces until that canary runs successfully.
