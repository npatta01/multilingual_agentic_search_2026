# Runpod retrieval batch runbook

This runbook packages the staged retrieval pipeline as a one-shot, non-root
batch image. The image does not expose a port or start a service. It writes
metadata-only manifests and private run artifacts, then exits.

## Verified image

The base was selected from the live Runpod GPU catalog on 2026-08-15. The
secure-cloud A40 (48 GB) was available with medium stock at `$0.44/hour`.
The image uses the CUDA/PyTorch runtime below, pinned by its registry digest:

```text
docker.io/pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385
```

Build and inspect the local image:

```bash
podman build --tag mast-retrieval-gpu:task10 \
  --file containers/Dockerfile.gpu .
podman image inspect mast-retrieval-gpu:task10 \
  --format 'id={{.Id}} user={{.Config.User}} entrypoint={{json .Config.Entrypoint}}'
```

Verified local build ID:

```text
sha256:0de3fbadee6a340572bb9a58eff327b0592eaaa48683dcf798d8bb05b40b5f23
user=1000
entrypoint=["/opt/mast-retrieval/scripts/runpod_job.sh"]
```

The image's `/opt/mast-retrieval/build-manifest.json` records the base digest,
`uv 0.8.17`, and managed Python `3.12.11`. The image's
`/opt/mast-retrieval/lockfile.sha256` records the locked package checksum:

```text
2cfed012812f5726d788dca513aff3a181ca944c1f3f65c91352d93668e2c751
```

The Dockerfile copies `pyproject.toml`, `uv.lock`, and `README.md` before
source files, and performs both the dependency-layer and final
`uv sync --frozen --no-dev` installs. Runtime `UV_NO_DEV=1` and
`UV_NO_SYNC=1` prevent a one-shot job from attempting a dev dependency
resolution or contacting a package index after the image is built.

## Local fixture verification

Run the fixture without GPU access or network access. `RUN_ARTIFACT_DIR` must
be the absolute path corresponding to the configured private artifact root and
the explicit run ID:

```bash
podman run --rm --network none \
  -e PILOT_CONFIG=/opt/mast-retrieval/configs/pilot.toml \
  -e PILOT_STAGE=fixture \
  -e PILOT_RUN_ID=task10-container-fixture \
  -e RUN_ARTIFACT_DIR=/opt/mast-retrieval/artifacts/private/runs/task10-container-fixture \
  mast-retrieval-gpu:task10
```

The verified run emitted `run-manifest.json` and `VERIFIED.sha256`. For an
artifact copied from the pod to a local directory, verify the digest without
depending on the pod's absolute path:

```bash
copied_dir=artifacts/private/container-smoke
recorded_sha256=$(awk '{print $1}' "${copied_dir}/VERIFIED.sha256")
actual_sha256=$(sha256sum "${copied_dir}/run-manifest.json" | awk '{print $1}')
test "${recorded_sha256}" = "${actual_sha256}"
```

The final manifest remains the content-addressed `RunManifest`; the supplied
`PILOT_RUN_ID` only names its private run directory. A non-fixture stage also
requires `PILOT_MODEL_REVISION`, `PILOT_TOKENIZER_REVISION`, and
`PILOT_CONTAINER_DIGEST` (an immutable `sha256:` image digest).

The contract checks are:

```bash
bash -n scripts/runpod_job.sh
uv run pytest tests/test_container_contract.py -v
```

The failure path was exercised with a missing non-fixture provenance variable;
the process exited non-zero and created `FAILED_OR_INTERRUPTED`. The fixture
container ran with `--network none`, produced no listener, and emitted no
query text, passage text, credentials, or raw logs. The image has no `EXPOSE`
instruction or HTTP/server command.

## Runpod read-only checks and cost gate

The CLI used for the checks was `runpodctl 2.9.0-c094cac`. Authentication
succeeded with `runpodctl user`; account identifiers and credentials are not
persisted in this repository. The live GPU query was:

```bash
runpodctl gpu list --include-unavailable
```

Relevant catalog row at verification time:

```text
displayName: A40
gpuId: NVIDIA A40
memoryInGb: 48
securePricePerHr: 0.44
stockStatus: Medium
```

The cost gate is applied before pod creation. With a strict 15-minute
terminate-after cap, the maximum GPU charge projection is:

```text
0.25 hours × $0.44/hour = $0.11
```

This is below the `$12` ceiling. The actual Runpod smoke cost for this task is
`$0.00`: no pod was provisioned because the image remained local and no
authorized private registry publication or private artifact upload was in
scope. No model weights or benchmark queries were downloaded.

## Automatically terminating pod command

After an authorized private registry push, substitute the immutable private
image reference and run exactly one short smoke pod. Do not add ports:

```bash
PILOT_RUN_ID=task10-runpod-smoke
TERMINATE_AFTER=$(date -u -d '+15 minutes' '+%Y-%m-%dT%H:%M:%SZ')
runpodctl pod create \
  --name mast-retrieval-task10-smoke \
  --image 'REGISTRY/mast-retrieval-gpu@sha256:IMAGE_DIGEST' \
  --gpu-id 'NVIDIA A40' \
  --container-disk-in-gb 50 \
  --terminate-after "${TERMINATE_AFTER}" \
  --env '{"PILOT_CONFIG":"/opt/mast-retrieval/configs/pilot.toml","PILOT_STAGE":"fixture","PILOT_RUN_ID":"task10-runpod-smoke","RUN_ARTIFACT_DIR":"/opt/mast-retrieval/artifacts/private/runs/task10-runpod-smoke"}'
```

Record the returned pod ID and image digest before doing work. The command is
intentionally a batch pod with no service port. If a pod is created, copy the
private run directory back through the approved transfer/SSH path, verify the
manifest digest as shown above, and delete the pod immediately:

```bash
runpodctl pod get POD_ID
runpodctl ssh info POD_ID
# transfer only the private run-manifest/checksum and approved aggregate files
runpodctl pod delete POD_ID
```

`--terminate-after` is required even when manual deletion is planned. If the
real request fails, the manifest is missing, or the projected total rises
above `$12`, stop and delete the pod; do not launch parallel jobs.

## Framework ROCm note

The local host reported ROCm 1.21 and an AMD Radeon 8060S (`gfx1151`) through
`rocm-smi`/`rocminfo`. The packaged image is CUDA-only and the host has no CUDA
device, so no local GPU model smoke was attempted. This avoids silently
claiming CUDA compatibility or downloading an additional model. A real-model
batch remains a paid Runpod-only gate after the image is published to an
authorized private registry and the private inputs are staged.

## Teardown and evidence

If a pod was created, the only required teardown is:

```bash
runpodctl pod delete POD_ID
```

Then verify that `runpodctl pod list` no longer shows the ID and retain the
sanitized `run-manifest.json`, `VERIFIED.sha256`, image digest, live price,
projected cost, actual cost, and deletion timestamp in the task report. For
this verification, resources created: none; teardown required: none; actual
Runpod cost: `$0.00`.
