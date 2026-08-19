# Runpod retrieval batch runbook

This runbook packages the staged retrieval pipeline as a one-shot, non-root
batch image. The image does not expose a port or start a service. It writes
metadata-only manifests and private run artifacts, then exits.

## Verified image

The base was selected from the live Runpod GPU catalog on 2026-08-15. The
captured smoke-time A40 row reported secure-cloud stock `Medium` at
`$0.44/hour` for 48 GB. Stock is a time-varying availability snapshot; the
recorded price is the value used for the cost gate.
The image uses the CUDA/PyTorch runtime below, pinned by its registry digest:

```text
docker.io/pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385
```

Build and inspect the local image:

```bash
podman build --tag mast-retrieval-gpu:task10-r1 \
  --file containers/Dockerfile.gpu .
podman image inspect mast-retrieval-gpu:task10-r1 \
  --format 'id={{.Id}} user={{.Config.User}} entrypoint={{json .Config.Entrypoint}}'
```

Verified local build ID:

```text
sha256:4407b26d8b92b99128d9f5dca21af31cd08ac72962ab23ed91c6c9e7fdece796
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
  mast-retrieval-gpu:task10-r1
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

The contract checks include successful wrapper execution, exact manifest
checksum verification, run-ID/path alignment, symlink and path-escape
rejection, stale-marker rejection, and clean retry semantics:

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

This is below the `$12` ceiling. The public-image acceptance smoke below used
only synthetic inputs and estimated `$0.0198` of GPU time. No private image was
published and no private benchmark artifact or credential was uploaded.

## Verified public-image acceptance smoke (2026-08-15)

The local image was not published. The corrected repeatable public PyTorch
procedure creates one pod with a 15-minute terminate deadline:

```bash
TERMINATE_AFTER=$(date -u -d '+15 minutes' '+%Y-%m-%dT%H:%M:%SZ')
runpodctl pod create \
  --name mast-task10-acceptance-r1 \
  --image 'runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404' \
  --gpu-id 'NVIDIA A40' \
  --container-disk-in-gb 40 \
  --ports '22/tcp' \
  --terminate-after "${TERMINATE_AFTER}" \
  --wait --wait-timeout 180s
```

The `22/tcp` mapping is management SSH only; no application port or service
was exposed. Declaring it at creation is required when using `--wait`.

The local project OCI image was not executed remotely: it was not published
to an authorized registry. The public smoke image below is a
separate tag-based image and is not evidence that the project OCI image runs
on Runpod.

The public smoke base is `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`.
The public smoke image is tag-based and unpinned; no registry digest was
captured, so this remote base-image smoke has a reproducibility limitation.

The one-time probe code and dependency setup were sent over the encrypted SSH
channel. The probe loaded and ran
`google-bert/bert-base-multilingual-cased` at revision
`3f076fdb1ab68d5b2880cb87a0886f315b8146f8`, using four synthetic multilingual
query/passage pairs. It returned a finite 4x4 score matrix on CUDA. Only the
metadata manifest and checksum were copied out:

```bash
ssh_info=$(runpodctl ssh info 1jro95yvl1nidt)
pod_ip=$(printf '%s' "$ssh_info" | jq -r .ip)
pod_port=$(printf '%s' "$ssh_info" | jq -r .port)
pod_key=$(printf '%s' "$ssh_info" | jq -r .ssh_key.path)
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -i "$pod_key" root@"$pod_ip" -p "$pod_port" \
  'python -m venv --system-site-packages /tmp/task10-venv-sys'
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -i "$pod_key" root@"$pod_ip" -p "$pod_port" \
  '/tmp/task10-venv-sys/bin/python -m pip install --no-cache-dir \
  "transformers==4.51.3" "numpy==2.2.6"'
smoke_copy=$(mktemp -d /tmp/task10-runpod-copy.XXXXXX)
scp -q -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -i "$pod_key" -P "$pod_port" \
  root@"$pod_ip":/tmp/task10-smoke/run-manifest.json \
  root@"$pod_ip":/tmp/task10-smoke/VERIFIED.sha256 "$smoke_copy"/
(cd "$smoke_copy" && sha256sum -c VERIFIED.sha256)
```

Verified copied metadata:

```text
schema: task10-acceptance-smoke-v1
model: google-bert/bert-base-multilingual-cased
revision: 3f076fdb1ab68d5b2880cb87a0886f315b8146f8
runtime: Python 3.12.3, Torch 2.9.1+cu128, CUDA 12.8, NVIDIA A40
batch: 4 queries, 4 passages, dimension 768, score shape [4, 4], finite=true
sha256: 3a4c597aef59d6d2109d321a6129232f9059cb5f7cdb3c9f169e48e2c4e07a43
```

The pod snapshot reported 162 seconds at `$0.44/hour`, an estimated GPU
charge of `$0.0198`. Teardown was explicit and verified:

```bash
runpodctl pod delete 1jro95yvl1nidt
runpodctl pod list  # []
```

## Planned private-image path — UNVERIFIED / NOT EXECUTED

After an authorized private registry push, substitute the immutable private
image reference and run one short smoke pod. This path was not executed:

```bash
PILOT_RUN_ID=task10-runpod-smoke
TERMINATE_AFTER=$(date -u -d '+15 minutes' '+%Y-%m-%dT%H:%M:%SZ')
runpodctl pod create \
  --name mast-retrieval-task10-smoke \
  --image 'REGISTRY/mast-retrieval-gpu@sha256:IMAGE_DIGEST' \
  --gpu-id 'NVIDIA A40' \
  --container-disk-in-gb 50 \
  --ports '22/tcp' \
  --terminate-after "${TERMINATE_AFTER}" \
  --wait --wait-timeout 180s \
  --env '{"PILOT_CONFIG":"/opt/mast-retrieval/configs/pilot.toml","PILOT_STAGE":"fixture","PILOT_RUN_ID":"task10-runpod-smoke","RUN_ARTIFACT_DIR":"/opt/mast-retrieval/artifacts/private/runs/task10-runpod-smoke"}'
```

Record the returned pod ID and image digest before doing work. Do not transfer
private benchmark inputs or credentials. If this path is later authorized,
copy only approved aggregate artifacts, verify the manifest digest, and delete
the pod immediately:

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
device, so no local GPU model smoke was attempted. The real-model acceptance
smoke was therefore run on the public CUDA image above, with synthetic inputs.

## Teardown and evidence

If a pod was created, the only required teardown is:

```bash
runpodctl pod delete POD_ID
```

Then verify that `runpodctl pod list` no longer shows the ID and retain the
sanitized `run-manifest.json`, `VERIFIED.sha256`, image digest, live price,
projected cost, estimated actual cost, and deletion timestamp in the task
report. For the verified acceptance smoke, one temporary pod was created and
deleted; no resources remain.
