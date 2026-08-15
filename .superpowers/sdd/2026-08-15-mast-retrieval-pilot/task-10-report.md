# Task 10 report — reproducible GPU batch packaging

## Status

`DONE_WITH_LIMITATION`

Local exact project-image packaging and the hardened wrapper contract are
verified. The exact project image remote run is **NOT EXECUTED** because
publishing it to an authorized registry was not in scope. A separate public
tag-based PyTorch image completed the pinned-model/runtime acceptance smoke;
that public-base probe did not verify the project OCI image. The only Runpod
resource was one automatically terminating A40 smoke pod; it was deleted
explicitly and the final pod list was empty.

## Changes

- `containers/Dockerfile.gpu`: immutable PyTorch CUDA 12.8 base digest,
  managed Python 3.12.11, frozen no-dev dependency layers, build manifest,
  lockfile checksum, and numeric non-root user.
- `scripts/runpod_job.sh`: strict one-shot stage wrapper with exact configured
  private-root/run-ID resolution, symlink/path-escape rejection, exclusive
  run-directory creation, stale-marker rejection, and final manifest checksum.
- `tests/test_container_contract.py`: RED/GREEN executable wrapper contract
  checks, including success, checksum exactness, run-ID/path alignment,
  symlink/path escape rejection, stale-marker behavior, retry semantics,
  non-root/pinned base/order, and no listener.
- `docs/runbooks/runpod-retrieval.md`: verified build/run commands, live price,
  cost gate, exact public smoke commands and transfer/checksum procedure,
  explicitly labeled unverified private-image path, teardown, and Framework
  ROCm limitation.
- `src/mast_retrieval/cli.py`: shared path-safe run-ID validation and exact
  symlink-free `--artifact-dir` enforcement for the wrapper. The
  content-addressed manifest ID remains authoritative; the explicit ID only
  names its private run directory.

Evidence boundary:

```text
local exact packaged project OCI image + wrapper: VERIFIED
exact project image remote run: NOT EXECUTED
public-base pinned-model/runtime probe: VERIFIED, but did not verify the project OCI image
```

## TDD and verification evidence

RED:

```text
uv run pytest tests/test_container_contract.py -v
3 failed: required container assets were absent
```

GREEN and static checks:

```text
uv run pytest tests/test_container_contract.py -v  -> 4 passed
uv run pytest -q                                  -> 141 passed
uv run ruff check .                               -> All checks passed!
uv run mypy src                                   -> Success: no issues found in 21 source files
bash -n scripts/runpod_job.sh                    -> passed
```

The wrapper fixture completed in the local environment and inside the final
image with `--network none`. The final copied artifact had matching checksums:

```text
recorded=4138ce40be64a6fc042b75252d357ae6e739317113ddfb85123811ee31760f58
actual=  4138ce40be64a6fc042b75252d357ae6e739317113ddfb85123811ee31760f58
```

The sanitized artifact scan found no credentials, query/passage plaintext,
raw logs, or listener markers. Missing non-fixture provenance was also
exercised; it exited non-zero and created `FAILED_OR_INTERRUPTED`.

### Round-1/5 hardening TDD

RED was captured before the production changes:

```text
uv run pytest tests/test_container_contract.py -v
5 new executable behavior tests failed: mismatch, symlink/path escape,
stale-marker, and retry invariants were not enforced by the old wrapper.
```

GREEN after the CLI/wrapper changes:

```text
uv run pytest tests/test_container_contract.py -v  -> 10 passed
uv run pytest -q                                  -> 147 passed
uv run ruff check src/mast_retrieval/cli.py tests/test_container_contract.py
                                                   -> All checks passed!
uv run ruff format --check src/mast_retrieval/cli.py tests/test_container_contract.py
                                                   -> 2 files already formatted
uv run mypy src                                   -> Success: no issues found in 21 source files
bash -n scripts/runpod_job.sh                    -> passed
git diff --check                                  -> passed
```

The rebuilt local image (`mast-retrieval-gpu:task10-r1`) completed its fixture
under `podman run --rm --network none`; image ID:
`sha256:4407b26d8b92b99128d9f5dca21af31cd08ac72962ab23ed91c6c9e7fdece796`.

### Round-2/5 documentation-procedure TDD

RED before the documentation correction:

```text
uv run pytest tests/test_container_contract.py -v
2 failed: the smoke create command omitted --ports '22/tcp', and the evidence
record lacked explicit public-base/project-image separation and tag pinning
limitation labels.
```

GREEN after the correction:

```text
uv run pytest tests/test_container_contract.py -v  -> 12 passed
```

## Image evidence

```text
base: docker.io/pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
base digest: sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385
local image ID: sha256:4407b26d8b92b99128d9f5dca21af31cd08ac72962ab23ed91c6c9e7fdece796
container user: uid=1000(npatta01), gid=0(root) (non-root)
Python: 3.12.11
uv: 0.8.17
uv.lock sha256: 2cfed012812f5726d788dca513aff3a181ca944c1f3f65c91352d93668e2c751
```

The Dockerfile has no `EXPOSE` instruction and the entrypoint starts only the
finite `mast-retrieval run-stage` command. Runtime `UV_NO_DEV=1` and
`UV_NO_SYNC=1` prevent dev dependency resolution or package-index access in a
batch container.

## Runpod checks, cost, and teardown

- `runpodctl version`: `2.9.0-c094cac`.
- `runpodctl user`: authenticated successfully; account identifiers were not
  written to the repository.
- `runpodctl gpu list --include-unavailable`: captured smoke-time secure A40,
  48 GB, `Medium` stock, `$0.44/hour`. Stock is a time-varying snapshot.
- Cost projection with the required 15-minute terminate-after cap: `0.25 ×
  $0.44 = $0.11`, below the `$12` ceiling.
- Public smoke image: `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` (tag-based,
  unpinned; no registry digest captured).
- Pod GPU: NVIDIA A40, 46,068 MiB reported by `nvidia-smi`; Torch 2.9.1+cu128;
  CUDA 12.8 available.
- Actual measured runtime: 162 seconds (`0.045` hours) at the catalog rate;
  estimated GPU charge: `$0.0198`.
- Resources created: one pod (`1jro95yv…`, full ID retained only in command
  logs); explicit delete succeeded and `runpodctl pod list` returned `[]`.

The corrected repeatable public pod command includes the required terminate
guard and management SSH mapping at creation:

```text
runpodctl pod create --name mast-task10-acceptance-r1 \
  --image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404 \
  --gpu-id 'NVIDIA A40' --container-disk-in-gb 40 \
  --ports '22/tcp' \
  --terminate-after '<UTC + 15 minutes>' --wait --wait-timeout 180s
runpodctl pod delete 1jro95yvl1nidt
runpodctl pod list  # []
```

The only published port was management SSH `22/tcp`; no application/service
port was exposed. The one-time probe script was sent over SSH, and only the
synthetic metadata manifest plus `VERIFIED.sha256` returned over SCP. The
public-base probe did not verify the project OCI image; its tag-based base also
leaves a reproducibility limitation because no digest was captured.

The smoke model was the public pinned
`google-bert/bert-base-multilingual-cased` revision
`3f076fdb1ab68d5b2880cb87a0886f315b8146f8`. Four synthetic multilingual
query/passage pairs produced a finite `[4, 4]` score matrix with 768-wide
embeddings. The copied manifest checksum was
`3a4c597aef59d6d2109d321a6129232f9059cb5f7cdb3c9f169e48e2c4e07a43` and
verified outside the pod with `sha256sum -c`.

The Framework host exposes ROCm 1.21 and AMD gfx1151/Radeon 8060S, which is
not CUDA-compatible with this image; no local model smoke was attempted.
