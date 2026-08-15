# Task 10 report — reproducible GPU batch packaging

## Status

`DONE_WITH_CONCERNS`

The local image and fixture contract are complete. A paid Runpod smoke was not
provisioned because the image is local-only and publishing it to a private
registry or uploading private benchmark artifacts was outside the authorized
scope. No Runpod resources were created and no model weights or benchmark
queries were downloaded.

## Changes

- `containers/Dockerfile.gpu`: immutable PyTorch CUDA 12.8 base digest,
  managed Python 3.12.11, frozen no-dev dependency layers, build manifest,
  lockfile checksum, and numeric non-root user.
- `scripts/runpod_job.sh`: strict one-shot stage wrapper with explicit config,
  stage, run ID, artifact path, immutable runtime provenance for non-fixture
  stages, termination/failure marker, and final manifest checksum.
- `tests/test_container_contract.py`: RED/GREEN image and wrapper contract
  checks, including non-root/pinned base/order, no listener, explicit inputs,
  checksum, and failure marker behavior.
- `docs/runbooks/runpod-retrieval.md`: verified build/run commands, live price,
  cost gate, planned auto-termination command, transfer/checksum procedure,
  teardown, and Framework ROCm limitation.
- `src/mast_retrieval/cli.py`: minimal `run-stage --run-id` compatibility
  option. The content-addressed manifest ID remains authoritative; the
  explicit ID only names its private run directory.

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

## Image evidence

```text
base: docker.io/pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
base digest: sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385
local image ID: sha256:0de3fbadee6a340572bb9a58eff327b0592eaaa48683dcf798d8bb05b40b5f23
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
- `runpodctl gpu list --include-unavailable`: secure A40, 48 GB, medium stock,
  `$0.44/hour`.
- Cost projection with the required 15-minute terminate-after cap: `0.25 ×
  $0.44 = $0.11`, below the `$12` ceiling.
- Actual Runpod smoke cost: `$0.00`.
- Resources created: none. Teardown required: none.

The planned command is documented with `--terminate-after`, no service ports,
manifest transfer/checksum verification, and `runpodctl pod delete POD_ID`.
The Framework host exposes ROCm 1.21 and AMD gfx1151/Radeon 8060S, which is
not CUDA-compatible with this image; no local model smoke was attempted.
