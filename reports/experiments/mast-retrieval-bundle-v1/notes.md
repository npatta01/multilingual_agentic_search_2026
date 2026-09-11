# Portable retrieval bundle v1

## Summary

Retain the seven-shard private bundle as the transport path for the canonical
research runner. A clean host-side round trip validated the exact remote bytes,
strict restore, and reconstructed full index without embedding inference or
provider calls. The paid one-query GPU smoke using the bundle path remains the
final acceptance gate.

## Method

The existing canonical passage shards and complete embedding cache were bulk
mirrored locally. The cache-only builder emitted one deterministic,
uncompressed tar per corpus shard plus a typed manifest. Those eight objects
were uploaded to an initially empty immutable prefix in the private Hugging
Face Bucket.

Acceptance then used a fresh directory to:

1. list the remote prefix and require exactly the manifest plus seven archives;
2. download every object from the private bucket;
3. compare every archive SHA-256 with the downloaded manifest;
4. remove Hugging Face and model-provider credentials from the restore process;
5. restore to canonical relative paths through the package CLI; and
6. rebuild and validate the full-index manifest from the restored files.

The bundle changes transport only. Dense retrieval, candidate depths,
Qwen3 reranking, prompts, answer models, and language behavior are unchanged.

## Results

- Bundle identity: `mast-full-index-52b3097503666a2901de`.
- Contents: seven archives and one manifest; 9,860,536,320 archive bytes.
- Restored index: seven shards, 100,195 documents, 488,083 passages,
  4,096-dimensional `float32` embeddings.
- Offline bundle build: 48.51 seconds; peak RSS 9,762,260 KiB.
- Cold private-bucket download: 730.77 seconds; peak RSS 3,133,696 KiB.
- Credential-free restore: 64.20 seconds; peak RSS 12,185,376 KiB.
- Archive verification: 7/7 SHA-256 checks passed.
- Local code gate before the real bundle build: 550 tests passed, one skipped;
  Ruff and mypy passed.
- Embedding model loads: zero. Provider/model calls: zero. Paid GPU cost: $0.

The first upload attempt reached the remote commit phase but failed after
2,310.29 seconds because of a transient Xet CAS connection error. The immutable
prefix remained empty. A retry reused cached chunks and committed successfully
in 2,327.78 seconds; the final prefix contains exactly eight objects.

## Excluded pre-bundle run

A dstack run with the same smoke name was submitted at
`2026-09-09T21:04:26Z`, before the first bundle implementation commit. The
source revision active at submission was `bdf6d2d`, whose wrapper still
downloaded each passage shard and invoked `mast-retrieval embed` serially. It
used an on-demand Runpod A40 at $0.49/hour, reached `max_duration_exceeded`, and
cost $0.419.

This run is not evidence about the bundle path and its cost is excluded from
the bundle experiment's `$0` compute total. Normal dstack logs contain only the
static preflight output. The five files currently under the reused private
output prefix were uploaded on September 8 and are stale, so they cannot be
used to identify the September 9 run's final internal stage.

## dstack preview

The preview was inspected and declined without launching a worker. It found
eight Runpod offers. The lowest offers were an A40 at $0.49/hour and an A6000
at $0.53/hour; the highest matching offer shown was $0.84/hour. With the
45-minute duration cap, the current maximum is $0.63. The configuration's
independent hard ceiling is $1/hour, or $0.75 for the full duration.

The proposed smoke uses one English query, the digest-pinned CUDA image, the
private bundle, no live web or parametric knowledge, no embedding inference,
and no more than two provider calls.

## Limitations

The host-side test validates private storage transport and index integrity, not
CUDA model execution inside the dstack worker. Restore currently peaks near
12 GiB RSS, so the 32 GiB worker memory floor is deliberate. The measured cold
download is host/network-specific and should be compared with the paid worker's
stage timings before changing the 45-minute cap.

## Decision

Retain the bundle implementation and private artifact. Submit the bounded paid
smoke only after explicit confirmation; then require workload success, verified
private output upload/download, recorded provider-call count and cost, and
provider teardown before declaring remote acceptance complete.

## Artifacts

Tracked sanitized evidence:

- `reports/experiments/mast-retrieval-bundle-v1/manifest.yaml`
- `reports/experiments/mast-retrieval-bundle-v1/notes.md`
- `configs/dstack/research-runner-english-smoke-v1.dstack.yml`

Ignored private artifacts:

- `artifacts/private/bundles/mast-full-index-v1/`
- `/tmp/mast-retrieval-bundle-v1-verify.anpuTJ/`
- the private Hugging Face Bucket prefix recorded in the manifest
