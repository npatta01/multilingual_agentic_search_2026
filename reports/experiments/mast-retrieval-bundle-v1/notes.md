# Portable retrieval bundle v1

## Summary

Retain the seven-shard private bundle as the transport path for the canonical
research runner. A clean host-side round trip validated the exact remote bytes,
strict restore, and reconstructed full index without embedding inference or
provider calls. The corrected `v2` paid smoke then restored the same bundle on
a fresh Runpod A40 and completed one English raw-RAG query successfully.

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
- Local completion gate: 552 tests passed, one skipped;
  Ruff and mypy passed.
- Bundle construction used zero embedding-model loads and zero provider calls.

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

## Remote acceptance

The corrected `mast-research-runner-english-smoke-v2` task used the committed
source payload at `6f4fb49`, the digest-pinned CUDA image, and one on-demand
Runpod A40 in `EU-SE-1` at $0.49/hour. It finished with dstack status `done`,
runner exit status `0`, and `all_jobs_done` after 577.52 seconds.

The task downloaded and restored all seven bundle shards before retrieval. The
one English case performed one original-query search, read 47 distinct
documents, made one Sol provider call, returned two citations, reported no
unresolved needs, and was classified `supported`. Live web and parametric
knowledge remained disabled.

The answer call used 151,008 prompt tokens and 199 completion tokens, with
44.78 seconds of provider latency. Model cost was $0.3795085. GPU cost was
$0.0786, for a combined measured cost of $0.4581085. This cost split confirms
that the raw top-100 control's context, rather than GPU retrieval, dominates
the per-query cost.

The task uploaded 10 files (28,142 bytes) to its fresh private output prefix
and verified a clean worker-side download. A separate host-side download also
validated every `SHA256SUMS` entry. Runpod subsequently returned `not_found`
for pod `kdmv3podyaiv2e`, confirming provider teardown.

## Limitations

This is an infrastructure acceptance case, not an unbiased answer-quality
evaluation: `en-58` was used during development. The structured answer passed
the runner's evidence contract, but this experiment does not compare it with a
gold answer. Stage markers establish the order of download, restore, and run,
but the current workload log does not timestamp each individual stage.

Restore peaks near 12 GiB RSS on the host, so the 32 GiB worker memory floor
remains deliberate. The 151k-token raw-RAG prompt is valid control behavior but
is too expensive to treat as the desired agentic architecture.

## Decision

Retain the bundle implementation and private artifact. Remote acceptance is
complete: workload, private output round trip, checksums, cost accounting, and
provider teardown all passed. Keep this raw top-100 configuration as the
control; evaluate document-focused extraction separately because its main
opportunity is reducing the 151k-token answer context.

## Artifacts

Tracked sanitized evidence:

- `reports/experiments/mast-retrieval-bundle-v1/manifest.yaml`
- `reports/experiments/mast-retrieval-bundle-v1/notes.md`
- `configs/dstack/research-runner-english-smoke-v2.dstack.yml`

Ignored private artifacts:

- `artifacts/private/bundles/mast-full-index-v1/`
- `/tmp/mast-retrieval-bundle-v1-verify.anpuTJ/`
- `/tmp/mast-research-runner-english-smoke-v2-host-verify.upYDrd/`
- the private Hugging Face Bucket prefix recorded in the manifest
