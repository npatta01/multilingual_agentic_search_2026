# Portable Retrieval Bundle Design

Date: 2026-09-09
Status: proposed

## Purpose

Make the canonical research runner portable across Runpod, dstack, and local
machines without repeating the current slow restore of 1,930 individual cache
objects on every ephemeral worker.

The existing embedding cache remains the authoritative reusable computation
cache. This design adds a private, immutable transport bundle containing the
already validated passages and reconstructed embedding outputs needed by the
seven-shard full-corpus index.

## Evidence and decision

The latest A40 smoke reached the artifact-restore phase but exceeded its
45-minute limit before retrieval. The seven configured embedding-cache prefixes
contain 1,930 objects totaling 7,998,753,561 bytes (7.45 GiB). The current
wrapper restores the seven shards serially, and each shard restore fetches and
validates its cache objects one at a time.

This is a transport bottleneck, not evidence that embedding inference,
retrieval, reranking, or answer generation is slow. Increasing the GPU timeout
would pay for repeated remote-object overhead on every fresh worker.

The chosen fix is seven deterministic shard archives plus one top-level
manifest in the existing private Hugging Face Bucket. One archive per shard is
preferred to a single archive because it permits parallel transfer, independent
retry, and bounded local staging. The archives are uncompressed because the
dominant float32 NumPy arrays are not expected to compress enough to justify
extra build and restore CPU time.

## Non-goals

- Change dense retrieval, reranking, candidate depths, prompts, or model roles.
- Add BM25, live-web retrieval, parametric knowledge, or multilingual behavior.
- Replace the cache-aside L1/private-HF L2 store used for reusable computation.
- Put passages, embeddings, queries, answers, traces, or credentials in Git.
- Depend on a Runpod network volume or another provider-specific filesystem.
- Publish the private bucket or expose an inference service.

## Bundle format

The remote layout is an immutable versioned prefix such as:

```text
hf://buckets/<private-bucket>/artifacts/retrieval-bundles/<bundle-id>/
├── bundle-manifest.json
├── shard-0000.tar
├── shard-0001.tar
├── shard-0002.tar
├── shard-0003.tar
├── shard-0004.tar
├── shard-0005.tar
└── shard-0006.tar
```

`<bundle-id>` is derived from the bundle schema and the SHA-256 digest of the
validated full-index inputs, including corpus, passage, embedding-model,
tokenizer, preprocessing, and source revisions. A builder refuses to overwrite
a non-empty prefix.

Each shard archive contains only safe relative paths beneath one shard root:

```text
shard-0000/
├── passages/
│   ├── passages.parquet
│   └── passage-manifest.json
└── embeddings/
    ├── embedding-manifest.json
    ├── batch-000000.npy
    └── ...
```

The exact passage filenames come from the validated index input rather than
being assumed by the archive code. The reconstructed embedding layout remains
the existing canonical layout consumed by `read_embedding_manifest` and
`iter_embedding_batches`.

The top-level manifest is a typed `mast-retrieval-bundle-v1` object containing:

- the bundle ID and schema;
- the source `index-inputs.json` SHA-256 digest;
- pinned corpus, model, tokenizer, preprocessing, and code identities;
- exactly seven shard records;
- each archive's filename, byte size, SHA-256 digest, and member count; and
- every member's safe relative path, byte size, and SHA-256 digest.

It contains no plaintext query, answer, provider response, credential, or
authorization material.

## Build flow

The supported Python implementation lives under
`mast_retrieval.research.bundle`; experiment and dstack scripts remain thin
transport adapters.

The installed CLI gains:

```bash
mast-retrieval research bundle-build \
  --index-inputs artifacts/private/research-input/index-inputs.json \
  --staging-dir artifacts/private/bundles/mast-full-index-v1
```

For every shard, the builder:

1. Loads the configured passage artifact and validates its passage manifest.
2. Restores the canonical embedding output from the existing cache without
   loading an embedding model or treating a cache miss as permission to infer.
3. Validates embedding identity, layout, row count, checksums, finite values,
   normalization, and passage alignment through the existing full-index
   validators.
4. Writes a deterministic uncompressed tar using sorted member names and fixed
   metadata (mtime, uid, gid, uname, gname, and file modes).
5. Computes the archive and per-member SHA-256 digests.
6. Atomically writes the top-level manifest only after all seven shards pass.

The builder is cache-only and fail-closed: one missing, malformed, partial, or
identity-mismatched object aborts the build without loading a model or
publishing a complete manifest.

The private bundle is uploaded with the maintained Hugging Face CLI bulk-sync
path. Upload is a separate explicit transport step so local validation can
finish before external writes. The configured remote prefix must be private and
empty.

## Restore flow

The installed CLI also gains:

```bash
mast-retrieval research bundle-restore \
  --bundle-dir /tmp/mast-full-index-v1 \
  --index-inputs artifacts/private/research-input/index-inputs.json
```

The dstack job first uses Hugging Face CLI bulk sync to download the manifest
and seven large archives. The restore command then:

1. Validates the top-level schema and bundle identity against the configured
   index inputs.
2. Validates each archive's filename, size, and SHA-256 digest before opening
   it.
3. Rejects absolute paths, parent traversal, links, devices, duplicate member
   names, unexpected members, and size/digest mismatches.
4. Extracts each shard into a fresh staging directory on the same filesystem.
5. Validates every member and then runs the existing passage, embedding, and
   full-index validators over the restored canonical outputs.
6. Atomically promotes complete shard directories to their configured local
   destinations.

An existing validated destination is reusable. An existing incomplete or
identity-mismatched destination is rejected rather than overwritten. Restore
requires no GPU model load and, after the bulk download, no Hugging Face or
provider call.

The research runner itself continues to read the same `index-inputs.json` and
canonical passage/embedding paths. It does not know whether those files were
created by inference, cache restoration, or bundle restoration.

## Privacy and portability

The bundle contains corpus-derived passages and embeddings and therefore stays
under the ignored private-artifact roots and a private Hugging Face Bucket.
Only sanitized manifests or aggregate timings may be committed. The bundle
must never include decrypted queries, generated answers, traces, provider
responses, or credentials.

The archive format, manifest, and restore code are platform-neutral. A local
machine, Runpod worker, or dstack backend can use the same downloaded files.
GPU-vendor-specific images remain an independent runtime choice.

## Failure and resumability

- An interrupted build leaves no complete top-level manifest.
- An interrupted upload can be resumed by the Hugging Face CLI, but consumers
  trust only an uploaded manifest whose declared archives all validate.
- An interrupted download is resumed by the Hugging Face CLI.
- An interrupted extraction leaves only a staging directory; it never promotes
  a partial shard.
- Safe stage markers may be synced for diagnosis, but they contain no query or
  answer content.
- Remote prefixes are write-once. A different bundle identity uses a different
  prefix rather than mutating an existing bundle.

## Verification and rollout

Implementation proceeds from the cheapest checks to paid execution:

1. Unit tests build and restore a small multi-shard fixture and prove byte-for-
   byte deterministic archives.
2. Negative tests reject traversal, links, duplicate members, modified
   archives, modified members, incomplete manifests, identity mismatches, and
   unsafe existing destinations.
3. A local integration test restores a fixture and proves the existing
   `FullCorpusRawRetriever` consumes it unchanged.
4. The one-time real bundle build reports zero embedding-model loads and zero
   provider calls, then uploads only after all local checks pass.
5. A clean credentialed download verifies every remote archive SHA-256 digest.
6. A credential-free replay from the downloaded bundle proves the restore and
   retrieval path needs no further remote access.
7. Before another paid GPU run, dstack preview records the image, GPU choice,
   expected calls, cache behavior, maximum duration, and artifact destination.
8. One English query runs end to end before the full English batch.

Success means bundle transfer plus validation completes comfortably inside the
45-minute smoke window and the research runner reaches retrieval without
changing candidate/evidence hashes. If transfer remains dominant, measure bulk
download throughput before considering a longer timeout or a provider-specific
volume.

## Retain or reject

Retain the bundle layer only if it preserves validated full-index identity and
materially reduces fresh-worker preparation time. Reject it if archive build or
restore changes candidate/evidence hashes, weakens validation, or does not
outperform direct cache restoration enough to justify the extra private
artifact.
