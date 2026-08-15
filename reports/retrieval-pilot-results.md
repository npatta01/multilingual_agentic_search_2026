# MAST retrieval pilot — Task 11 execution

## Status: BLOCKED

The corrected run stopped at the paid cost gate. Full revision-pinned source
acquisition and query preparation succeeded, and a real 200-document sample
was measured on an auto-terminating public A40. The measured projection for
the complete staged plan is **$43.2111**, while the remaining cap is at most
**$11.87**. No shard, model, reranker, full-development, or holdout GPU job
was launched.

## Corrected source and split evidence

- `prepare-sources --config configs/pilot.toml` performed full downloads and
  validation: 100,195 documents, 50 source qids, and five pinned source
  revisions. The source manifest SHA-256 is
  `3f7db77dfe97c72830db6c331dd3a0f371fecc321e66901b0e0c5b817b8ef85c`.
- `prepare-queries --metadata-only` built metadata from the validated catalog
  without decrypting or writing query text. All 21 language catalogs contain
  the same 50 source qids. The exact seed is `mast-2026-pilot-v1`.
- The frozen split is 30 development / 20 holdout. Development digest:
  `e665bd4831f37a2b17159f5ed59c82943d956e1b63c14757731f9249d51408de`.
  Holdout digest:
  `900e1554cca53a51f6b1576c564f373a8dfab6c30a60dbec741b37202bfbfbb33`.
  Only counts and digests are tracked; holdout text and metrics were not read.
- The old tracked result/manifests that represented `range(50)` as a
  benchmark split were replaced. Private source, query, qrel, and sample
  files remain ignored under `artifacts/private`.

## Verification and implementation fixes

The local gate passed:

```text
uv run ruff check .  -> All checks passed!
uv run mypy src      -> Success: no issues found in 22 source files
uv run pytest -q     -> 156 passed
```

The performance path and stage runner were repaired test-first. Non-fixture
`run-stage` now requires a completed workload, a positive measured work/GPU
cost record, and a checksum-valid metrics artifact. The performance command
writes a private content-addressed workload record. The performance module
derives length strata from measured tokenizer lengths and relevance labels,
validates nonzero declared dimensions and exact returned vector shapes, and
does not accept an untrusted `sample_label`. Metadata-safe adversarial tests
cover missing/unknown labels and wrong vector shapes. Holdout remains
fail-closed; no final-holdout workload can pass without the lock/selection
path immediately adjacent to the one-shot operation.

## Representative actual sample

The sample contains 200 validated shard-0000 documents: 100 qrel positives
and 100 distractors, balanced across short, median, long, and extreme measured
token strata. Its private input SHA-256 is
`d0c9dcf46d60cad0fc41429304ebd303694e77435cfc7fbee82a1c9cb7f76b5c`.
Sanitized measurements are in
`reports/manifests/task11-performance-sample.json`.

| measurement | result |
| --- | ---: |
| source tokens | 927,084 (p50 1,681; p95 17,939.45; max 92,861) |
| 512/64 passages; embedded tokens | 2,144; 1,051,500 |
| 1024/128 passages; embedded tokens | 1,113; 1,043,948 |
| 2048/256 passages; embedded tokens | 611; 1,032,300 |
| 4096/512 passages; embedded tokens | 372; 1,015,148 |
| Qwen3-Embedding-8B throughput | 5,099.693 tokens/s; 4,096 dimensions |
| Qwen3-Reranker-0.6B | 174 realistic pairs; 47.556 pairs/s |
| CUDA peak allocation | 15.10 GiB embedding; 4.28 GiB reranking |
| measured workload wall time | 247.2405 s |

The remote runtime used the public image tag
`runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`. A public registry lookup
after teardown resolved that tag to OCI digest
`sha256:60baa36d3fb6b98fd4f4ece6b96776c83c01a8b7c540e54460ab4d496816141f`;
the digest was not captured inside the ephemeral pod, so the tag-to-digest
association is recorded as post-run provenance rather than asserted as an
in-pod capture.
It used an A40, Python 3.12.3, Torch 2.9.1+cu128, CUDA 12.8,
Transformers 4.51.3, float16, batch size 8, model-card last-token pooling
and normalization for embedding. The measured script SHA-256 and lockfile
SHA-256 are recorded in the manifest. No service port beyond management SSH
was exposed.

## Cost gate arithmetic

The projection is content-addressed in
`reports/manifests/task11-cost-projection.json`. It scales each grid's
measured embedded tokens by the exact validated shard/full-corpus document
counts and divides by the measured 5,099.693 tokens/s, then multiplies GPU
hours by $0.44. It uses the measured 47.556 pairs/s for reranking. The
unmeasured models use that measured rate only as an explicit proxy; this is
already sufficient to stop safely.

| planned paid stage | projected USD |
| --- | ---: |
| Qwen four-grid shard sweep | 7.1063 |
| three remaining embedding models × two selected grids | 10.7829 |
| translation/BM25 controls (no paid GPU launched) | 0.0000 |
| two rerankers × two finalists on shard development | 0.0617 |
| two finalists on full development corpus | 25.2500 |
| one holdout reranking pass (index reused) | 0.0103 |
| total arithmetic projection | **43.2111** |

Even the known subset consisting of the four-grid shard sweep plus one
full-corpus Qwen finalist is $19.7313, above the $11.87 cap before any
unmeasured model work. The minimal recommended next-stage budget is $7.11
for the shard chunk sweep alone, followed by a new gate.

The actual Task 11 sample workload cost computed from 247.2405 seconds at
$0.44/hour is $0.0302183. The observed same-day provider billing bucket was
266,094 ms, or $0.0325226 at the same rate; Task 10's prior smoke estimate was
$0.0198. The provider bucket is retained as an audit value, not substituted
for the arithmetic projection.

## Teardown and boundaries

Pod `ags4hvgils04z6` had an automatic 15-minute termination guard, was
explicitly deleted after the manifest was copied and checksum-verified, and
`runpodctl pod list` returned `[]`. No credentials or private plaintext were
transferred to tracked artifacts. Completed stages are fixture validation,
full source validation/query metadata preparation, corrected split freeze,
and the representative performance sample. The following remain unrun:
shard screening, chunk selection, model sweep, translation/BM25 comparisons,
reranker finalists, full development confirmation, and final holdout.

No relevance quality metrics or holdout-derived evidence exist. This is a
legitimate cost-gate block, not a quality result.
