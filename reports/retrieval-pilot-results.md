# MAST retrieval pilot — Task 11 execution

## Status: BLOCKED

The corrected run stopped at the paid cost gate before shard GPU work. Full
revision-pinned source acquisition, query-catalog validation, the exact frozen
split, and a 200-document performance sample completed. The planned paid jobs
are estimated at **$36.33 / $45.49 / $56.95** lower/central/upper, while the
conservative remaining cap is **$11.8377**. No shard, model, reranker,
full-development, or holdout GPU job was launched.

## Corrected source and split evidence

- `prepare-sources --config configs/pilot.toml` performed full downloads and
  row-level validation: 100,195 documents, 50 source qids, and five pinned
  source revisions. Source manifest SHA-256:
  `3f7db77dfe97c72830db6c331dd3a0f371fecc321e66901b0e0c5b817b8ef85c`.
- Query metadata came from the validated catalog. All 21 languages share the
  exact 50 source qids; the split schema/seed is `mast-2026-pilot-v1`.
- The frozen split is 30 development / 20 holdout. Development digest:
  `e665bd4831f37a2b17159f5ed59c82943d956e1b63c14757731f9249d51408de`.
  Holdout digest:
  `900e1554cca53a51f6b157c564f373a8dfab6c30a60dbec741b37202bfbfbb33`.
  Only counts and digests are tracked; holdout text and metrics were not read.
- The earlier `range(50)` result/manifests remain invalidated. Private source,
  query, qrel, and sample files remain ignored under `artifacts/private`.

## Verification and orchestration fixes

The round-2 code was repaired test-first. Non-fixture `run-stage` now requires
one content-addressed, checksum-valid workload with stage-specific metrics,
complete provenance, finite numeric fields, and positive measured work/GPU
cost. The performance command writes that workload format. The new
`execute_final_holdout` path acquires the exclusive lock immediately before
the producer callback, finalizes immutable metrics/results, and removes the
lock/partial workload on failure; a second invocation cannot read holdout.
Selection identity, full-development run identity, source/split/model/index,
candidate, and upstream IDs are bound into provenance. Synthetic contract
tests cover lock-before-reader, retry-after-failure, immutable finalization,
non-fixture workload evidence, and adversarial non-finite/provenance values.

The performance module derives strata from measured tokenizer lengths and
relevance labels, validates nonzero vector dimensions and exact returned
shapes, and converts Linux `ru_maxrss` KiB to bytes without a size heuristic.
Performance inputs now validate document IDs/text hashes against the full
private corpus and positive/distractor membership against development qrels.

## Representative sample and replay evidence

The sample contains 200 validated shard-0000 documents: 100 qrel positives and
100 distractors, balanced across short, median, long, and extreme measured
length strata. The sanitized manifest is
[`task11-performance-sample.json`](manifests/task11-performance-sample.json).

| measurement | committed sampler / measured probe |
| --- | ---: |
| source tokens | 927,084 (p50 1,663 committed; raw probe p50 1,681) |
| committed embedded tokens, 512/64 | 1,069,868 |
| committed embedded tokens, 1024/128 | 1,054,828 |
| committed embedded tokens, 2048/256 | 1,039,724 |
| committed embedded tokens, 4096/512 | 1,017,708 |
| raw probe grid passages | 2,144 / 1,113 / 611 / 372 |
| Qwen3-Embedding-8B throughput | 5,099.693 tokens/s; 4,096 dimensions |
| Qwen3-Reranker-0.6B | 174 realistic pairs; 47.556 pairs/s |
| CUDA peak allocation | 15.10 GiB embedding; 4.28 GiB reranking |
| measured workload wall time | 247.2405 s |

The raw A40 probe used the public pinned runtime and management SSH only.
Runtime, model revisions, dtype, batch size, pooling, CUDA peaks, script hash,
lock hash, raw manifest hash, and integrity hash are in the sanitized manifest.
The repaired CLI/stage path was then replayed against the validated sample with
deterministic contract adapters. Its workload, metrics, stage record, and run
manifest hashes are retained in
[`task11-performance-replay.json`](manifests/task11-performance-replay.json);
that replay is orchestration evidence, not model-throughput evidence.

## Cost gate arithmetic

The content-addressed projection is in
[`task11-cost-projection.json`](manifests/task11-cost-projection.json). It
weights the committed sample grid token totals by the validated shard/full
document populations, uses the measured Qwen and reranker rates, counts all 20
native variants plus MT and oracle conditions, and includes 100 documents × 2
passages per query. Translation is an explicit measured/proxy range; oracle
and BM25 paid GPU cost is zero. Unmeasured models use explicit throughput
proxies rather than fabricated measurements.

| planned paid stage | lower | central | upper |
| --- | ---: | ---: | ---: |
| Qwen four-grid shard sweep | $5.74 | $7.17 | $8.97 |
| three-model shard sweep | $8.75 | $10.93 | $13.67 |
| native + MT + oracle/BM25 controls | $0.02 | $0.11 | $0.22 |
| two rerankers × two finalists | $1.09 | $1.36 | $1.70 |
| two full-development finalists | $20.55 | $25.69 | $32.11 |
| one selected-system holdout pass | $0.18 | $0.23 | $0.28 |
| **planned jobs total** | **$36.33** | **$45.49** | **$56.95** |

Accounting includes Task 10's `$0.0198` smoke estimate, an invalid first
Task 11 range of `$0.01272–$0.11` (no confirmed invoice), and the corrected
sample's observed provider bucket of `$0.0325226` (arithmetic workload cost
`$0.0302183`). The remaining cap is therefore `$11.8377–$11.9350`, with
`$11.8863` central. A separately approved next-stage budget should be capped at
`$10.00` to preserve margin; the Qwen shard-only estimate itself ranges
`$5.74–$8.97`. No new paid job was started under this report.

## Teardown and boundaries

The prior A40 pod had a 15-minute auto-termination guard, was explicitly
deleted, and `runpodctl pod list` returned `[]`. No credentials or private
plaintext were transferred to tracked artifacts. Completed stages are fixture
validation, full source validation/query metadata preparation, corrected split
freeze, the real performance probe, and the repaired structural replay. The
following remain unrun: shard screening, chunk selection, model sweep,
translation/BM25 comparisons, reranker finalists, full development
confirmation, and final holdout.

No relevance quality metrics or holdout-derived evidence exist. This is a
legitimate cost-gate block, not a quality result.
