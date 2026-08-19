# MAST retrieval pilot — Task 11 execution

## Status: BLOCKED

The corrected run stopped at the paid cost gate before shard GPU work. Full
revision-pinned source acquisition, query-catalog validation, the exact frozen
split, and a 200-document performance sample completed. With 20 native, 20 MT,
and 1 oracle condition, the planned paid jobs are **$37.420758913120075 /
$46.858448641400095 / $58.65556080175012** lower/central/upper, while the
conservative post-probe remaining cap is **$11.7276774**. No shard, model, reranker,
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
| source tokens | 927,084 (p50 1,663 in the committed sampler) |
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

Because the historical probe executable was unavailable, round 3 ran one
fresh public A40 probe using token-count metadata only (100 rows from this
validated sample; no corpus/query/qrel plaintext transfer). The four-grid
embedding rates were 5,184–5,351 tokens/s at 4,096 dimensions and 19,311,414,272
CUDA peak bytes. The reranker measured 59.3939 pairs/s over 100 pairs with p50
input length 523 tokens and 2,956,346,880 CUDA peak bytes. Raw/sanitized result
hashes, executed-script hash, exact sanitized launch/transfer/execute/teardown
commands, and the measured runtime versions are retained in
[`task11-probe-audit.json`](manifests/task11-probe-audit.json). The pod-create
command used the public image tag, so the launch-bound OCI digest is unavailable;
the recorded digest is only a later registry lookup/injected metadata value and
does not prove the launch image. This cross-check does not replace the prior
200-document conservative rates used for cost arithmetic.

The historical raw probe reported source-token p50 1,681 while the committed
sampler reports 1,663. Both values are computed before chunking, so the 18-token
disagreement cannot be attributed to paragraph-aware chunking. It remains
unreconciled; the committed sampler is the planning input and both retained
values are disclosed in the audit manifest.

## Cost gate arithmetic

The content-addressed projection is in
[`task11-cost-projection.json`](manifests/task11-cost-projection.json). It
weights the committed sample grid token totals by the validated shard/full
document populations, uses the measured Qwen and reranker rates, counts all 20
native variants plus 20 MT and one oracle condition, and includes 100 documents × 2
passages per query. Translation is an explicit measured/proxy range; oracle
and BM25 paid GPU cost is zero. Unmeasured models use explicit throughput
proxies rather than fabricated measurements.

| planned paid stage | lower | central | upper |
| --- | ---: | ---: | ---: |
| Qwen four-grid shard sweep | $5.74 | $7.17 | $8.97 |
| three-model shard sweep | $8.75 | $10.93 | $13.67 |
| native + MT + oracle/BM25 controls | $0.02 | $0.11 | $0.22 |
| two rerankers × two finalists | $2.02 | $2.53 | $3.16 |
| two full-development finalists | $20.55 | $25.69 | $32.11 |
| one selected-system holdout pass | $0.34 | $0.42 | $0.53 |
| **planned jobs total** | **$37.420758913120075** | **$46.858448641400095** | **$58.65556080175012** |

Accounting includes Task 10's `$0.0198` smoke estimate, an invalid first
Task 11 range of `$0.01272–$0.11` (no confirmed invoice), the corrected
sample's observed provider bucket of `$0.0325226`, and round-3 probe arithmetic
cost `$0.07697777777777778` (conservative billing bound `$0.11`). The
post-probe remaining cap is therefore `$11.7277–$11.8580`, with `$11.8093`
central under actual probe arithmetic. A separately approved next-stage budget
should be capped at
`$10.00`, leaving exactly `$1.7276774` against the conservative remaining cap;
the Qwen shard-only estimate itself ranges `$5.74–$8.97`.

## Teardown and boundaries

Both round-3 A40 pod attempts had a 15-minute auto-termination guard; the
port-declaration attempt was deleted, the successful probe was explicitly
deleted, and `runpodctl pod list --all` returned `[]`. No credentials or private
plaintext were transferred to tracked artifacts. Completed stages are fixture
validation, full source validation/query metadata preparation, corrected split
freeze, the real performance probe, and the repaired structural replay. The
following remain unrun: shard screening, chunk selection, model sweep,
translation/BM25 comparisons, reranker finalists, full development
confirmation, and final holdout.

Those two paid probe attempts are the only round-3 paid activity. After the
cost gate blocked, no later shard or evaluation job was launched.

No relevance quality metrics or holdout-derived evidence exist. This is a
legitimate cost-gate block, not a quality result.
