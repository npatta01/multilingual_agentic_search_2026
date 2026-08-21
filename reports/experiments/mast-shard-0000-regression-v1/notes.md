# Shard-0000 retrieval regression v1

## Summary

All three hard gates in issue #8 passed. The canonical shard-0000 Qwen
embeddings restored from the private Hugging Face cache with zero additional
embedding inference, the retained 630-row retrieval evaluation remained within
the predeclared regression tolerance, and a seven-manifest streaming smoke
reproduced the single-manifest result after global deduplication.

This result validates the storage and exact-search path before full-corpus
embedding. It does not estimate full-corpus retrieval quality and does not
compare original queries with planned queries.

## Method

The run reconstructed the pinned 2,048-token passages with 256-token overlap
for corpus shard `0000`, then restored the 4,096-dimensional float32 Qwen
vectors from cache identity
`e90a0157d126747164403812449ed476a8534baa7868d4bd36c057af811c235e`.
The embed command was required to report `cache=hit` before the regression
runner started.

Gate A validated 14,314 documents, 63,228 passages, manifest identity, vector
shape and ordering, checksums, unit normalization, and result-to-passage
mapping. Gate B replayed 600 native-language and 30 English diagnostic rows,
ranking 200 unique documents before applying the retained top-100 candidate
boundary with at most two passages per document. Gate C addressed the same
manifest seven times, streamed every vector batch, merged globally, and
deduplicated repeated passage and document identities.

The successful run used a digest-pinned Runpod PyTorch image on one NVIDIA
A40. The private result was downloaded independently after the run and both
checksum manifests passed.

## Results

- Gate A: passed; remote cache restoration and passage mapping were verified.
- Gate B: passed; mean top-10 document overlap was `0.997619`, above the
  predeclared `0.95` requirement.
- Fifteen rows fell below 95% individually. Each changed exactly one boundary
  document, and all were investigated against the identities of the entering
  and leaving documents. Entering documents were previously rank 11 or 12,
  leaving documents became rank 11, and the maximum actual cross-document
  score margin was `0.0002673`, below the frozen `0.001` near-tie limit.
- Shared-document passage-ID Jaccard was `0.998025`; query hashes and metadata
  matched, and retained passage counts matched for every shared document.
- Maximum absolute headline-metric delta was `0.0003905`, below the `0.005`
  tolerance.
- Evidence nDCG@10 was `0.311936`; evidence Recall@100 was `0.650824`.
- Gold nDCG@10 was `0.274625`; gold Recall@100 was `0.752845`.
- Gate C: passed; the seven-manifest result equaled the single-manifest result
  after deduplication.
- Search streamed 1,729 batch reads for seven manifests and did not construct
  one concatenated vector matrix.
- The seven-address smoke observed seven distinct manifest paths, seven
  manifest reads, 1,729 vector-batch reads, and a maximum live vector batch of
  256 rows / 4,194,304 bytes.
- Measured regression-run peak RSS was 32,906,407,936 bytes.
- The six dstack attempts cost `$5.6843`: r1 `$0.3406`, r2 `$3.5189`, r3
  `$0.7923`, r4 `$0.3447`, r5 `$0.3532`, and final r6 `$0.3346`.

R1 was stopped after exposing a CLI device-selection regression. R2 completed
the canonical shard embedding and published it to the private cache, but the
regression runner rejected the retained float16 control vectors under a
canonical `1e-4` unit-norm tolerance. Direct inspection showed the retained
control's maximum norm error was approximately `0.000492`; the final runner
kept `1e-4` for canonical vectors and used `1e-3` only for the historical
float16 control. R3 restored the canonical vectors without inference and
passed the initial gates. Independent review then found that the runner did not
pin the control bytes or provenance strongly enough, did not inspect
below-threshold rows, and modeled seven addresses by repeating one path.

The corrected runner pins the canonical and legacy hashes and model provenance,
recomputes passage text hashes, pins the exact qrel bytes and complete query
adapter configuration, proves the CLI cache hit plus remote completion objects,
compares query and passage identities, checks the actual entering/leaving
documents for every top-10 deviation, rejects cross-manifest provenance
mismatches, and records observed file/batch reads from seven distinct manifest
paths. R4 proved the cache hit but stopped before model loading because its
cache-log parser rejected the CLI's sanitized manifest-path suffix. R5 covered
that suffix in a regression test and passed the gates; r6 reran after the final
independent-review proof gaps were closed.

## Limitations

Shard `0000` is positive-enriched, so this run cannot support a full-corpus
recall or quality claim. The English rows remain diagnostic only. The retained
two-passages-per-document setting was preserved for regression comparability;
the implementation permits a larger value for a later experiment.

The issue's deterministic 50-passage controlled diagnostic probes were not
run. They are recorded as outstanding rather than inferred from the hard-gate
results. The optional five-question qualitative benchmark inspection was also
skipped.

## Decision

Accept the three hard gates. The evidence supports proceeding with the
full-corpus embedding path after this implementation is reviewed and merged.
Keep issue #8 open until the controlled-probe requirement is either executed or
explicitly removed as redundant diagnostic scope.

## Artifacts

- Private canonical cache:
  `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/mast-2026-v1/embeddings/mast-embedding-cache-v1/e90a0157d126747164403812449ed476a8534baa7868d4bd36c057af811c235e/`
- Private sanitized evidence:
  `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-issue8-shard0000-r6/`
- Result SHA-256:
  `bf7ac90436f48380f279df03116019d0983ea7347be7467e29d9053a936779a2`
- No query text, passage text, vectors, candidate rows, credentials, or raw logs
  are tracked in Git.
