# Minimal embedding cache acceptance

## Summary

Accept the issue #5 cache implementation for merge review. One real
`Qwen/Qwen3-Embedding-8B` passage embedding was published to the private
Hugging Face Bucket, restored from a cold L1 through L2, restored again from
L1 with remote clients disabled, and searched exactly. The two restores caused
zero additional model inference.

## Method

The bounded smoke used one synthetic passage and no benchmark query or corpus
document. Qwen was loaded at the pinned model/tokenizer revision with FP16
inference, model batch size 4, float32 output, 4,096 dimensions, and unit
normalization. The artifact batch size was 1.

After publication, the worker deleted its simplecache directory to force an L2
restore. It then deleted the restored output and constructed an ArtifactStore
whose remote factories fail if called, proving that the next restore was an L1
hit. Exact search used the restored vector without another model call.

The successful run used the previously evaluated Runpod PyTorch image pinned
to its Linux/amd64 OCI digest. Transformers 5.15.1 was pinned for this cache
acceptance smoke. This is infrastructure evidence, not a retrieval-quality
comparison with the earlier Transformers 4.51.3 baseline run.

## Results

- Model embedding calls: 1.
- Additional calls after L2 and L1 restore: 0.
- L2 restore: complete in 2.544 seconds.
- L1 restore: complete in 0.005 seconds.
- Exact search: verified.
- Remote publication: complete.
- Independently downloaded vector: checksum-valid, shape `(1, 4096)`,
  float32, finite, and unit normalized.
- Total dstack cost including three failed preflight attempts: $0.0601.

The failed attempts stopped before model loading: the first exposed a Python
3.11 image mismatch, the second found a missing preinstalled `hf` command, and
the third found that ignored smoke code needed an explicit dstack file mapping.
The final evidence checksum file initially included its own pre-write hash; it
was corrected to cover `result.json`, re-uploaded, downloaded fresh, and
verified successfully.

## Decision

Retain the minimal cache implementation. Reject legacy shard-0000 vectors for
canonical reuse because their old manifest cannot prove inference dtype or the
model's internal batch size. Recompute complete shard 0000 under issue #8 after
this cache change is merged.

## Artifacts

- Private cache root:
  `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/mast-2026-v1/embeddings/mast-embedding-cache-v1/b909ab2b39ed3e6d6fa0adb0d2cd0c1c22c8c66b537580e8517e88897a832903/`
- Sanitized evidence:
  `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-issue5-cache-smoke-r4/`
- No raw passage text, queries, vectors, credentials, or provider logs are
  tracked in Git.
