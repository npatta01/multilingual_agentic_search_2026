# Task 6 report: pinned embeddings and exact search

Status: implemented.

## Delivered

- Added `EmbeddingModel`/`FloatArray` protocol and model registry parsing.
- Added a generic Hugging Face adapter with immutable model/tokenizer commit
  resolution before `from_pretrained`, exact query/document formatting, model-card
  pooling, full native dimensions, context-limit guards, normalization, and
  finite-vector checks.
- Pinned the current embedding and reranker registry revisions and recorded
  model-card query/prefix/context settings.
- Added resumable, atomic float32 `.npy` embedding batches and metadata-only
  manifests with configuration, revision, passage hash, row ranges, shapes,
  checksums, timings, memory/device fields, and mismatch rejection.
- Added exact batched inner-product search with deterministic ties, optional
  normalized-vector validation, artifact checksum verification, and a Torch
  path with a NumPy fallback for lightweight test environments.
- Added `model-smoke` and `embed` CLI commands.

## Verification

- `uv run pytest -q`: 71 passed
- `uv run pytest tests/models/test_hf_embedding.py tests/test_embedding.py -q`: 5 passed
- `uv run ruff check --no-cache src/mast_retrieval/models src/mast_retrieval/embedding.py src/mast_retrieval/cli.py tests/models/test_hf_embedding.py tests/test_embedding.py`: passed
- `uv run mypy src/mast_retrieval`: passed

## Concerns

- Torch and Transformers remain optional runtime imports so fake-model tests do
  not require a GPU or full model download; production embedding requires those
  packages in the execution image.
- Registry commit hashes were resolved from Hub metadata on 2026-08-15; they are
  immutable pins but should still be checked against the locked runtime before
  a paid run.

## Round 1 P1 fixes

- `embed_shards` now validates every passage's `text_sha256`, recomputes the
  canonical passage metadata hash, and rejects caller-supplied stale hashes
  before consulting/resuming an existing artifact.
- Added typed `search_query_record`, which sends an in-memory `QueryRecord`
  through `EmbeddingModel.embed_queries` and then exact search without writing
  or logging query plaintext.

Round 1 verification: `uv run pytest -q` — 73 passed; focused Ruff and MyPy
checks also pass.
