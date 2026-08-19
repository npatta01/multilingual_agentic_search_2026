# Task 8 report: staged Qwen reranking

Status: complete

## Delivered

- Added `QwenReranker` adapters for the registry-pinned
  `Qwen/Qwen3-Reranker-0.6B` and `Qwen/Qwen3-Reranker-4B` entries. Mutable Hub
  refs are rejected; model and tokenizer revisions must be 40-character commit
  hashes before loading.
- Reproduced the official Qwen3 yes/no prompt boundary, including the system
  prefix, `<Instruct>/<Query>/<Document>` user message, assistant suffix, and
  final `yes` probability score. Tokenization is truncation-free, and every
  fully formatted pair is checked against the configured limit before any model
  inference. The adapter records sanitized pair counts, full input-token
  distributions, elapsed time, and pairs/second.
- Added fixed-candidate `rerank_documents`: it preserves the supplied candidate
  set, accepts no more than 100 documents and two retained passages per
  document, scores each retained passage once, aggregates by maximum passage
  score, and ties deterministically by ascending `docid`.
- Preserved the exact `QueryRecord` condition supplied by retrieval: native
  text remains native, MT uses its cached English text, and `oracle_en` remains
  diagnostic. No runtime oracle substitution is possible in the reranking
  kernel.
- Added `mast-retrieval rerank --config ... --run-id ... --model ...`. The
  command reads private retrieval candidates, writes only qids, conditions,
  document IDs, scores, and sanitized performance metadata, and never logs
  query or passage plaintext.

## Verification

```text
uv run pytest tests/models/test_qwen_reranker.py tests/test_reranking.py -v
12 passed

uv run pytest -q
97 passed

uv run ruff check src/mast_retrieval/models/qwen_reranker.py \
  src/mast_retrieval/reranking.py src/mast_retrieval/cli.py \
  tests/models/test_qwen_reranker.py tests/test_reranking.py
All checks passed!

uv run mypy src/mast_retrieval/models/qwen_reranker.py \
  src/mast_retrieval/reranking.py src/mast_retrieval/cli.py
Success: no issues found
```

The required RED run initially failed during collection because both reranker
modules were missing. Tests use injectable tokenizer/model doubles; no model
weights or benchmark data were downloaded.

## Concern / follow-up

The CLI expects a private retrieval run candidate artifact at one of the
standard `runs/<run-id>/candidates.json` (or equivalent retrieval) paths. A
live 0.6B/4B smoke and throughput sample remain a later gated operation because
the local test environment intentionally has no model weights.

The prompt and scoring boundary follows the official Qwen3-Reranker model card:
https://huggingface.co/Qwen/Qwen3-Reranker-0.6B#using-transformers

## Round-1 fix

- Fixed documented model aliases so both `qwen3-reranker-0.6b` and
  `qwen3-reranker-4b` resolve against the immutable local registry. The lookup
  now normalizes decimal points along with hyphens.
- Added focused real-registry lookup tests. The RED run reproduced the 0.6B
  failure; the minimal normalization change made both aliases pass.

Verification after the fix:

```text
focused alias tests: 2 passed
uv run pytest -q: 99 passed
uv run ruff check .: All checks passed!
uv run mypy src/mast_retrieval: Success: no issues found in 18 source files
```
