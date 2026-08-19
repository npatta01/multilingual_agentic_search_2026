# Task 7 report: frozen translation and lexical controls

Status: complete

## Delivered

- Added `translation.py` with an explicit NLLB source-code mapping for all 21
  released languages, immutable model/tokenizer revision checks, deterministic
  beam decoding, output-length guards, and failure-only translation behavior.
- Added encrypted-at-rest translation caches using the existing canary-derived
  XOR format. The JSON manifest contains only source/translation/ciphertext
  hashes, language-code mapping, decoding settings, model provenance, and
  library metadata. `iter_mt_queries` is the sole lazy decryption path and
  yields `condition="mt_en"` records.
- Added `lexical.py` with deterministic BM25S-compatible tokenization/scoring,
  canonical `Passage` indexing, stable ties, condition labels
  (`native_weak`, `mt_en`, `oracle_en`), and adaptive unique-document search
  through the shared retrieval aggregation kernel.
- Added `translate` and `bm25` CLI commands. Their output reports counts and
  artifact paths only; query text is never echoed.
- Extended `QueryCatalog.iter_condition` with an explicit translation-manifest
  path for `mt_en`; attempting MT without a manifest/canary still fails.

## Verification

The required red run initially failed during collection because the two new
modules did not exist. After implementation:

```text
uv run pytest tests/test_translation.py tests/test_lexical.py -v
9 passed

uv run pytest -q
82 passed

uv run ruff check .
All checks passed!

uv run mypy src/mast_retrieval
Success: no issues found in 16 source files
```

No model weights or benchmark data were downloaded.

## Concern / follow-up

Round-1 follow-up resolved the missing NLLB pin. The model registry now records
`facebook/nllb-200-3.3B` at immutable Hub commit
`1a07f7d195896b2114afcb79b7b57ab512e7b43e` for both model and tokenizer
metadata. The documented `translate --config ... --partition development`
command uses this pin automatically; `--model-revision` and
`--tokenizer-revision` remain optional, validated immutable overrides and are
recorded through the translator provenance fields. No weights are downloaded
by registry loading or CLI argument resolution.

The Hub commit was verified from the model's current Hugging Face commit page:
https://huggingface.co/facebook/nllb-200-3.3B/commit/1a07f7d195896b2114afcb79b7b57ab512e7b43e
