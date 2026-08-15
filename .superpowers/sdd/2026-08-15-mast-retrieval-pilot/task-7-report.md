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

The existing registry has immutable embedding/reranker entries but no NLLB
translation entry. The CLI therefore requires an immutable NLLB model commit
through `--model-revision` or `MAST_NLLB_MODEL_REVISION`; adding a concrete
NLLB pin should be a deliberate registry/config change rather than inventing a
revision in this task.
