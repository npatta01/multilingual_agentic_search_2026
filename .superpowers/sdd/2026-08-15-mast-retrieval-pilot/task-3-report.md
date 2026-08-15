# Task 3 report — paired query conditions and frozen qid split

## Status

Complete for the query-catalog, privacy, and CLI scope.  The catalog now
deduplicates the two encrypted query tracks, exposes native and oracle-English
conditions, and freezes a numeric-qid 30/20 split.  English rows are exposed
only through `oracle_en`; native iteration never substitutes English for a
non-English row.

## Commits and files

- Commit: `feat: freeze paired multilingual query splits` (Task 3 implementation).
- Added `src/mast_retrieval/queries.py` and `tests/test_queries.py`.
- Modified `src/mast_retrieval/cli.py` with the no-download `prepare-queries`
  command and validated-source-manifest loader.

## RED, GREEN, and static evidence

- RED observed with `uv run pytest tests/test_queries.py -v`: collection failed
  with `ModuleNotFoundError: mast_retrieval.queries` before implementation.
- GREEN: focused query suite `11 passed`; full suite `42 passed`.
- `uv run ruff check src tests`: passed.
- `uv run mypy src`: passed.
- `git diff --check`: passed.
- The split hashes `seed:decimal_qid` with SHA-256 bytes and returns immutable
  frozensets; 50 synthetic qids produce exactly 30 development and 20 holdout
  qids.

## Live metadata and query-manifest evidence

- `uv run mast-retrieval prepare-sources --config configs/pilot.toml
  --metadata-only` passed for all five pinned revisions, 24 query files, and
  1,200 pinned query rows.  The resulting ignored source manifest contains no
  plaintext fields.
- The 1,050 unique language×qid shape is covered by the focused fixture test:
  21 languages × 50 qids, with 150 Bengali/Hindi/Tamil cross-track duplicates
  collapsed.  No live query contents were downloaded for this check.
- The CLI writes `query-manifest.json` and `qid-partition.json` only beneath
  the ignored private artifact root.  The CLI test verifies generated metadata
  has hashes and split lists but no plaintext or `text` field.  A live query
  manifest was not generated because the metadata-only smoke intentionally did
  not download encrypted query files.

## Privacy evidence

- Catalog construction stores encrypted values, ciphertext hashes, language,
  numeric qid, source dataset provenance, and condition provenance only.
- Decryption is lazy and occurs only in `iter_condition`; plaintext is held in
  the yielded immutable `QueryRecord` and text hashes are retained, while
  manifest serialization excludes `QueryRecord.text`.
- Conflicting duplicate `(numeric qid, language)` rows fail; byte-identical
  duplicates merge source-track provenance.  Query plaintext is absent from CLI
  output, manifests, and partition artifacts.

## Choices and concerns

- `native` yields released non-English rows; `oracle_en` yields the matching
  English row.  `mt_en` is explicitly deferred to the translation task rather
  than silently substituting oracle text.
- `prepare-queries` consumes an existing validated private source manifest and
  does not call source acquisition, preventing an accidental corpus download.
- Concern: a full validated query manifest requires a later authorized private
  query-file download; metadata-only evidence can prove the pinned 24-file /
  1,200-row shape but cannot decrypt or hash query text.
