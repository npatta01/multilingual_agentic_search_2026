# Task 1 report — bootstrap package, strict configuration, and core records

## Status

`DONE_WITH_CONCERNS`

## Commits

- `7bcd7ec` — `build: bootstrap retrieval experiment package`

## Files changed

- `.gitignore`
- `configs/models.toml`
- `configs/pilot.toml`
- `pyproject.toml`
- `src/mast_retrieval/__init__.py`
- `src/mast_retrieval/cli.py`
- `src/mast_retrieval/config.py`
- `src/mast_retrieval/types.py`
- `tests/test_config.py`
- `uv.lock`

## RED evidence

Command:

```text
uv run pytest tests/test_config.py -v
```

Observed expected failure before the package existed:

```text
collected 0 items / 1 error
ModuleNotFoundError: No module named 'mast_retrieval'
```

## GREEN and static evidence

The required command completed successfully:

```text
uv run ruff check . && uv run mypy src && uv run pytest tests/test_config.py -v
```

Exact results:

```text
All checks passed!
Success: no issues found in 4 source files
8 passed in 0.01s
```

Additional smoke checks:

```text
uv run python --version
Python 3.12.13

uv run mast-retrieval validate-config --config configs/pilot.toml
valid configuration: stage=shard_screen retrieved_unique_docs=200 rerank_unique_docs=100
```

## Design choices

- `ExperimentConfig` is a frozen, slotted dataclass. TOML parsing rejects unknown or missing fields, invalid source revision hashes, invalid stage/holdout combinations, malformed chunk pairs, duplicate chunk sizes, non-12.5% overlaps, and candidate budgets where retrieval is below reranking.
- The five source revisions are stored under a strict `source_revisions` table and exposed through an immutable mapping. The configured artifact root is `artifacts/private`.
- The shared `Document`, `QueryRecord`, `Passage`, `ScoredPassage`, and `RankedDocument` records are frozen and slotted exactly as specified.
- The CLI currently provides a grouped `validate-config` command; later tasks can add stage commands without changing the entrypoint.
- Private/decrypted benchmark data, large model/index files, caches, and logs are ignored by Git.

## Self-review

- Confirmed the worktree was clean before implementation and contains no unrelated edits after commit.
- Confirmed Python is constrained to `>=3.12,<3.13` and `uv.lock` resolves successfully.
- Confirmed `git diff --check`, Ruff, MyPy, focused pytest, config loading, and CLI validation.
- Confirmed holdout access is rejected unless stage is `final_holdout`; the default screening config has `allow_holdout = false`.

## Concerns

- `configs/models.toml` uses `revision = "main"` as a registry placeholder because the design document does not provide verified model commit hashes. Task 6 must resolve and persist exact model/tokenizer revisions before any model download or experiment run.
- The source revision table uses stable local keys (`mast_corpus`, `tevatron_corpus`, `multilingual_queries`, `indic_queries`, `qrels`); downstream data-loading code should consume these keys consistently.

## Fix round 1/5 — exact approved chunk grid

### Covering test

Added `test_load_config_rejects_unapproved_chunk_grid` to `tests/test_config.py`. It supplies the otherwise valid 12.5%-overlap pair `[[256, 32]]`, which must be rejected because the only approved ordered grid is `((512, 64), (1024, 128), (2048, 256), (4096, 512))`.

### RED evidence

Command:

```text
uv run pytest tests/test_config.py -k unapproved -v
```

Observed expected failure before the fix:

```text
tests/test_config.py::test_load_config_rejects_unapproved_chunk_grid FAILED
Failed: DID NOT RAISE <class 'ValueError'>
1 failed, 8 deselected
```

### GREEN/static evidence

Command:

```text
uv run pytest tests/test_config.py -k unapproved -v && uv run ruff check . && uv run mypy src && uv run pytest tests/test_config.py -v
```

Exact results:

```text
1 passed, 8 deselected in 0.01s
All checks passed!
Success: no issues found in 4 source files
9 passed in 0.01s
```

### Fix commit

- `c4cea9b` — `fix: lock approved chunk grid`

### Self-review

- `_parse_chunks` now compares the parsed tuple against one module-level approved tuple, enforcing both the exact four sizes/pairs and their order after existing shape, positivity, duplicate-size, and 12.5% checks.
- The focused regression test proves an unapproved but mathematically valid 12.5% pair is rejected; the full Task 1 suite and static checks pass.
- No files outside Task 1 test/config ownership were changed.
