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
