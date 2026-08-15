# Task 9 report: immutable manifests, stage gates, and sanitized reporting

## Outcome

Implemented the Task 9 manifest, experiment-gate, and reporting surfaces.

- `src/mast_retrieval/manifest.py` provides canonical JSON, content-addressed
  immutable `RunManifest` records, provenance validation, exclusive writes,
  resume upstream-hash checks, and recursive plaintext/corpus/raw-log field
  rejection.
- `src/mast_retrieval/experiment.py` gates fixture → performance sample →
  shard screen → full development → final holdout, selects a native-development
  recall/cost/latency frontier while retaining overlapping intervals, and
  reserves the holdout with an exclusive lock containing the selected run ID.
- `src/mast_retrieval/reporting.py` emits per-query, per-language, model/chunk,
  and resource-tier aggregates, qid-cluster bootstrap intervals, coverage and
  candidate-ceiling metadata, sanitized JSON/Parquet, and Markdown with explicit
  shard watermarks versus full-corpus scope and native/MT/oracle labels.
- `src/mast_retrieval/cli.py` adds `run-stage` and `report` orchestration commands.

## Verification

- Focused Task 9 tests: `12 passed`.
- Full suite: `111 passed`.
- `uv run ruff check .`: passed.
- `uv run mypy src`: passed.
- CLI smoke: `uv run mast-retrieval --help` lists `run-stage` and `report`; a
  fixture stage wrote a private provenance-only manifest successfully.

## Scope and concerns

The CLI stage command records orchestration/provenance status; actual retrieval
workloads remain owned by the earlier pipeline commands and later execution
tasks. Model/container revisions are represented as metadata and must be
resolved by the workload runner before paid or production execution.

## Round 1/5 hardening

Follow-up review findings were addressed without broadening into medium-risk
work:

- Final holdout result claims and result markers are exclusive, bound to the
  holdout lock's final run/config, and checksum the immutable JSON/Parquet/
  Markdown artifacts. Replays and overwrites fail closed.
- Final holdout now requires a content-addressed `full_dev` selection artifact
  produced from `select_non_dominated`; arbitrary config strings are not
  accepted, and config/run mismatches are rejected.
- Stage records are immutable/content-addressed, bind the config hash, persist
  exact development/holdout qid lists and hashes, and reject the old mutable
  status index and stale config chains.
- Manifest mappings/collections are recursively frozen and `write_manifest`
  revalidates the derived content hash immediately before exclusive creation.
- Non-fixture stages require resolved model/tokenizer commits and immutable
  container digests; manifests include source, split, index, candidate, report,
  and upstream manifest provenance (fixture uses explicit not-applicable values).
- Report output is restricted to the approved private root, aggregate writes
  are immutable, and categorical identifiers/languages/scopes/chunk sizes are
  bounded and validated before emission.

Hardening verification: focused Task 9 tests `20 passed`; full suite `119
passed`; Ruff and MyPy passed; CLI help and fixture-stage provenance smoke
passed.
