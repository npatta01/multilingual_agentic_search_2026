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
