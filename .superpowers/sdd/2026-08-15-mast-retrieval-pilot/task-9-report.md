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

## Round 2/5 hardening

The second review pass is addressed with focused immutable-boundary checks:

- The final holdout lock now content-binds the canonical private result path,
  selection artifact ID, selected full-development run ID, selected config,
  and an integrity hash.  Final CLI output is fixed to that one path, so an
  alternate private `--output-dir` cannot replay the holdout.
- Holdout claims carry the lock identity and are exclusive; failed aggregate
  or final-report writes remove temporary claims and partial artifacts so a
  failed attempt can be retried, while a finalized result remains immutable.
- Successful stage chains compare exact development/holdout qid lists and
  hashes across prerequisites and reject changed partitions.
- Reporting validates exact top-level and aggregate-row schemas, bounded
  categorical values, finite numeric metrics and candidate ceilings, and
  derives full-corpus status/watermarks only from the stage/scope relationship.

Round-2 verification: focused Task 9 tests `22 passed`; full suite and static
checks are run again immediately before commit.

## Round 3/5 hardening

- Stage success is now one predicate for status, success flags, and
  `result=complete`; qid equality cannot be bypassed by alternate completion
  fields.
- Public non-fixture stage gates require the config hash and exact development/
  holdout qid lists plus their hashes. Final validation requires the complete
  prerequisite chain rather than accepting a standalone selected config.
- Selection artifacts can be generated and consumed only when their selected
  run is an actual successful, content-addressed `full_dev` StageRecord in the
  verified prerequisite chain, with matching config and split hashes.
- Reporting rejects inconsistent coverage counts/fractions, nonpositive
  bootstrap counts, and negative or nonfinite candidate ceilings.

Round-3 verification: full suite `132 passed`; Ruff, MyPy, and diff checks
passed.

## Round 4/5 hardening

- Trusted selection chains reject more than one successful content-addressed
  record for the same stage and run ID, preventing a later duplicate
  `full_dev` record with a mismatched split from replacing the record verified
  by the stage gate.
- Persisted report coverage now requires `fraction` to equal
  `finite_metric_rows / query_rows` within an absolute tolerance of `1e-12`.
  A zero-row report requires both a zero finite count and an exact zero
  fraction.
- Object-form stage records preserve `status`, `result`, and `success` during
  trusted normalization, so they use the same success predicate as mapping
  records.
- Public selection artifact writes and reads now require `stage_records` and
  always enforce content-addressed stage-chain and candidate binding; the
  unbound public path has been removed.

Round-4 TDD evidence: each focused regression failed before its production
change and passed afterward. Focused experiment/reporting tests `32 passed`;
full suite `137 passed`; Ruff, MyPy, and diff checks passed.
