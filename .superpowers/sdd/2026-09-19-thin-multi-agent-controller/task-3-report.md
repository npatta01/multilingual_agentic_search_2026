# Task 3 Report: Mechanical Provenance, Deduplication, and One-vs-Many Control

Date: 2026-09-19
Status: complete

## Scope

Implemented the missing Task 3 behavior in `src/mast_retrieval/thin_controller.py`
and added focused coverage in `tests/test_thin_controller.py`.

## Changes

- Added `_validate_case_binding()` and applied it to raw initial and research
  reports before the controller replaces host-accounted fields.
- Added `_validate_report_quotes()` to validate quote IDs, source passage
  membership, exact quote containment, and run-scoped duplicate quote IDs.
- Added `_normalized_query_key()` using Unicode-aware whitespace collapse and
  `casefold()`. A query-key set is shared by all worker tools in one run;
  round-zero still validates the original query byte-for-byte through the
  existing event identity check.
- Validated raw researcher report quotes before appending reports, then
  validated the effective reader quotes against the source registry before the
  lead can observe them.
- Kept one controller path and the existing `researchers_per_wave` clamp so
  single and multi arms share the injected search and reader backend objects
  and execute the same round-zero path.
- Added tests for mutated case identity, fabricated quotations, repeated
  normalized queries, duplicate quote IDs, and shared one-vs-many backends and
  initial reports.

## Verification

- `TMPDIR=/dev/shm UV_CACHE_DIR=/dev/shm/uv-cache uv run --frozen -- python -m pytest -q -p no:cacheprovider tests/test_thin_controller.py tests/research/test_loop.py tests/test_subresearcher_architecture_smoke.py`
  - 55 passed.
- `RUFF_CACHE_DIR=/dev/shm/ruff-cache ruff check src/mast_retrieval/thin_controller.py tests/test_thin_controller.py`
  - passed.
- `git diff --check`
  - passed.
- Full offline suite with the frozen environment:
  - 1,070 passed, 1 skipped, 7 failed.
  - All seven failures are `tests/test_container_contract.py` cases that
    create private artifact directories under the read-only worktree. The
    failures are environment write-permission errors before the contract
    assertions run.

## Commit

Committed as `test: enforce thin controller provenance`; the parent handoff
records the resulting commit ID.
