# Thin controller live canary

## Objective

Run the smallest real-query feasibility canary for the thin controller on the
private native queries `ar-684`, `ml-798`, and `ru-10`. Preserve the existing
controller contract while exercising the actual canonical retrieval bundle,
BM25 index, cached Luna reader, structured OpenRouter workers, and the shared
cost guard.

## Decisions

- `mast-thin-controller-canary-v8` is the three-query A100 run after v1 failed before provider work because the pinned image lacked `bm25s`, v2's assigned A40 remained stuck in provisioning, v3 completed the `ru-10` engineering canary but exposed a recoverable finalizer-schema failure, v4 exhausted its L40-only capacity window, the RunPod assignments in v5 and v6 were stopped after five minutes without starting the container, and Vast.ai had no matching offers for v7.
- Round zero uses the exact source query bytes. Every focused search uses the
  same dense plus passage BM25 reciprocal-rank-fusion adapter and one shared
  BM25 index.
- Search and read execution is serial. The host enforces 40 total searches,
  three workers per wave, three searches per assignment, five reads per
  assignment, and 80 total reader invocations including round zero.
- Source passages are passed only to `generate_cached_reader`. Lead,
  researcher, and finalizer prompts contain compact structured reports and
  quote records; private raw traces stay below the ignored run directory.
- The canary has a shared `$6.00` `CostBudget`, a pinned Luna model, and a
  best-effort local finalizer fallback that runs after provider or budget
  interruption.
- The dstack wrapper performs a no-call preflight, restores the pinned private
  retrieval bundle, runs in the foreground, and syncs/verifies checksummed
  output under the run-specific private bucket path.

## Verification

Run targeted tests, Ruff, mypy, and a diff check. Do not submit or launch the
dstack task from this worktree.
