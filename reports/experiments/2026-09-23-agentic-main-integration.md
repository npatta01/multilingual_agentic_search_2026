# Agentic controller on updated main — 2026-09-23

Objective: continue the agentic serverless experiment on top of `origin/main`
`4258124`, while preserving the submitted single-RAG lanes and their receipts.

Branch: `codex/agentic-on-main`. The earlier dirty
`codex/thin-controller-cache-diagnostics` worktree is preserved as the source
snapshot. This branch imports the current thin controller, serverless adapters,
canonical one-case runner, YAML settings, provider transport, deferred cache
support, and focused tests. Historical local GPU canary scripts, single-pass
prompt cleanup, and obsolete subresearcher contracts were not transplanted.

Offline evidence: updated main passed 715 tests (1 skipped) with the virtualenv
on `PATH`; after integration, 868 tests passed (1 skipped). Focused agentic
tests passed 166/166. Ruff and `git diff --check` passed; the wheel built and
loaded the packaged thin-controller YAML. No RunPod or paid model call was made.

The configured artifact bucket is public by user choice. `.env.example` and
all 40 existing dstack configs naming that bucket now declare
`MAST_HF_BUCKET_VISIBILITY=public`; runtime code still verifies the bucket's
actual visibility before remote reads or writes. The canonical runner is
serverless-only. A legacy local hybrid-search adapter remains in the library
for historical experiments, but the runner has a wiring test that excludes it.

Remaining decision test: run one bounded, varied-difficulty serverless case
through this branch, inspect `events.jsonl`, `trace-summary.json`, answer,
search/read trajectory, wall time, and cost; only then expand the sample.
Keep the submitted baseline artifacts and portal receipts unchanged.
