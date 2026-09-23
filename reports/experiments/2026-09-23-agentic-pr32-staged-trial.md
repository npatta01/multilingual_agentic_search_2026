# PR #32 staged agentic trial

Objective: test whether the agentic controller produces supported answers beyond
the submitted Luna single-search baseline, and measure its trajectory, latency,
and cost before considering a full benchmark run.

Code: `codex/agentic-on-main` at `9a1db6d` for the first case. The quote-context
fix preserves the reader's validated occurrence offsets. Use the pinned
`configs/thin-controller.yaml`; do not tune between cases in a stage.

Inputs: previously consumed, non-holdout private case files under the earlier
worktree's ignored `decrypted-queries/thin-batch-20260923/`. Distinct numeric
question IDs avoid counting language variants of one question independently.

Stages:

1. One case: `hi-354`. Inspect the full search/read/lead/final trace and answer.
2. Five total: add `ar-684`, `ru-10`, `bn-679`, `de-1110`; inspect every case.
3. Twenty total, only if stage two is sound: add `cy-1037`, `en-943`, `es-166`,
   `ml-798`, `hi-1182`, `de-58`, `ar-1212`, `sw-255`, `fr-1264`, `fi-156`,
   `ta-366`, `zh-560`, `pa-464`, `gu-963`, `or-1135`.

Budget and lifecycle: at most $6 model spend per case, $30 aggregate model
spend, one serverless worker, and no automatic paid-case retry. A case gets a
35-minute wall-clock allowance. The temporary endpoint is warmed only during
an active stage and returned to zero workers afterwards. Stop the stage on an
unexplained failure or unsupported confident answer. The full benchmark needs
a separate decision. The batch supervisor preserves partial traces, reserves
the full per-case cap when a charge is unknown, and enforces a stage deadline.

For each case, retain the ignored `events.jsonl`, provider requests/responses,
`trace-summary.json`, and private answer. Review original query equality,
searches, selected document ranks, full-document reads, new evidence by wave,
candidate changes, stop basis, citation support, provider cost, and wall time.
Compare with the initial-only evidence from the same run; the old top-500
baseline is context, not a controlled pair.

Live status: the CA-MTL-3 volume region had zero reported GPU stock, so its
endpoint was restored to min=0/max=1 after verifying zero workers. A temporary
HTTP load-balanced endpoint `dna8elgxndzu6n` uses the same pinned GCR image
and project EU-NL-1 serverless volume `q0xegdczti` on pool `ADA_48_PRO`.
L40S stock disappeared during the initial image pull, so the temporary
endpoint was scaled to zero, verified, and switched to pool `ADA_80_PRO` for
the currently listed H100 SXM at $3.49/hour. The first case is awaiting image
startup on that pool. Its outcome and measured costs remain pending.
