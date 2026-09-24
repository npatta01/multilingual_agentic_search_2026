# Prompt-led stopping evaluation

Decision: test whether the lead can own research-versus-finalize decisions
without candidate-specific host vetoes, while the host retains schema, quote-ID,
provenance, and budget checks. This is a regression screen before a wider run,
not a claim of benchmark improvement.

## Frozen comparison

- Current branch: `codex/agentic-on-main`, based on `e590cd9`; final patch revision
  and config hash to be recorded before the live batch.
- Retrieval endpoint: existing HTTP load-balanced RunPod endpoint
  `0qwhxnc618yehd`, pinned image digest in `configs/thin-controller.yaml`.
- Inputs: previously consumed, non-holdout case files in the earlier worktree's
  ignored `decrypted-queries/thin-batch-20260923/` directory.
- Cases, in frozen order: `ru-10`, `hi-354`, `ar-684`, `de-58`, `bn-679`,
  `de-1110`. These cover a prior stop-loop regression, follow-up research,
  ambiguous evidence, and varied languages/difficulty.
- One warm worker, sequential cases, no automatic paid case retry. Model cap:
  $1.50 per case and $9 aggregate. Stage deadline: two hours; case deadline:
  30 minutes. Stop on a process failure or a confidently unsupported answer
  found during inspection. The prior $20 user-authorized test budget covers
  model plus infrastructure; check live billing before any extension.
- Ignored local traces and provider responses:
  `artifacts/private/runs/agentic-prompt-led-six-20260923/`.
- Compare the three cases with saved prior traces where the inputs and backend
  are comparable. This is not a fully paired six-case experiment; do not claim
  causal answer-quality improvement from the historical comparison.

## Offline gate

- Saved lead-response replay: `ru-10` terminates with six valid support IDs
  after one failed citation repair and no research assignment; `hi-354` asks
  for three focused assignments; `ar-684` asks for one.
- Focused controller/serverless tests: 167 passed. Full suite: 894 passed,
  one skipped. Changed-file Ruff: passed. Repository-wide Ruff has one
  pre-existing line-length error in `tests/test_luna_indic_embedding_configs.py`.
- Batch dry-run found all six case files and reported zero prior model spend.
- Current endpoint: min=0, max=1, zero workers before launch.

## Review gate

For each case inspect the original-query first search, lead action per wave,
requested gap, selected documents and full reads, newly grounded evidence,
final answer/citations, uncertainty, calls, latency, and reported spend. A
finalize action must not produce another search/read wave. Check answer-critical
links against cited quotations; a reduction in calls alone does not count as
an improvement. Verify endpoint worker count returns to zero after the batch.

## Status

Offline preflight complete. Live batch not yet started.
