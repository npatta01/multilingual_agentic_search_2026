# Prompt-led stopping evaluation

Decision: test whether the lead can own research-versus-finalize decisions
without candidate-specific host vetoes, while the host retains schema, quote-ID,
provenance, and budget checks. This is a regression screen before a wider run,
not a claim of benchmark improvement.

## Frozen comparison

- Current branch: `codex/agentic-on-main`, based on `e590cd9`; the first live
  batch ran at commit `3baa12e` with config SHA-256
  `9f55625d8c91642a1e79586d9a09d5e93337b2c0e0f13794d91ea54cd757c909`.
- Retrieval endpoint: existing HTTP load-balanced RunPod endpoint
  `0qwhxnc618yehd` was attempted but remained at zero workers. The live batch
  used existing endpoint `dna8elgxndzu6n` in EU-NL-1 with the same pinned
  image digest, `gcr.io/np-public-training/mast-retrieval-serverless@sha256:e99196a5e439158c9ad5944ae9870d4de8b992517ad8ecfcde9903d9332868b7`.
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
  `artifacts/private/runs/agentic-prompt-led-six-eunl1-20260923/`.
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

The EU-NL-1 batch completed four cases; the fifth reached the 30-minute
supervisor deadline, which stopped the stage before `de-1110`. The CA endpoint
attempt never made a search/read/model call. Both endpoints had min=0, max=1
and zero workers after teardown; no batch process remained.

| Case | Outcome | Searches / waves / reads | Model calls | Measured model cost | Elapsed |
| --- | --- | ---: | ---: | ---: | ---: |
| `ru-10` | Supported answer, initial search only | 1 / 0 / 1 | 2 | $0.0024 | 157 s, including 141 s cold start |
| `hi-354` | Correct historical answer, but costly follow-up | 19 / 2 / 18 | 101 | $0.7128 | 1,547 s |
| `ar-684` | Historical title recovered with stated uncertainty | 12 / 2 / 11 | 62 | $0.4181 | 646 s |
| `de-58` | Direct initial-search answer | 1 / 0 / 1 | 2 | $0.0020 | 14 s |
| `bn-679` | Supervisor interrupted research; no final answer | 34 searches; 3 complete waves and a fourth in progress | 178 completed | $0.6986 reported before interruption | 1,800 s |
| `de-1110` | Not started after the failed case | — | — | $0 | — |

Reported model charges across the five attempted EU cases total $1.8339;
`bn-679` may have additional unpriced in-flight work. GPU infrastructure
charges are not established by these artifacts. The first CA attempt's $1.50
supervisor reservation is not a measured model charge.

The lead's saved `bn-679` decisions repeatedly chose research on the same
unresolved evidence link, rather than being overruled by the host. The trace
shows 32 completed document-reader operations, approximately 997 cumulative
reader seconds, and one reader call interrupted at the hard deadline. For
`hi-354`, 17 document-reader operations consumed approximately 1,031 cumulative
seconds; a single full-document model call took 442 seconds. The OpenRouter
HTTP timeout is an inactivity timeout, so the configured RunPod request
deadline does not bound that model-call wall time.

Next gate: prompt the lead to try a materially different path or finalize with
uncertainty, and reserve controller time for best-effort finalization before the
supervisor's 30-minute hard stop. Verify this offline with retained-evidence
tests, then run a small mixed follow-up under the existing aggregate test
budget. This time boundary is checked between controller/tool operations; it
cannot interrupt a single long provider call.

## Follow-up gate and capacity outcome

Commit `7e3d9dc` adds a configurable 1,200-second research deadline and a
generic lead instruction to stop repeating the same unsupported gap unless a
materially different route is available. Two deterministic tests verify that
the deadline still invokes finalization from initial evidence or retained
worker quotes. Affected tests: 132 passed; full suite: 896 passed, one skipped;
changed-file Ruff and `git diff --check` passed. This is an offline control-flow
check, not proof that the model will stop on the right answer.

A capped two-case EU-NL-1 follow-up (`de-1110`, then `bn-679`) was attempted
with one worker, $1.50 per case, $3 aggregate model cap, and a distinct ignored
run root `artifacts/private/runs/agentic-prompt-led-followup-eunl1-20260923/`.
The first case remained in endpoint startup for 351 seconds. RunPod health
reported one throttled worker, no ready worker, and zero jobs. I stopped the
batch before any search/read/model event; `bn-679` did not start. The
supervisor's $1.50 interruption reserve is not measured model spend. Today's
RunPod endpoint billing query returned $5.0189, unchanged immediately after
this attempt and not itemized to this run. Teardown verified zero workers,
min=0/max=1, and no canary process.

Decision: retain the offline-verified fix, but do not claim a live improvement.
Do not repeat paid startup attempts until endpoint capacity is available or a
different approved execution path is chosen. The remaining live questions are
whether `bn-679` now gives a best-effort answer before the hard case deadline
and whether that answer is actually supported.
