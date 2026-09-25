# Lead handoff live replay — 2026-09-24

Status: lead handoff exercised with live OpenRouter calls and saved authentic
`hi-354` research reports; full GPU retrieval-to-answer run remains unverified.
Code branch: `codex/agentic-on-main`. Private provider payloads and traces remain
under ignored `artifacts/private/runs/agentic-lead-handoff-live-replay*`.

## Infrastructure attempts

The same one-case canary was attempted on existing load-balanced endpoints in
CA-MTL-3 and EU-NL-1, each using the pinned serverless image and a prepopulated
regional corpus volume. Both waited 300 seconds for readiness and reported zero
workers throughout. Neither made a retrieval or model call. The EU endpoint was
temporarily changed from its H100 pool to the low-stock 96 GB RTX PRO 6000 pool;
that also allocated no worker. Its original H100 pool was restored. Both
endpoints ended at min=0, max=1 with zero workers. The batch supervisor's `$6`
per-case charge is an **unknown-charge reserve**, not measured provider spend.
GPU billing for the attempts was not checked against a posted invoice.

The first preflight also exposed an expired SOPS `RUNPOD_API_KEY` (401). The
already-working session key was selected without changing the encrypted file.

## Live lead replay

The replay fed the current lead backend two successive packets from saved
`hi-354` reports: three reports, then all six. It used a $0.75 model cap per
replay and retained exact private requests, responses, and diagnostic events.
It is a handoff test, not an end-to-end retrieval or answer-quality result.

| Replay | Calls | Model cost | Result |
| --- | ---: | ---: | --- |
| Initial | 6 | $0.0730 | One response hit the 4,096-token output ceiling and failed validation; a note was rejected. |
| Higher lead cap | 6 | $0.0902 | No truncation, but a note with an invalid opaque quote ID was rejected in full. |
| Selective note sanitation | 6 | $0.0771 | Note accepted; two covered reports archived, four left active for the next lead turn. |
| Exact repeat | 0 | $0 | Six application-cache hits; decisions and note transition reproduced. |

The three paid replays total $0.2403 in reported model cost. The final live
replay requested 8,192 lead output tokens; all six responses ended normally.
It recorded 5,295 provider-cached prompt tokens and about 200 summed seconds of
provider-call time. The second lead decision tried a `supported` stop with
inconsistent fields; the host rejected that claim and returned a best-effort
finalize with one unresolved gap. This safeguard worked, but the model's stop
judgment remains a quality issue for a varied end-to-end trial.

The generic code change keeps valid source-linked note findings when another
finding uses an invalid quote ID. It archives only reports still linked to a
valid finding; any affected report remains active. If a finding or coverage is
dropped, the initial brief stays visible. Blank and oversized notes are rejected
without hiding prior evidence. Diagnostics record dropped findings/coverage
without source text. The lead output limit is now a separate YAML setting of
8,192 tokens. The full local suite passed: 916 passed, 1 skipped; Ruff passed.

Remote Hugging Face cache writes failed because the SOPS `HF_TOKEN` returned
401. The separate machine-local Hugging Face login is valid. Local cache writes
remained complete, and the exact repeat confirmed they prevent provider calls.
The encrypted token was not changed.

Current decision: retain the handoff fix. Do not infer a full agentic quality
gain from this replay. A varied retrieval-to-answer batch still needs an
allocatable GPU worker; a new volume does not guarantee one. At the final live
catalog check, no sub-$1/hour 48 GB GPU had stock in the three existing corpus
volume regions.
