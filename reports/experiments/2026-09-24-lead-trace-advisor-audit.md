# Lead handoff and trace audit — 2026-09-24

Status: fixes and offline replay complete; live model behavior not yet measured.
This record concerns PR #32, not the submitted single-pass RAG baseline.

## Review and reproduced failures

One independent code reviewer and the standard project-advisor panel (Sol,
Astra, Claude, Gemini) examined the current note handoff and saved difficult
query traces. Two failures were reproduced with targeted tests before repair:

- An empty note was accepted and hid the initial unresolved needs and all
  previous report bodies on the next lead call.
- A supported, cited lead finalize at zero remaining searches was relabeled
  `budget_or_interruption`.

The saved `hi-354` trace also exposed a diagnostic error: all six researcher
events reported zero quotes because they logged the backend return before the
controller attached and validated 14–55 collected quotes per report. The
accepted report was present in the completed case artifact, but an interrupted
run would have no such terminal artifact. The new controller hook records each
post-validation accepted report in trajectory order.

## Trace evidence and changes

The earlier prompt-led runs predate the current-note and provider-cache fields.
They establish where to focus the next live inspection, not whether the new
behavior is more accurate:

| Case | Outcome | Elapsed | Provider calls | Reported model cost | Summed provider-call time |
| --- | --- | ---: | ---: | ---: | ---: |
| `ar-684` | completed | 646 s | 62 | $0.418 | 589 s |
| `hi-354` | completed | 1,547 s | 101 | $0.713 | 1,445 s |
| `bn-679` | failed | 1,800 s | 178 | $0.699 | 1,627 s |

For `hi-354`, 55 document-reader calls alone took 1,022 summed seconds and
$0.46 of reported model cost. These operation durations are summed, not
independent wall-clock shares. The old provider events do not reveal cached
prompt tokens or discounts.

The current trace now records post-controller `research_report/accepted`
events, `lead_context` packet/inspection/note-state events, and per-operation
`structured_call` cache-hit and validation outcomes. Provider events separately
record prompt/output tokens, cached prompt reads, cache writes, reported cost,
and cache discount when returned. The exact private request/response artifacts
remain available; metadata events expose quote IDs and counts without relying
on those artifacts, including on application cache hits. These artifacts stay
under ignored `artifacts/private/` paths.

## Current-note safety

The lead must now name `covered_assignment_ids` in a note. The host only
archives those valid report IDs, and a covered report with quotes must have at
least one source-linked note finding. Empty or invalid notes retain the prior
active view. The initial brief is hidden only when the note marks it reviewed.
Archived reports can be inspected even when every quote is already visible in
the note, restoring their historical candidate/conflict analysis. The model
still owns semantic completeness; source-ID checks cannot prove that a note
faithfully preserves every answer-critical inference.

An offline replay of saved report structures with synthetic note decisions
showed `ar-684` packets of 42,401 then 36,051 user-message bytes across two
waves; `hi-354` packets were 66,283 then 74,782 bytes as new reports arrived.
The replay confirmed that previously covered IDs moved to the archive and new
IDs remained active. Byte counts are not provider tokens or answer-quality
measurements. No OpenRouter or RunPod workload was started for this replay.

## Next trial gate

The full local suite passed (912 passed, 1 skipped), including the application
cache-hit trace check. The next gate is one zero-network controller-through-runner trace
for accepted report, lead packet, note rejection/acceptance, inspection,
and structured-validation events. Then a small varied live set can measure
whether the model writes faithful notes, whether a hard case stops correctly,
and actual cached tokens/cost. Keep startup readiness and scale-to-zero checks
from the existing canary workflow. Do not infer a quality gain from the offline
packet replay alone.
