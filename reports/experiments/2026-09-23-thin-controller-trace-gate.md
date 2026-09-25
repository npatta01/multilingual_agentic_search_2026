# Thin-controller diagnostic and trace gate — 2026-09-23

Status: implemented and verified offline; no new paid query was launched.

The nine-case trial exposed two observability gaps. The reader had raised
`reader_output_invalid`, but its safe validation category was unavailable in
the saved run. The later category recorder still lost those categories when
the initial reader and all document fallbacks failed, because the controller's
early return copied only the exception's general reason code. A zero-network
wrapper-through-controller regression reproduced this and now passes.

The old timing metadata already establishes where most wall time went:
completed OpenRouter calls account for 90.6 of 110.4 summed case minutes
(45.1 controller, 45.5 reader). Their 589 requests serialized about 49.1 MB
in total; the largest single request was 4.77 MB in `bn-679`. These are
provider-call latencies and request sizes, not GPU utilization or reconciled
provider charges. They support the hypothesis that the warm RunPod worker was
often billed while the controller waited for model responses.

The canonical serverless runner now writes these ignored, private artifacts
per case:

- `events.jsonl`: ordered search, retrieval, reader, lead, researcher,
  finalizer, and model-call events with elapsed and stage durations. Search
  events retain the native/follow-up query and ranked returned snippets;
  research events retain assignments, reports, decisions, and outcomes.
- `provider-responses/<call-id>-request.json.gz` and
  `<call-id>-response.json.gz`: exact model request and response for every
  dispatched provider call. Model-call events carry the matching ID, request
  hash and byte count, operation, token usage, reported cost, finish reason,
  and timing. Failed calls retain the request and a typed failure event.
- `reader_generation` events: document IDs, input size, repair/cache status,
  safe validation categories, model-call count, reported cost, conservative
  budget charge, and the unknown-cost reserve. Raw source text is excluded
  from these metadata events.
- `trace-summary.json`: counts and duration sums by stage, model cost by
  operation, reader failure categories, repairs, cache hits, and unknown-cost
  reservations. Stage durations are nested and must not be added together as
  if they were independent elapsed time.

The trace and provider payloads are under `artifacts/private/` and are excluded
from Git. The existing `case.json` and `sanitized-summary.json` contracts are
unchanged. Startup, adapter-construction, and controller failures now leave
terminal traces. Existing nine-case artifacts predate the added fields and
cannot reveal their historical reader-validation categories.

Verification: targeted tests demonstrated the old early-return and missing
trace behavior before the fixes. The full offline suite passed after the
changes (1,281 passed, 1 skipped); Ruff and `git diff --check` passed. No
RunPod or OpenRouter request was made for this diagnostic work.

Next decision test: one bounded live case with the new runner, then inspect
`trace-summary.json` and the trajectory to confirm complete on-provider
diagnostics before expanding the varied-difficulty sample. Do not infer an
accuracy or cost improvement from this observability change alone.
