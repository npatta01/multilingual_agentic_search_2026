# Reproducibility files

- `manifest.yaml`: pinned run, artifact, model, prompt, retrieval, and trace
  identities plus known limitations.
- `notes.md`: human-readable outcome, selection policy, aggregate measurements,
  and the precise reproduction boundary.
- `metrics.json`: machine-readable aggregate selected-run and archived-attempt
  measurements.
- `selected-run-metrics.jsonl`: one sanitized row for each of the 1,200 track
  selections. Cross-track reuse intentionally appears twice and can be deduped
  by `trace`.

`selected-run-metrics.jsonl` was derived from the checksummed private release
assets listed in `manifest.yaml`. Each row contains only:

- track and case ID;
- selected answer-stream and trajectory paths inside the private archive;
- support and terminal status;
- code revision;
- elapsed time and event/model/search/read/error counts;
- input, cached-input, output, and reasoning tokens;
- provider-reported model cost.

It contains no question text, document text, extracted evidence, prompts,
provider response text, credential, or endpoint URL.

Derivation rules:

- resolve each selection through its source `answers.jsonl` row's `trace_path`;
- take elapsed time as the maximum event `elapsed_seconds`;
- count `model_end` events as completed model calls;
- sum token and reported-cost fields over `model_end` events;
- count `search_result` plus `search_cache_hit` as successful searches;
- count `document_read` as document reads;
- count events with a non-null `error_type` as errors;
- compute the reported P95 as sorted value at index
  `min(n - 1, floor(0.95 * n))`.
