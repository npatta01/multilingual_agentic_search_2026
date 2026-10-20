# Reproducibility files

- `manifest.yaml`: pinned run, artifact, model, prompt, retrieval, and trace
  identities plus known limitations.
- `notes.md`: human-readable outcome, selection policy, aggregate measurements,
  and the precise reproduction boundary.
- `metrics.json`: machine-readable aggregate selected-run and archived-attempt
  measurements.

Case-level metrics remain in the checksummed private release assets listed in
`manifest.yaml`. Git retains only the aggregate measurements in `metrics.json`,
consistent with the repository artifact boundary.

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
