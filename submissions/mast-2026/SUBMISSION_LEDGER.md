# MAST 2026 submission ledger

This is the control sheet for organizer-facing JSONL files. MAST permits at most three files per language.
Add rows only for concrete candidate runs; do not invent hashes, counts,
organizer identifiers, or portal timestamps.

Allowed statuses are `candidate`, `validated`, `submitted`, `accepted`, and
`rejected`.

## Multilingual track

| Priority | Language/config | Run ID | Status | Upload file | SHA-256 | Rows | Validation evidence | Portal receipt |
|---:|---|---|---|---|---|---:|---|---|

No candidate runs recorded.

## Indic track

| Priority | Language/config | Run ID | Status | Upload file | SHA-256 | Rows | Validation evidence | Portal receipt |
|---:|---|---|---|---|---|---:|---|---|

No candidate runs recorded.

## Contract checks

- Released datasets use string IDs such as `hi-798`; the organizer website
  example shows a numeric `query_id`. Preserve the released value and obtain
  organizer confirmation before adding coercion to a future validator.
- Every JSONL record must preserve all four MAST-required components: reasoning steps,
  tool-call information, per-search-round retrieved document IDs, and the final English answer.
- Before submission, record the exact file path, SHA-256, row count, validation
  evidence, selected priority, and language/config.

## Accepted-artifact rule

Once a row is marked `accepted`, the referenced file's bytes are immutable.
Later work may link it, hash it, or evaluate a copy, but must not regenerate,
normalize, reformat, or overwrite the accepted file. Store only observed portal
receipts and timestamps; never reconstruct missing precision.
