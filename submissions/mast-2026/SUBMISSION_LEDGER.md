# MAST 2026 submission ledger

This is the control sheet for organizer-facing JSONL files. MAST permits at most three files per language.
Add rows only for concrete candidate runs; do not invent hashes, counts,
organizer identifiers, or portal timestamps.

Allowed statuses are `candidate`, `validated`, `submitted`, `accepted`, and
`rejected`.

## Frozen artifact V2

The exact validated upload archives, member manifest, strict validation
reports, checksums, and architecture visual are tracked under
[`luna-reader-baseline-v1-artifact-v2/`](luna-reader-baseline-v1-artifact-v2/README.md).
The repository owner explicitly authorized this private-repository snapshot.
Do not infer portal submission from its presence here; the rows below remain
`validated` until observed organizer receipts are recorded.

| Track | Tracked upload archive | Archive validation |
|---|---|---|
| Multilingual | [`mast-luna-reader-baseline-multilingual-v2.tar.gz`](luna-reader-baseline-v1-artifact-v2/mast-luna-reader-baseline-multilingual-v2.tar.gz) | [`multilingual-archive.json`](luna-reader-baseline-v1-artifact-v2/validation/multilingual-archive.json) |
| Indic | [`mast-luna-reader-baseline-indic-v2.tar.gz`](luna-reader-baseline-v1-artifact-v2/mast-luna-reader-baseline-indic-v2.tar.gz) | [`indic-archive.json`](luna-reader-baseline-v1-artifact-v2/validation/indic-archive.json) |

The per-language `Upload file` cells below preserve the historical extracted-file
provenance. For a clean clone, use the tracked archives above; their mirrored
per-language validation reports are under
[`luna-reader-baseline-v1-artifact-v2/validation/`](luna-reader-baseline-v1-artifact-v2/validation/).

## Multilingual track

| Priority | Language/config | Run ID | Status | Upload file | SHA-256 | Rows | Validation evidence | Portal receipt |
|---:|---|---|---|---|---|---:|---|---|

| 1 | ar / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/ar.jsonl` | `096d1ce03bcd14c2914cc2cca341625443b55c20d84b12fbd7f3e7b96c9f4359` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-ar.json` | — |
| 1 | bn / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/bn.jsonl` | `ea8341da5e243c0a3e484b96f921f699a628ad492aa4c0d42170bc9d341a3f28` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-bn.json` | — |
| 1 | cy / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/cy.jsonl` | `070ca788c86e001fb4f26a25c92f1e470010a2f0dac131017d283c3eeb28aef4` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-cy.json` | — |
| 1 | de / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/de.jsonl` | `24dc825663f394e77c5dc8f2c108a791be5727d62aab9986ea91a9a189476ffe` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-de.json` | — |
| 1 | en / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/en.jsonl` | `a7f611e2b6512d2d0e5061fc1677fdea29e050a23c9b8502338e11370250a67d` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-en.json` | — |
| 1 | es / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/es.jsonl` | `1ebaffba95cec86bd707fed6f84b864953a50aa7e3f4ee5be324b13209ec4d27` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-es.json` | — |
| 1 | fi / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/fi.jsonl` | `58b66a60c82ff44667df43f7b6f103c396799b8e39c1777c0b7ce3b1795bae4b` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-fi.json` | — |
| 1 | fr / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/fr.jsonl` | `98385dbf176d55ed120f3369ec3b8bc573d6a040c8b9d8648281490bf6f0e1e3` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-fr.json` | — |
| 1 | hi / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/hi.jsonl` | `a2440c4d1f03e9d45db7caf910ca81770d79e17cc4d45e5e9e57e53abdc5fc03` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-hi.json` | — |
| 1 | ru / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/ru.jsonl` | `9e44b7c2d85c5fd445a6b2871b74bed6c8aedc67509b071f7e965821d8b24556` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-ru.json` | — |
| 1 | sw / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/sw.jsonl` | `c8e446c2cb927e780700921145c7d7816efd65e09a28c12793a9e470e6325c6a` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-sw.json` | — |
| 1 | ta / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/ta.jsonl` | `ff85d86a1dfe48d9e344a0dc432877512b21cd967923965a512468fcdff30c42` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-ta.json` | — |
| 1 | th / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/th.jsonl` | `f1bc4f5fabe85478879b6afcac2c069dc24b6be3fc9d57c6dcfe01a40c370b5c` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-th.json` | — |
| 1 | ur / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/ur.jsonl` | `4b0708f93bd3f26a84c6714c65a5628d334440e6c2335e706d4379276caa65d8` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-ur.json` | — |
| 1 | zh / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/zh.jsonl` | `9e9c5a29ea2bbf06694d5ad8ad08245a72a966186697ec438da1027d38f53d2c` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-zh.json` | — |

## Indic track

| Priority | Language/config | Run ID | Status | Upload file | SHA-256 | Rows | Validation evidence | Portal receipt |
|---:|---|---|---|---|---|---:|---|---|

| 1 | bn / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/bn.jsonl` | `ea8341da5e243c0a3e484b96f921f699a628ad492aa4c0d42170bc9d341a3f28` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-bn.json` | — |
| 1 | gu / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/gu.jsonl` | `85b8ef575359f5152cb9841fe6aa9535be38e8574a7232ab6743e69f343eb875` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-gu.json` | — |
| 1 | hi / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/hi.jsonl` | `a2440c4d1f03e9d45db7caf910ca81770d79e17cc4d45e5e9e57e53abdc5fc03` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-hi.json` | — |
| 1 | kn / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/kn.jsonl` | `87a724a4d60a3125d677234e3ccec9543c01d6406790c96b8198ed25bc702c89` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-kn.json` | — |
| 1 | ml / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/ml.jsonl` | `8013a4ee52854b026f5155f0428d79ae46172cf500cd12218207d46d9a666684` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-ml.json` | — |
| 1 | or / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/or.jsonl` | `63a5cc9274ce6e8f574b9f9c21425631dc0558d860ee06b6c259703361952923` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-or.json` | — |
| 1 | pa / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/pa.jsonl` | `3c7c6cccea3f8c95c2edb7cb24bc5a1fc327a054a4d3334edb0b3ab83472faec` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-pa.json` | — |
| 1 | ta / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/ta.jsonl` | `ff85d86a1dfe48d9e344a0dc432877512b21cd967923965a512468fcdff30c42` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-ta.json` | — |
| 1 | te / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | validated | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/te.jsonl` | `58e2b3c0e54808fa9d6ce69d204d58536b580a51a56dfacb099ac6ce4471935d` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-te.json` | — |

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
