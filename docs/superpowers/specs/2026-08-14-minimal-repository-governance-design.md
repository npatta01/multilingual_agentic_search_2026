# Minimal repository governance design

**Date:** 2026-08-14

**Status:** Approved for implementation

**Scope:** Experiment records, submission control, environment templates, and
GCP KMS-backed SOPS secrets only

## Objective

Give the MAST 2026 project a small, durable control plane before implementation
and experiments begin. Reuse the proven ideas from `npatta01/trec_rag_2026`
without copying its mature pipeline, validators, reports, or accumulated project
history.

The scaffold must make four things easy to answer:

1. What experiment was run, against which pinned data, and what was learned?
2. Which runs are candidates for each MAST track and language?
3. Which exact file was submitted, validated, and accepted?
4. Where do local and shared credentials live without entering plaintext Git
   history?

The source research is
[`research/trec-rag-2026-reference-findings.md`](../../../research/trec-rag-2026-reference-findings.md).

## Chosen approach

Implement a document-and-template scaffold. Do not add an experiment-index
generator, dataset downloader, submission validator, pipeline code, package
configuration, or test framework in this pass.

This is intentionally smaller than the reference repository. It preserves the
reference's useful boundaries—source experiment records, a human decision
ledger, and a separate immutable submission ledger—while deferring automation
until real records exist and their stable schema is known.

## Repository structure

### Project orientation

Update `README.md` with:

- links to the captured benchmark research, experiment history, experiment
  record convention, and submission ledger;
- the 2026-09-15 run deadline and 2026-10-15 working-note deadline;
- a warning that decrypted queries, prompt traces containing them, raw document
  text, generated answers, and debug bundles remain private;
- the commands for decrypting the committed SOPS dotenv file into the ignored
  local `.env`.

Keep `links.mkd` unchanged in this pass. The research note supplies the annotated
and pinned source inventory.

### Experiment records

Create `experiment.md` as the human decision ledger. It will contain:

- the currently retained configuration, initially “none”;
- a chronology table for merged experiment evidence;
- a separate active/unmerged section;
- tried, learned, rejected, and retained summaries;
- the next decision-facing action.

Create `reports/experiments/README.md` to define the convention that each real
experiment lives at `reports/experiments/<experiment_id>/` and remains the source
of truth. Stable IDs are append-only: a materially different configuration gets
a new ID rather than overwriting a prior record.

Create `reports/experiments/_template/manifest.yaml` with these sections:

- `experiment`: ID, date, status, track, languages, and hypothesis;
- `data`: query and corpus dataset IDs, pinned revisions, configs, and counts;
- `system`: retriever, model, reasoning/agent strategy, and config path;
- `artifacts`: local output directory and optional submission-candidate path;
- `metrics`: retrieval recall, answer accuracy, and search-turn efficiency;
- `cost`: model and compute costs when known;
- `decision`: outcome and evidence;
- `privacy`: explicit booleans showing that plaintext queries, raw document
  text, provider responses, and generated answers were not committed.

Create `reports/experiments/_template/notes.md` with short sections for summary,
method, results, observations, limitations, decision, and artifact locations.
No empty `metrics.json` or generated CSV index will be added.

### Submission ledger

Create `submissions/mast-2026/SUBMISSION_LEDGER.md` as the control sheet for
organizer-facing JSONL files. It will have separate Multilingual and Indic
tables with these columns:

- priority;
- language/config;
- run ID;
- status;
- exact upload file;
- SHA-256;
- row count;
- validation evidence;
- portal receipt.

Only entered languages and concrete candidate runs get rows; the repository will
not pre-create 72 empty language/run slots. Status values are `candidate`,
`validated`, `submitted`, `accepted`, and `rejected`.

The ledger will record the organizer limit of three files per language and keep
the released-query-ID ambiguity explicit: the current releases use string IDs
such as `hi-798`, while the website example shows a numeric `query_id`.

Once an artifact is marked `accepted`, its bytes are immutable. Later work may
link it, hash it, and evaluate a copy, but must not regenerate, normalize,
reformat, or overwrite the accepted file.

## Environment and secrets

### Plaintext template and ignored files

Create `.env.example` with blank, non-secret values for:

- `HF_TOKEN`;
- `OPENROUTER_API_KEY`;
- `RUNPOD_API_KEY`.

These names establish an inventory, not a provider commitment. Public dataset
IDs and revisions belong in tracked manifests, not in the secret file.

Create `.gitignore` entries for:

- `.env` and `.env.local`;
- plaintext `config/*.env` files, while keeping `config/*.sops.env` ciphertext
  trackable;
- `.venv/` and tool caches;
- `data/`, `cache/`, `outputs/`, and temporary directories;
- the fixed `decrypted-queries/` directory plus secondary filename backstops
  for decrypted-query files;
- prompt/event traces, provider responses, and raw-document artifacts;
- logs and Python cache files.

Ignore rules must not hide `submissions/`, tracked experiment manifests, or
sanitized aggregate metrics.

### Committed SOPS ciphertext

Create `.sops.yaml` with a single narrow creation rule:

```yaml
creation_rules:
  - path_regex: ^config/secrets\.sops\.env$
    gcp_kms: projects/np-public-training/locations/global/keyRings/sops/cryptoKeys/sops-key
```

The selected GCP KMS key was verified to exist with purpose
`ENCRYPT_DECRYPT` and an enabled primary version. SOPS authenticates through
Google Application Default Credentials; GCP credentials must never be stored in
the dotenv file they are needed to decrypt.

Create and commit `config/secrets.sops.env` encrypted by that rule. No plaintext
dotenv currently exists in either the linked worktree or its shared checkout,
so the initial ciphertext contains only clearly documented placeholder values
for the three names in `.env.example`. It must not copy credentials from another
repository.

Document these operations:

```bash
sops decrypt --output .env config/secrets.sops.env
git check-ignore .env
sops config/secrets.sops.env
```

The first command materializes an ignored local dotenv file. The last command is
the only supported way to add or replace shared credential values. The encrypted
file may be committed; `.env`, `.env.local`, GCP credential files, and decrypted
output may not.

## Error handling and safety

- SOPS encryption or decryption must fail closed when Application Default
  Credentials lack permission or the GCP KMS key is unavailable.
- Implementation must never print decrypted values, ciphertext-derived
  plaintext, bearer tokens, or provider responses.
- A failed decrypt must not leave a partially written tracked file.
- Placeholder credentials must be visibly non-operational after decryption.
- Query decryption is outside this scaffold. The public benchmark canary is not
  an operational secret, and its presence does not permit committing plaintext
  queries.
- Submission rows must remain incomplete rather than inventing hashes, counts,
  organizer identifiers, or portal timestamps.

## Verification

Before handoff:

1. Run `git diff --check`.
2. Confirm the research and local Markdown links resolve.
3. Confirm `git check-ignore .env .env.local` succeeds.
4. Confirm representative decrypted-query, cache, output, and trace paths are
   ignored while submission, experiment-template, and SOPS ciphertext paths are
   not. Confirm representative plaintext `config/*.env` files are ignored.
5. Confirm `.env.example` contains names/placeholders only.
6. Confirm `config/secrets.sops.env` contains SOPS metadata and no plaintext
   placeholder values.
7. Decrypt the committed ciphertext to a temporary file, compare only its
   variable names and placeholder markers with `.env.example`, and remove the
   temporary plaintext immediately.
8. Scan tracked changes, including `config/` and agent instruction files, for
   likely bearer tokens, private keys, plaintext query payloads, raw document
   text, and provider responses.
9. Confirm the ledger records the three-files-per-language cap, accepted-file
   immutability, and the unresolved query-ID contract.

No live dataset download, model call, GPU job, submission upload, cloud-resource
creation, or public deployment is part of this work.
