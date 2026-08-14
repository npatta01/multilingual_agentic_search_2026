# Multilingual Agentic Search 2026

Research and submission workspace for the Multilingual Agentic Search Track
(MAST) at FIRE 2026. Systems receive multilingual queries, retrieve evidence
from the fixed English BrowseComp-Plus corpus, and produce concise English
answers.

## Start here

- [`research/trec-rag-2026-reference-findings.md`](research/trec-rag-2026-reference-findings.md)
  — pinned benchmark facts and the reference-repository comparison.
- [`experiment.md`](experiment.md) — human decision ledger.
- [`reports/experiments/README.md`](reports/experiments/README.md) —
  per-experiment record convention.
- [`submissions/mast-2026/SUBMISSION_LEDGER.md`](submissions/mast-2026/SUBMISSION_LEDGER.md)
  — exact organizer-file control sheet.
- [`links.mkd`](links.mkd) — original source links.

Important dates:

- Run submission: **2026-09-15**
- Results declaration: **2026-09-30**
- Working-note deadline: **2026-10-15**

## Private artifact boundary

Do not commit decrypted benchmark queries, prompt/event traces containing them,
raw document text, provider responses, generated answers, caches, or debug
bundles. Keep any temporarily decrypted query exports under the ignored
`decrypted-queries/` directory. Filename rules are only a secondary backstop;
they cannot identify plaintext stored under an arbitrary name. Directory names
`data/`, `cache/`, `outputs/`, `tmp/`, `traces/`, `provider-responses/`, and
`raw-documents/` are reserved for private artifacts and ignored at any depth.
Store sanitized aggregate evidence directly in an experiment record under a
descriptive name, not beneath those reserved directories. Track only sanitized
aggregate evidence and deliberately reviewed organizer files.

## Environment and shared secrets

`.env.example` lists supported variable names without credentials. Shared values
are committed only as `config/secrets.sops.env`, encrypted by the GCP KMS key in
`.sops.yaml`. Google Application Default Credentials must have access to that
key; GCP credentials do not belong in this repository or dotenv file. Plaintext
dotenv files under `config/` are ignored; only `*.sops.env` ciphertext remains
trackable there.

Materialize an ignored local environment and verify its ignore rule:

```bash
sops decrypt --output .env config/secrets.sops.env
git check-ignore .env
```

At scaffold creation, the decrypted values were visibly non-operational
replacement markers. Do not infer the current contents from that historical
fact; treat every committed ciphertext file as sensitive. Add or replace real
shared values only through SOPS:

```bash
sops config/secrets.sops.env
sops decrypt --output .env config/secrets.sops.env
```

Never print decrypted values or commit `.env`/`.env.local`.

This scaffold intentionally uses one GCP KMS recipient. Before storing real
shared credentials, confirm that its decrypt principals and key
ownership/recovery policy meet the team's needs.
