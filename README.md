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
`decrypted-queries/` directory; extension-independent filename rules provide a
fail-safe for query exports elsewhere. Track only sanitized aggregate evidence
and deliberately reviewed organizer files.

## Environment and shared secrets

`.env.example` lists supported variable names without credentials. Shared values
are committed only as `config/secrets.sops.env`, encrypted by the GCP KMS key in
`.sops.yaml`. Google Application Default Credentials must have access to that
key; GCP credentials do not belong in this repository or dotenv file.

Materialize an ignored local environment and verify its ignore rule:

```bash
sops decrypt --output .env config/secrets.sops.env
git check-ignore .env
```

The initial decrypted values are visibly non-operational replacement markers.
Add or replace real shared values only through SOPS:

```bash
sops config/secrets.sops.env
sops decrypt --output .env config/secrets.sops.env
```

Never print decrypted values or commit `.env`/`.env.local`.
