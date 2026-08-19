# Multilingual Agentic Search 2026

Research and submission workspace for the Multilingual Agentic Search Track
(MAST) at FIRE 2026. Systems receive multilingual queries, retrieve evidence
from the fixed English BrowseComp-Plus corpus, and produce concise English
answers.

## Current research state

The retained one-shard development baseline uses
`Qwen/Qwen3-Embedding-8B` at revision
`1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`, native multilingual queries,
and 2,048-token passages with 256-token overlap. Retrieval keeps the top 100
unique documents and at most two passages per document for the next bounded
cross-encoder screen.

This is a reversible, positive-enriched development result—not a full-corpus
or organizer-comparable score. Cross-encoder reranking has not started and the
final holdout remains unopened. See [`experiment.md`](experiment.md) for the
decision ledger and
[`reports/retrieval-baseline-experiment-ledger.md`](reports/retrieval-baseline-experiment-ledger.md)
for the complete sanitized evidence.

## Start here

- [`research/trec-rag-2026-reference-findings.md`](research/trec-rag-2026-reference-findings.md)
  — pinned benchmark facts and the reference-repository comparison.
- [`experiment.md`](experiment.md) — human decision ledger.
- [`reports/experiments/README.md`](reports/experiments/README.md) —
  per-experiment record convention.
- [`submissions/mast-2026/SUBMISSION_LEDGER.md`](submissions/mast-2026/SUBMISSION_LEDGER.md)
  — exact organizer-file control sheet.
- [`docs/runbooks/runpod-retrieval.md`](docs/runbooks/runpod-retrieval.md) —
  verified container, Runpod cost-gate, and teardown procedures.
- [`reports/retrieval-pilot-results.md`](reports/retrieval-pilot-results.md) —
  initial staged-pipeline verification results and limitations.
- [`links.mkd`](links.mkd) — original source links.

Important dates:

- Run submission: **2026-09-15**
- Results declaration: **2026-09-30**
- Working-note deadline: **2026-10-15**

## Local quick start

The retrieval package requires Python 3.12 and uses the committed `uv.lock`.
Install the locked environment, validate the default screening configuration,
and inspect the available commands:

```bash
uv sync --frozen
uv run --frozen mast-retrieval validate-config --config configs/pilot.toml
uv run --frozen mast-retrieval --help
```

The validation command should report `stage=shard_screen`,
`retrieved_unique_docs=200`, and `rerank_unique_docs=100`. Run the local test
suite with:

```bash
uv run --frozen pytest -q
```

The CLI includes source preparation, chunking, translation, embedding,
retrieval-stage orchestration, reporting, reranking, and BM25 controls. Most
non-fixture commands consume private inputs, download pinned models, create
private artifacts, or require GPU/runtime provenance. Read the experiment
ledger and the Runpod runbook before starting one; do not open the holdout or
launch paid infrastructure merely to exercise the CLI.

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
