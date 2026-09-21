# Multilingual Agentic Search 2026

Research and submission workspace for the Multilingual Agentic Search Track
(MAST) at FIRE 2026. Systems receive multilingual queries, retrieve evidence
from the fixed English BrowseComp-Plus corpus, and produce concise English
answers.

## Current research state

The retained retrieval base uses full-corpus `Qwen/Qwen3-Embedding-8B`
embeddings at revision
`1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`, native multilingual queries,
and 2,048-token passages with 256-token overlap. The current diagnostic
end-to-end path searches the top 500 documents, allows up to eight passages per
document, reranks with the pinned `Qwen/Qwen3-Reranker-0.6B`, and gives the
answer model the best 100 original passages.

Issue #7 did not establish a useful gain from always-on one-shot planning.
Issue #14 did not establish an answer-quality gain from nuggetization, so raw
top-100 RAG remains the research default. A three-case English sanity check
retained evidence-coverage checking only as a future design candidate; it did
not execute follow-up retrieval. These are bounded diagnostic results, not an
organizer-comparable accuracy estimate, and the final holdout remains unopened.
See [`experiment.md`](experiment.md) for the decision ledger and
[`reports/experiments/`](reports/experiments/) for the sanitized evidence.

## Start here

- [`research/trec-rag-2026-reference-findings.md`](research/trec-rag-2026-reference-findings.md)
  — pinned benchmark facts and the reference-repository comparison.
- [`experiment.md`](experiment.md) — human decision ledger.
- [`reports/experiments/README.md`](reports/experiments/README.md) —
  per-experiment record convention.
- [`docs/luna-reader-baseline.md`](docs/luna-reader-baseline.md) — visual map of
  the current single-query baseline and the proposed follow-up arm.
- [`docs/subresearcher-architecture.md`](docs/subresearcher-architecture.md) —
  approved lead-researcher, isolated-reader, and subresearcher architecture,
  with the bounded pilot and test contract.
- [`reports/experiments/mast-luna-reader-baseline-v1/notes.md`](reports/experiments/mast-luna-reader-baseline-v1/notes.md)
  — current single-query Luna baseline method, results, and limitations.
- [`reports/experiments/mast-luna-reader-baseline-v1/manifest.yaml`](reports/experiments/mast-luna-reader-baseline-v1/manifest.yaml)
  — pinned baseline inputs, configuration, artifacts, metrics, and cost.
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

## Supported research runner

Use the package interface for new end-to-end research runs rather than invoking
an experiment script directly:

```bash
uv run --frozen mast-retrieval research preflight \
  --config configs/research/native-control.toml \
  --queries decrypted-queries/development.jsonl \
  --run-dir artifacts/private/runs/native-control-v1

uv run --frozen mast-retrieval research run \
  --config configs/research/native-control.toml \
  --queries decrypted-queries/development.jsonl \
  --run-dir artifacts/private/runs/native-control-v1

uv run --frozen mast-retrieval research summary \
  --run-dir artifacts/private/runs/native-control-v1
```

The initially supported mode is corpus-only `raw_rag`: it searches each
untouched original query once, performs Qwen dense retrieval and reranking, and
uses pinned Sol for the final grounded answer. Document recovery is a separate
future mode with distinct main-researcher, subresearcher, and final-answer
roles. `scripts/run_issue13_raw_rag.py` and
`scripts/run_fixed500_english_regression.py` remain unchanged historical
reproduction harnesses; their code hashes belong to already-recorded
experiments and they are not package interfaces for new runs.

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
