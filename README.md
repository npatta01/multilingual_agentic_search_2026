# Multilingual Agentic Search 2026

Research and submission workspace for the Multilingual Agentic Search Track
(MAST) at FIRE 2026. Systems receive multilingual queries, retrieve evidence
from the fixed English BrowseComp-Plus corpus, and produce concise English
answers.

## Current research state

The final candidate uses native-language, passage-first hybrid retrieval with
the pinned Qwen embedding and reranker models, followed by a persistent
Deep Agents/LangGraph lead, isolated focused researchers, complete-document
readers, and a separate tool-free finalizer. Frozen organizer-valid Global and
Indic artifacts, aggregate run measurements, and checksummed private traces
are retained in the repository and its trace release.

The earlier single-pass Luna reader remains the reviewed baseline. Planning,
nuggetization, and the custom bounded subresearcher controller remain recorded
experiments rather than the final system. Neither structural validation nor
model-reported support establishes answer accuracy; an external comparison
still requires organizer scores. Start with the paper evidence index below for
the exact as-built system and reproduction boundary.

## Start here

- [`docs/paper-evidence/README.md`](docs/paper-evidence/README.md) — durable
  index for the final architecture, prompts, configurations, approach history,
  submissions, traces, examples, and reproduction boundaries needed by a
  future paper or a fresh Codex worktree.
- [`research/trec-rag-2026-reference-findings.md`](research/trec-rag-2026-reference-findings.md)
  — pinned benchmark facts and the reference-repository comparison.
- [`experiment.md`](experiment.md) — human decision ledger.
- [`reports/experiments/README.md`](reports/experiments/README.md) —
  per-experiment record convention.
- [`docs/luna-reader-baseline.md`](docs/luna-reader-baseline.md) — visual map of
  the retained single-query baseline and its proposed follow-up arm.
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

- Extended run submission: **2026-09-25, 23:59 AoE**
- Results declaration: **2026-09-30**
- Camera-ready working notes: **2026-10-15**
- Organizer overview paper: **2026-10-30**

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

## Final agentic runner

The final MAST candidate uses the canonical Deep Agents runner and pinned Luna
configuration. A bounded development run has this shape:

```bash
uv run --frozen python scripts/run_browsecomp_deep_agent.py \
  decrypted-queries/development.jsonl \
  --config configs/browsecomp-deep-agent-luna-spike.yaml \
  --artifact-directory artifacts/private/deep-research-development \
  --output artifacts/private/deep-research-development/answers.jsonl
```

This command requires configured OpenRouter and retrieval-service credentials
and can incur provider cost. Read the full-run record and external-action
policy before launching it. The paper evidence index pins the executed system,
prompts, configuration, traces, and reproduction limits.

## Historical raw-RAG package runner

The older package interface remains available to reproduce the corpus-only
raw-RAG baseline:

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

This historical mode is corpus-only `raw_rag`: it searches each
untouched original query once, performs Qwen dense retrieval and reranking, and
uses pinned Sol for the final grounded answer. It is not the final agentic
candidate. `scripts/run_issue13_raw_rag.py` and
`scripts/run_fixed500_english_regression.py` remain unchanged historical
reproduction harnesses; their code hashes belong to already-recorded
experiments.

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
