# Agent Instructions

These instructions are the shared contract for Codex, Claude, and any future
coding agent working in this repository. Keep tool-specific instruction files
linked here instead of duplicating guidance.

## Project phase: experiment

- This is a MAST 2026 research repository in experiment mode. Optimize for
  learning speed and reliable evidence, not production completeness.
- Build the smallest runnable experiment that can answer the current decision.
  Most ideas will be discarded, so avoid speculative frameworks, abstractions,
  migrations, and hardening that do not affect the decision.
- Do not default to broad TDD. Use targeted tests or smoke checks where failure
  would invalidate the result: correctness, leakage, reproducibility, privacy,
  cost controls, cache identity, and organizer-facing formats.
- Pin dataset, corpus, model, prompt, and code revisions that affect results.
  Record the hypothesis, inputs, configuration, artifacts, cost, outcome, and
  retain/reject decision in the experiment records.
- Start with a bounded representative run before an expensive or full run.
  Report expected model/provider calls, cache hits or misses, cost, and artifact
  destinations before starting material external work.

## Cache expensive model work

- Embedding generation and non-streaming LLM calls are cache-aside by default.
  Check the cache before model loading, inference, or a provider call.
- Follow the proven TREC RAGTIME shape: an ignored machine-local
  `fsspec.simplecache` L1 backed by the intentionally public Hugging Face Bucket
  L2. Reuse one storage abstraction with small typed adapters for embeddings
  and LLM responses; do not build separate storage stacks.
- Use project-specific settings named `MAST_HF_BUCKET_ID`,
  `MAST_ARTIFACT_PREFIX`, `MAST_ARTIFACT_CACHE_DIR`, `MAST_CACHE_NAMESPACE`,
  and optional `HF_TOKEN` when cache runtime code is added. Add them to
  `.env.example` and SOPS in the same implementation change, not preemptively.
- Derive a deterministic, versioned, content-addressed key from every
  result-affecting input. For embeddings this includes model ID and revision,
  source text or bytes, preprocessing, pooling/normalization, numerical
  precision, and cache schema. For LLM calls it includes provider/base URL,
  model and revision, messages/prompts, tools, response schema, sampling and
  decoding parameters, relevant provider options, and cache schema.
- Never include API keys, bearer tokens, authorization headers, or unrelated
  transport settings in cache keys, payloads, logs, or errors.
- Store only complete outputs that pass typed/domain validation and retain
  enough provenance to reject mismatched artifacts. Failed, partial,
  interrupted, or malformed outputs are never cache hits.
- A valid L1 hit performs no Hugging Face, model, or provider call. A malformed
  L1 object may be evicted and repaired once from L2; an invalid L2 object is a
  miss and must not be trusted.
- Treat remote cache availability as best effort: preserve valid L1 use and
  allow bounded research to continue on an L2 failure, while reporting cache
  misses or failed writes without leaking private data. Do not start a material
  embedding or LLM batch with caching disabled unless the user explicitly
  accepts the expected recomputation and cost.
- The configured Hugging Face Bucket is intentionally public. Public reads may
  be anonymous; writes may still require `HF_TOKEN`. Keep local caches ignored,
  never store credentials in the bucket, and upload only artifacts whose public
  visibility is acceptable. A user-authorized experiment run may read and write
  its configured cache automatically; it does not authorize publishing
  unrelated artifacts.

## Dependencies and implementation

- Prefer actively maintained libraries with stable public interfaces over
  hand-rolled code. Check maintenance status, current documentation, runtime
  compatibility, and licensing before adding a dependency; pin versions or
  revisions when reproducibility requires it.
- Use maintained packages for storage, serialization, HTTP, retries, model
  clients, and inference. Keep custom code as a thin adapter for project-specific
  identity, validation, and experiment behavior.
- When cache runtime work begins, adapt or extract the TREC RAGTIME
  `ArtifactStore` and typed cache pattern with maintained `huggingface_hub`,
  `fsspec`, and a typed serialization library. Do not copy unrelated RAGTIME
  pipeline code or create a new storage protocol without a demonstrated gap.

## Project records

- Start with [`README.md`](README.md) and the
  [baseline visual](docs/luna-reader-baseline.md).
- Decisions live in [`experiment.md`](experiment.md); detailed evidence lives
  in [`reports/experiments/`](reports/experiments/).
- Organizer files and hashes live in the
  [submission ledger](submissions/mast-2026/SUBMISSION_LEDGER.md).
- Pinned competition facts live in
  [`research/trec-rag-2026-reference-findings.md`](research/trec-rag-2026-reference-findings.md).

## External-action authorization

- Follow the linked
  [external-action authorization policy](instructions/external-action-authorization.md)
  for registry pushes, paid infrastructure, deployments, canaries, and their
  verification. Once the user explicitly approves a precisely bounded
  workflow, carry it through without repeatedly asking for the same approval.

## Repository boundaries

- Keep plaintext queries, raw documents, provider responses, generated answers,
  traces, local caches, and credentials out of Git. Commit only sanitized
  aggregate evidence, reviewed submission candidates, and SOPS ciphertext.
- Write temporarily decrypted queries only under `decrypted-queries/`; filename
  patterns are a secondary backstop and cannot identify arbitrary plaintext.
  Treat `data/`, `cache/`, `outputs/`, `tmp/`, `traces/`,
  `provider-responses/`, and `raw-documents/` as reserved private-artifact
  directory names at any depth.
- Before replacing SOPS placeholders with real credentials, confirm that the
  configured GCP KMS key's decrypt principals and recovery ownership are
  appropriate. Do not assume committed ciphertext still contains placeholders.
- Preserve unrelated user work. Do not publish, deploy, expose services, or
  change bucket visibility without explicit authorization.
