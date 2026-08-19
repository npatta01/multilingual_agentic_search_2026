# Agent Research and Cache Policy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give all coding agents one shared contract for experiment-mode research, maintained-library use, and private Hugging Face Bucket-backed caching of embedding and LLM work.

**Architecture:** `AGENTS.md` is the only source of repository-agent instructions. `CLAUDE.md` is a relative symbolic link to it so agent-specific guidance cannot drift. This change documents the future cache contract without adding runtime cache code, dependencies, environment variables, or remote operations.

**Tech Stack:** Markdown, Git symbolic links, POSIX shell verification

## Global Constraints

- This is an instruction-only change; do not add runtime cache code, dependencies, environment variables, or cloud resources.
- Treat the repository as experiment-mode research: prefer the smallest runnable decision test over broad TDD or production hardening.
- Preserve decision-critical correctness, leakage, reproducibility, privacy, cost, cache-identity, and organizer-format checks.
- Embedding generation and non-streaming LLM calls use a private Hugging Face Bucket L2 behind an ignored `fsspec.simplecache` L1 when runtime code is introduced.
- Cache identities include every result-affecting input and exclude credentials and unrelated transport settings.
- Cache only complete validated outputs; cache failures remain best effort and do not corrupt results.
- Prefer actively maintained libraries and thin project-specific adapters over hand-rolled infrastructure.
- `CLAUDE.md` must be a relative symbolic link whose exact target is `AGENTS.md`.

---

### Task 1: Add the shared agent contract

**Files:**
- Create: `AGENTS.md`
- Create: `CLAUDE.md` as a symbolic link to `AGENTS.md`
- Test: shell contract checks only; this repository has no runtime package or test suite

**Interfaces:**
- Consumes: the approved design in `docs/superpowers/specs/2026-08-14-agent-research-cache-policy-design.md`
- Produces: canonical repository instructions at `AGENTS.md`; Claude-compatible alias at `CLAUDE.md`

- [ ] **Step 1: Run the missing-contract check**

Run:

```bash
(
  set -euo pipefail
  test -f AGENTS.md
  test -L CLAUDE.md
  test "$(readlink CLAUDE.md)" = AGENTS.md
)
```

Expected: exit 1 because neither file exists yet.

- [ ] **Step 2: Create the canonical instruction file**

Create `AGENTS.md` with this exact content:

```markdown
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
  `fsspec.simplecache` L1 backed by a private Hugging Face Bucket L2. Reuse one
  storage abstraction with small typed adapters for embeddings and LLM
  responses; do not build separate storage stacks.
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
- Keep the bucket private and local caches ignored. A user-authorized experiment
  run may read and write its configured private cache automatically; it does
  not authorize publishing the bucket or unrelated artifacts.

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

## Repository boundaries

- Follow `README.md`, `experiment.md`, `reports/experiments/README.md`, and
  `submissions/mast-2026/SUBMISSION_LEDGER.md` for the current research,
  privacy, experiment, and submission contracts.
- Keep plaintext queries, raw documents, provider responses, generated answers,
  traces, local caches, and credentials out of Git. Commit only sanitized
  aggregate evidence, reviewed submission candidates, and SOPS ciphertext.
- Preserve unrelated user work. Do not publish, deploy, expose services, or
  make a private bucket public without explicit authorization.
```

- [ ] **Step 3: Create the Claude instruction link**

Run:

```bash
ln -s AGENTS.md CLAUDE.md
```

Expected: `CLAUDE.md` is a relative symbolic link to the canonical instructions.

- [ ] **Step 4: Verify the instruction and link contracts**

Run:

```bash
(
  set -euo pipefail

  test -f AGENTS.md
  test -L CLAUDE.md
  test "$(readlink CLAUDE.md)" = AGENTS.md
  test -f CLAUDE.md

  rg -q '^## Project phase: experiment$' AGENTS.md
  rg -q 'Do not default to broad TDD' AGENTS.md
  rg -q '^## Cache expensive model work$' AGENTS.md
  rg -q 'Embedding generation and non-streaming LLM calls are cache-aside by default' AGENTS.md
  rg -q '`fsspec\.simplecache` L1 backed by a private Hugging Face Bucket L2' AGENTS.md
  rg -q 'Do not start a material' AGENTS.md
  rg -q '^## Dependencies and implementation$' AGENTS.md
  rg -q 'Prefer actively maintained libraries' AGENTS.md

  git diff --check
  test -z "$(git diff HEAD --name-only -- .env.example .sops.yaml config/secrets.sops.env pyproject.toml uv.lock)"
)
```

Expected: exit 0. Both agents read the same policy, all required instructions are present, and no environment, SOPS, or dependency file changed.

- [ ] **Step 5: Review and commit only the instruction files**

Run:

```bash
git status --short
git diff -- AGENTS.md CLAUDE.md
git diff --check
git add AGENTS.md CLAUDE.md
git diff --cached --check
git commit -m "docs: add agent research and cache policy"
git status -sb
```

Expected: the commit contains only `AGENTS.md` and the `CLAUDE.md` symbolic link. The branch is clean and ahead of its upstream until the approved changes are pushed to the existing draft PR.
