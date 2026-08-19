# Agent Research and Cache Policy Design

## Goal

Give every coding agent one shared repository contract that treats this work as
experimental research, favors maintained libraries, and reuses expensive
embedding and LLM results through a private Hugging Face Bucket-backed cache.

## Scope

This change adds repository instructions only. It does not implement a cache,
add dependencies, change environment variables, contact Hugging Face, or run an
experiment.

## Shared instructions

`AGENTS.md` is the canonical instruction file. `CLAUDE.md` is a relative
symbolic link to `AGENTS.md`, so Codex, Claude, and future agents receive the
same guidance without duplicated text.

The instructions declare the repository to be in experiment mode:

- build the smallest runnable test that can answer the current research
  question;
- do not default to broad TDD, production abstractions, or speculative
  hardening for ideas likely to be discarded;
- retain decision-critical checks for correctness, leakage, reproducibility,
  privacy, cost, and organizer-facing formats;
- record what was tried, what was learned, and why a direction was retained or
  rejected.

For standard capabilities, agents should first use a maintained library with a
stable public interface. Dependencies must be actively maintained, compatible
with the project runtime, and pinned when reproducibility requires it. Custom
code should remain a thin project-specific adapter; hand-rolled storage,
serialization, retry, HTTP, model-client, or cache machinery requires a clear
reason.

## Embedding and LLM cache contract

Future embedding generation and non-streaming LLM calls use the TREC RAGTIME
cache-aside pattern:

1. Check an ignored machine-local `fsspec.simplecache` L1 before doing model or
   provider work.
2. Back L1 with a configured private Hugging Face Bucket as durable shared L2.
3. Derive a versioned, content-addressed identity from every result-affecting
   input: model/provider and revision, input text or bytes, preprocessing,
   prompt/messages/tools/response schema, inference parameters, and cache
   schema version.
4. Exclude credentials, authorization headers, and unrelated transport
   settings from identities, payloads, logs, and errors.
5. Cache only complete outputs that pass domain and schema validation. Failed,
   partial, malformed, or interrupted work is never promoted to a hit.
6. On a valid hit, make no model/provider call. A bad L1 object may be repaired
   once from L2; an invalid L2 object becomes a miss.
7. Treat remote cache availability as best effort: retain valid L1 use and let
   research work continue when L2 is unavailable, while reporting the miss or
   failed write without leaking private data.
8. Keep cache artifacts and bucket access private. Do not commit them, make the
   bucket public, or write live remote artifacts unless the task authorizes the
   relevant run.

When runtime cache code is introduced, it should adapt or extract the maintained
TREC RAGTIME `ArtifactStore`/typed-cache pattern instead of creating an
independent storage design. Its configuration should use project-specific
bucket, prefix, local cache directory, namespace, and optional `HF_TOKEN`
settings added to `.env.example` and SOPS in that implementation change.

## Verification

This instruction-only change is complete when:

- `AGENTS.md` contains the approved research, dependency, and cache policies;
- `CLAUDE.md` is a relative symbolic link whose target is `AGENTS.md`;
- no environment, ciphertext, runtime, or dependency file changes;
- Markdown and whitespace checks pass; and
- the worktree contains only the intended spec and instruction changes.
