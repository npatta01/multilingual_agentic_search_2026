# Research Runner Interface Design

Date: 2026-09-07
Status: approved 2026-09-08

## Purpose

Replace direct use of large experiment scripts with one supported research
module and one command-line interface. The interface must run the frozen
corpus-only RAG path first, select either one language or explicit query IDs,
and leave room for the existing document-recovery implementation without
making callers understand its internals.

The first supported use is English. The interface must not embed English-only
assumptions that would force another interface when non-English query selection
begins.

## Non-goals

- Redesign retrieval, reranking, answer generation, or evidence semantics.
- Promote agentic recovery over raw RAG.
- Add translation, BM25, lexical fusion, live-web retrieval, or parametric
  knowledge.
- Open the final holdout or create a new benchmark estimate.
- Move plaintext queries, raw documents, provider responses, or generated
  answers into Git.
- Replace model-runtime or artifact-storage implementations that already work.
- Put a model-spend limit in the research configuration interface. Usage and
  cost remain measured result fields.

## Design principles

The new research module is a deep module. Callers provide a configuration, a
private query source, and a private run location. The module owns selection,
validation, retrieval, reranking, answer generation, optional document
recovery, checkpoints, resumability, and result assembly.

Experiment scripts are adapters at the module seam, not alternative pipeline
implementations. The Python interface and CLI cross the same seam and return
the same result contract.

## Public Python interface

The supported Python surface is:

```python
from pathlib import Path

from mast_retrieval.research import ResearchRunner


runner = ResearchRunner.from_config(
    Path("configs/research/native-control.toml")
)
runner.preflight(
    query_source=Path("decrypted-queries/development.json"),
    run_dir=Path("artifacts/private/runs/native-control-v1"),
)
result = runner.run(
    query_source=Path("decrypted-queries/development.json"),
    run_dir=Path("artifacts/private/runs/native-control-v1"),
)
```

`ResearchRunner.from_config(path)` loads and validates the complete policy.
`preflight(...)` freezes result-affecting identities and performs no model
inference. `run(...)` requires a matching preflight and returns one
`ResearchRunResult`.

The caller does not pass query text, language, model objects, caches, provider
clients, retrieval depths, prompts, or budgets to `run`. Those details come
from the validated configuration or internal runtime adapters.

Test-only dependency substitution is available through an internal constructor,
not an additional public interface.

## Result contract

`ResearchRunResult` contains:

```python
class ResearchCaseResult(msgspec.Struct, frozen=True):
    qid: str
    answer: str
    citations: tuple[str, ...]
    evidence_status: Literal["supported", "partial", "best_effort"]
    unresolved_needs: tuple[str, ...]
    searches: tuple[SearchAudit, ...]
    documents_read: tuple[DocumentAudit, ...]
    usage: ResearchUsage


class ResearchRunResult(msgspec.Struct, frozen=True):
    schema: Literal["mast-research-result-v1"]
    run_id: str
    cases: tuple[ResearchCaseResult, ...]
    usage: ResearchUsage
    frozen_manifest_sha256: str
```

`SearchAudit` records query hashes and retrieval provenance; tracked summaries
must not contain plaintext queries. `DocumentAudit` records corpus document IDs,
selection stage, and whether extraction yielded an accepted fact. `ResearchUsage`
records calls, tokens, latency, measured model cost, searches, and documents.

Every selected query produces a `ResearchCaseResult`. An unresolved case still
returns the best corpus-grounded answer wording plus a visible evidence status;
it is not silently dropped.

## Command-line interface

The installed `mast-retrieval` command gains one `research` command group:

```bash
mast-retrieval research preflight \
  --config configs/research/native-control.toml \
  --queries decrypted-queries/development.json \
  --run-dir artifacts/private/runs/native-control-v1

mast-retrieval research run \
  --config configs/research/native-control.toml \
  --queries decrypted-queries/development.json \
  --run-dir artifacts/private/runs/native-control-v1

mast-retrieval research summary \
  --run-dir artifacts/private/runs/native-control-v1
```

The CLI is a thin adapter over `ResearchRunner`. It does not import experiment
scripts or reproduce orchestration logic. `summary` reads completed artifacts
without loading models or requiring provider credentials.

## Configuration interface

The initial tracked configuration is:

```toml
schema = "mast-research-v1"
mode = "raw_rag"

[queries]
language = "en"

[retrieval]
original_query_required = true
candidate_documents = 500
passages_per_document = 8

[models]
embedding = "Qwen/Qwen3-Embedding-8B"
embedding_revision = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
reranker = "Qwen/Qwen3-Reranker-0.6B"
reranker_revision = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
answer = "openai/gpt-5.6-sol-20260709"

[reranking]
candidate_passages = 500
answer_passages = 100

[answer]
language = "en"
require_citations = true
always_return_answer = true
allow_live_web = false
allow_parametric_knowledge = false

[artifacts]
private = true
index_inputs = "artifacts/private/research-input/index-inputs.json"
```

`[queries]` accepts exactly one selector:

```toml
[queries]
language = "en"
```

or:

```toml
[queries]
qids = ["en-354", "en-58", "en-174"]
```

The selector operates on the private query source supplied at runtime. Query
text is never placed in tracked configuration. Query language is derived from
the query ID prefix after selection; callers do not supply it separately for
each request.

`mode = "raw_rag"` is the default and first implemented mode. A later
`mode = "document_recovery"` configuration may activate the existing bounded
recovery policy with a `[recovery]` table. The raw-RAG mode rejects a recovery
table so unused settings cannot silently affect identity.

Unknown keys, duplicate query IDs, an empty query selection, mismatched query
prefixes under a language selector, non-pinned model revisions, non-private
artifact configuration, a missing or non-private index-input manifest,
live-web access, and parametric knowledge are validation errors. The
`index_inputs` path names the existing private seven-shard manifest; callers do
not pass it separately to `run`.

## Raw-RAG execution flow

For every selected query, the runner:

1. Loads the query from the private source and verifies its qid-derived
   language.
2. Searches the untouched original query at least once.
3. Retrieves passage candidates with pinned Qwen3-Embedding-8B embeddings.
4. Groups candidates into exactly the configured top 500 distinct documents,
   retaining up to eight passages per document.
5. Reranks the configured 500 passages with pinned Qwen3-Reranker-0.6B.
6. Sends the best 100 original passages to the answer model.
7. Validates that cited handles exist in the supplied evidence.
8. Writes private semantic artifacts and a sanitized aggregate summary.

The answer model produces English output regardless of source-query language.
It may reason only from supplied corpus evidence. Model memory is not treated as
evidence and no external web tool is available.

The model roles are intentionally separate. The raw-RAG control makes no LLM
planning or query-generation calls: Qwen performs retrieval/reranking and the
pinned Sol model performs the single grounded answer-generation call. Adding
document recovery does not change the raw-RAG answer model.

## Optional document-recovery mode

Document recovery remains outside the first extraction milestone but uses the
same external interface and result contract when migrated. Internally it adds:

- a main-researcher requirement ledger;
- one unresolved need per subresearcher assignment;
- assignment-only worker context with grounded anchors;
- focused corpus retrieval and reranking;
- at most five document reads per search;
- isolated fact extraction and reflection; and
- compact evidence packets returned to the main researcher.

The complete original question stays with the main researcher. Workers do not
receive unrelated requirements or raw context accumulated by other workers.
Previously read documents may be re-extracted for a different requirement.
Parametric fallback is not a recovery adapter and is not part of this interface.

Recovery has two independently configurable researcher roles even when both
initially use the same pinned Luna revision:

```toml
[recovery.models]
main_researcher = "openai/gpt-5.6-luna-20260709"
subresearcher = "openai/gpt-5.6-luna-20260709"
```

The main researcher receives the complete original question, maintains the
requirement ledger, delegates one unresolved need at a time, merges returned
evidence packets, and decides whether more research is useful. A subresearcher
receives only its delegated need, grounded anchors, prior-attempt summary, and
remaining budget. It performs focused corpus searches, reads documents,
extracts supported facts, reflects within its bounded assignment, and returns
an evidence packet that includes the searches attempted, documents read,
accepted facts, contradictions, and unresolved points.

The main researcher does not write the submitted answer. After research stops,
the pinned Sol answer model receives the curated corpus-grounded evidence and
produces the cited final answer. Main and subresearcher configuration fields,
prompt identities, caches, usage, and audit records remain distinct so either
role can be evaluated or changed independently later.

## Artifact and privacy contract

The run directory must resolve beneath a configured ignored private artifact
root, contain no symlink escape, and be unique to one immutable run identity.
Preflight records hashes for the configuration, private query source, selected
query IDs, corpus, passages, embeddings, models, prompts, and code revision.

Private artifacts may contain queries, answers, cited facts, and traces.
Tracked summaries contain only qids, hashes, aggregate counts, timings, usage,
cost, and status labels. Credentials, authorization headers, and plaintext
queries never enter cache keys, manifests, logs, or tracked reports.

LLM and embedding calls continue using the existing cache-aside L1/private-HF
L2 storage contract. Invalid, partial, interrupted, or provenance-mismatched
cache objects are misses.

## Failure and resume behavior

- `preflight` fails before inference on invalid configuration, selection,
  privacy path, missing pinned artifacts, or identity mismatch.
- `run` refuses to start without a byte-identical preflight identity.
- Completed cases are immutable and skipped on resume after their result hashes
  validate.
- A provider or GPU failure preserves completed cases and never converts a
  partial output into a cache hit.
- Citation validation failure gets one bounded structured-output repair. If the
  repair fails, the case returns a conservative `best_effort` result without
  invented citations.
- `summary` reports incomplete cases distinctly from completed best-effort
  cases.

## Migration

Migration is incremental and behavior-preserving:

1. Add configuration and result contracts under `mast_retrieval.research`.
2. Extract raw-RAG orchestration from `scripts/run_issue13_raw_rag.py` behind
   `ResearchRunner`, retaining its cache and validation implementations.
3. Add the `mast-retrieval research` CLI adapter.
4. Prove output and evidence-hash equivalence on saved English fixtures.
5. Direct new runs to the supported interface while leaving historical scripts
   byte-stable for reproduction of their recorded code identities.
6. Migrate fixed-500 document recovery behind the same interface in a separate
   change, with its own equivalence tests.

The 3,000-line experiment runners are not imported by the package. Reusable
implementation moves into focused package modules; historical scripts remain
readable only for reproducing already-recorded experiments.

## Verification

The implementation must prove through the public interface:

- language selection and explicit-qid selection are mutually exclusive and
  deterministic;
- the original query is searched byte-for-byte unchanged;
- retrieval and reranking depths match configuration;
- unknown or unsupported policy keys fail closed;
- raw-RAG answers can cite only supplied passage handles;
- parametric and live-web paths cannot be enabled;
- preflight identity changes when any result-affecting setting changes;
- private paths and tracked summaries respect the repository privacy contract;
- interrupted runs resume without recomputing validated completed cases;
- saved English fixtures retain answer/evidence hashes through migration; and
- the CLI and Python interface produce the same result schema.

After those gates pass, one bounded English smoke verifies the new interface
before any non-English control run.
