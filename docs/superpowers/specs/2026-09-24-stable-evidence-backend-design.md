# Stable evidence backend

Date: 2026-09-24  
Status: proposed for implementation  
Base revision: `425812446c48a9339d76baa1c32a2f3efa37c68f` (`origin/main`)
Upstream reference: `texttron/BrowseComp-Plus@046949032b0328319cc9a02663a759ec601d9402`

## Objective

Run the search agents and evaluation harness from BrowseComp-Plus while using
our verified retrieval and document service. Several agent implementations may
run in parallel without copying or modifying dense retrieval, lexical
retrieval, passage deduplication, reranking, or document access.

This design packages behaviour already represented by the serving contracts:

- native-query dense and lexical passage retrieval;
- passage deduplication and Qwen reranking;
- grouping ranked passages under documents;
- immutable corpus, document, passage, hash, and offset provenance; and
- complete-document access and exact source-window resolution.

It does not claim that an LLM-generated interpretation is supported merely
because it references a real source location. Semantic document interpretation
remains an experimental adapter.

## Decision

Keep one Python distribution, `mast-retrieval`, and add a small
BrowseComp-Plus compatibility adapter. Do not copy BrowseComp-Plus's agents
into the retrieval package, copy our retrieval pipeline into the benchmark
repository, or introduce an agent framework into the stable module.

BrowseComp-Plus already defines the experiment boundary as two model tools:
`search(query)` and `get_document(docid)`. Its OpenAI, Anthropic, Gemini, Qwen,
and other agent implementations access those tools through MCP. The adapter
must implement that existing boundary and hide our retrieval lanes, candidate
depths, deduplication, reranking, grouping, HTTP transport, hashes, and release
validation.

```text
BrowseComp-Plus agents and evaluation (unchanged)
    search(query) / get_document(docid)
                    |
        BrowseComp-Plus MCP adapter
                    |
       POST /search / POST /read
                    |
     MAST retrieval service (unchanged)
 dense + BM25 -> dedupe -> Qwen rerank -> group
```

## Stable interface

The public experiment interface matches BrowseComp-Plus's model-visible MCP
tools. Names, arguments, and result fields are fixed by the upstream benchmark.

```python
def search(query: str) -> list[dict[str, object]]: ...
def get_document(docid: str) -> dict[str, object] | None: ...
```

`search` calls our `/search` endpoint with the untouched query and
`result_documents=k`. It returns one BrowseComp-Plus result per reranked
document:

```python
{"docid": document_id, "snippet": joined_reranked_passages}
```

Our service retrieves and reranks passages first, then groups them by document.
The adapter joins the returned passages for each document in reranker order
and applies the configured benchmark snippet-token limit. It does not rerank
documents again. Our response does not expose a comparable public score, so
the optional BrowseComp-Plus `score` field is omitted rather than fabricated.

The adapter returns the original corpus `document_id` as `docid`. This is
required because BrowseComp-Plus records retrieved document IDs for its
retrieval metrics. Internally, the adapter records the corpus release and
document hash returned with every result.

`get_document` accepts only a `docid` previously returned by `search`, looks up
its recorded immutable identity, and calls `/read` in full-document mode. It
returns `{"docid": document_id, "text": complete_text}`. A missing identity,
release change, or hash mismatch fails explicitly rather than reading an
unbound document.

The caller supplies the untouched original query to `search`. The backend does
not translate, paraphrase, or generate follow-up queries.

## Adapter placement

The adapter lives in this repository because it knows our HTTP identity and
failure contracts. It exposes an MCP server with BrowseComp-Plus's exact tool
names and schemas. An unchanged BrowseComp-Plus agent points at that MCP URL.
The MCP process may be local and inexpensive while `/search` and `/read` point
at RunPod serverless or a persistent Pod.

The adapter supports the benchmark's two normal modes:

- search only, with the benchmark's fixed top-5 and 512-token snippet limit;
- search plus `get_document`, for agents that choose to read complete sources.

The fixed result count and snippet limit belong to the benchmark run config,
not the retrieval profile. Other experiments may launch a separate adapter
with a different fixed `k` without changing retrieval code.

## What remains experimental

Document interpretation is deliberately outside the stable backend:

```python
class DocumentReader(Protocol):
    def read(
        self,
        question: QuestionContext,
        document: FullDocument,
    ) -> EvidencePacket: ...
```

Alternative readers may use the raw `get_document` result, location selection,
an extractive prompt, a private source-only writer, a stronger model, or a
document agent. Reader prompts, model names, semantic claims,
unresolved-topic logic, and claim verification are versioned by each
experiment, not by the retrieval service or compatibility adapter.

BrowseComp-Plus's existing single-agent implementations and our focused
researcher implementations may change independently. Neither accesses
retrieval model objects or `/read` transport details.

## Configuration and reproducibility

Search profiles remain server-owned and versioned. The compatibility adapter
selects a named profile and overrides only `result_documents` with the fixed
BrowseComp-Plus `k`. Every trace records the upstream BrowseComp-Plus revision,
profile, effective options, config fingerprint, adapter revision, fixed `k`,
snippet limit, whether `get_document` was enabled, and tool-call counts.

The package records, but does not own, experiment budgets and model costs.
Network retries and request deadlines belong to the HTTP adapter. Agent search
budgets, reader call budgets, and stopping decisions belong to the experiment.

No credentials, plaintext benchmark questions, documents, responses, or traces
enter Git. Cache identity continues to include every result-affecting input.

## Failure contract

The adapter maps typed service failures without hiding their category:

- invalid caller input;
- immutable identity or provenance mismatch;
- retryable transport or dependency failure; and
- non-retryable service or response validation failure.

The backend never returns a partially verified document as complete. Search
may return an underfilled result because underfill is already explicit in the
serving contract. `get_document` returns no document if immutable identity
validation fails.

Reader failure is not converted into a retrieval failure. Experiments decide
whether to try another reader, continue with earlier evidence, or finalize best
effort.

## Verification

The stable module is accepted when:

1. A frozen native query sent through the compatibility adapter produces the
   same ordered document and passage identities as a direct `/search` call.
2. Candidate retrieval, passage deduplication, reranking, and grouping remain
   covered by existing service tests.
3. `get_document` returns the complete text for a preceding result and rejects
   an unknown ID, stale release, conflicting hash, and malformed service reply.
4. The MCP tools have the names, arguments, result keys, and descriptions
   expected by BrowseComp-Plus.
5. A saved BrowseComp-Plus client request can exercise search-only and
   search-plus-document flows against a fake retrieval service with no model,
   GPU, or network call.
6. One bounded live query records document IDs that the unmodified
   BrowseComp-Plus trajectory parser and evaluator can consume.

No paid provider or GPU run is required for interface acceptance. One existing
serverless search/read smoke may be replayed afterward to validate deployment
compatibility, under its existing authorization and cost gate.

## Migration and parallel work

Implementation starts from clean `origin/main`. It reuses the existing serving
contracts and service rather than moving the whole retrieval codebase.

Existing experiments continue to work. New BrowseComp-Plus experiments reuse
the upstream agents and point them at the compatibility MCP URL. Our agentic
branches call the same retrieval HTTP contracts through their own tools.
Historical scripts remain historical; they are not rewritten unless an active
experiment needs them.

The initial implementation does not package lead coordination, focused
research, finalization, ledgers, compaction, or prompt templates. Those are the
variables the parallel experiments are intended to compare.
