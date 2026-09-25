# Stable evidence backend

Date: 2026-09-24  
Status: proposed for implementation  
Base revision: `425812446c48a9339d76baa1c32a2f3efa37c68f` (`origin/main`)

## Objective

Let several research implementations run in parallel while sharing one verified
search and document-access module. Experiments may replace their controller,
agent framework, prompts, memory, compaction, delegation, stopping policy, and
answer writer without copying or modifying retrieval infrastructure.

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

Keep one Python distribution, `mast-retrieval`, and add a small public evidence
interface inside it. Do not create another repository, copy the retrieval
pipeline into each experiment, or introduce an agent framework into the stable
module.

The module is deep: callers learn three operations while the implementation
hides retrieval lanes, candidate depths, deduplication, reranking, grouping,
HTTP transport, retries, pagination, hashes, offsets, and release validation.

```text
stable evidence backend
    search(native query) -> ranked documents and passages
    read(document reference) -> complete immutable document
    resolve(document, locations) -> exact citable source windows
                         |
          +--------------+----------------+
          |              |                |
    multi-agent      compacting       other research
    controller       single agent     implementations
```

## Stable interface

The public interface consists of one protocol and immutable data contracts.
Names below are illustrative; the implementation plan may adjust names without
changing their meaning.

```python
class EvidenceBackend(Protocol):
    def search(self, query: str, options: SearchOptions) -> SearchResults: ...
    def read(self, document: DocumentRef) -> FullDocument: ...
    def resolve(
        self,
        document: FullDocument,
        locations: Sequence[SourceLocation],
    ) -> tuple[EvidenceWindow, ...]: ...
```

`SearchResults` preserves the current server response information needed by an
experiment: corpus release, configuration fingerprint, effective options,
underfill status, timings, ranked documents, and ranked passages. Each result
contains immutable document and passage identity, hashes, and offsets.

`DocumentRef` is constructed from a search result. It contains the corpus
release, document ID, and document hash. A caller cannot request a document by
an unbound ID alone.

`FullDocument` contains the verified complete text and its immutable identity.
The backend follows pagination internally when required. Cursors are a
transport detail and never enter the public interface.

`SourceLocation` is an offset range bound to a `FullDocument` identity.
`EvidenceWindow` contains the exact original source text, start and end
offsets, and document identity. Resolution is deterministic and makes no model
call.

The caller supplies the untouched original query to `search`. The backend does
not translate, paraphrase, or generate follow-up queries.

## Adapters

Two adapters make the seam real:

1. An in-process adapter around `RetrievalService`, used by offline tests and
   local experiments.
2. An HTTP adapter around the existing `/search` and `/read` contracts, used by
   RunPod serverless or a persistent Pod.

Both adapters return the same public contracts and pass the same contract test
suite. The existing serving request and response models remain the wire
protocol; the new interface is a caller-facing projection rather than a second
HTTP protocol.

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

Alternative readers may use location selection, an extractive prompt, a
private source-only writer, a stronger model, or a document agent. Their output
must cite `EvidenceWindow` identities from the stable backend. Reader prompts,
model names, semantic claims, unresolved-topic logic, and claim verification
are versioned by each experiment, not by the evidence backend.

Lead and focused-researcher implementations consume `EvidencePacket` and may
change independently. They cannot access transport cursors, retrieval model
objects, or unverified document text through the stable interface.

## Configuration and reproducibility

Search profiles remain server-owned and versioned. An experiment selects a
named profile and may set only the bounded options already supported by
`SearchOptionsRequest`. Every result records the effective options and config
fingerprint so two experimental controllers can prove they used identical
retrieval.

The package records, but does not own, experiment budgets and model costs.
Network retries and request deadlines belong to the HTTP adapter. Agent search
budgets, reader call budgets, and stopping decisions belong to the experiment.

No credentials, plaintext benchmark questions, documents, responses, or traces
enter Git. Cache identity continues to include every result-affecting input.

## Failure contract

The interface exposes typed failures in four categories:

- invalid caller input;
- immutable identity or provenance mismatch;
- retryable transport or dependency failure; and
- non-retryable service or response validation failure.

The backend never returns a partially verified document as complete. Search
may return a typed underfilled result because underfill is already explicit in
the serving contract. A failed `resolve` returns no windows.

Reader failure is not converted into a retrieval failure. Experiments decide
whether to try another reader, continue with earlier evidence, or finalize best
effort.

## Verification

The stable module is accepted when:

1. A frozen native query produces identical ordered document and passage
   identities through the in-process and HTTP adapters.
2. Candidate retrieval, passage deduplication, reranking, and grouping remain
   covered by existing service tests.
3. `read` reconstructs the complete document and verifies corpus release,
   document ID, document hash, and byte-for-byte content identity.
4. `resolve` returns exact substrings at the declared offsets and rejects stale,
   cross-document, overlapping-invalid, or out-of-range locations.
5. The wheel exposes only the intended evidence interface; importing it does
   not import OpenRouter, reader prompts, controllers, or agent frameworks.
6. A small fake backend can drive two different experimental controllers in
   tests without either importing serving implementation details.

No paid provider or GPU run is required for interface acceptance. One existing
serverless search/read smoke may be replayed afterward to validate deployment
compatibility, under its existing authorization and cost gate.

## Migration and parallel work

Implementation starts from clean `origin/main`. It reuses the existing serving
contracts and service rather than moving the whole retrieval codebase.

Existing experiments continue to work during migration. New experimental
branches depend only on the stable evidence interface and their own
`DocumentReader` and controller adapters. Historical scripts remain historical;
they are not rewritten unless an active experiment needs them.

The initial implementation does not package lead coordination, focused
research, finalization, ledgers, compaction, or prompt templates. Those are the
variables the parallel experiments are intended to compare.
