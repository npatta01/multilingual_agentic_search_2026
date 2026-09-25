# V22 Thin Controller Evidence Repair Design

Date: 2026-09-21
Status: approved by the user's instruction to implement the Astra-reviewed repairs

## Objective

Make the thin multilingual controller preserve coherent evidence, compare
competing candidates explicitly, stop for an explainable reason, and always
produce a usable English best-effort answer. Remove remote cache upload latency
from the research critical path and restore the intended one-document reader
isolation boundary.

## Preserved behavior

- The first search is the byte-identical original question in its source
  language. Later focused searches may use any language.
- Models interpret clues, generate searches, compare candidates, and decide
  whether an inference is warranted.
- The host validates provenance, references, budgets, stop contracts, output
  language declarations, and document isolation. It does not encode
  task-specific answer rules.
- The lead sees compact evidence, not complete documents or reader transcripts.
- Budget or search exhaustion still ends with a best-effort answer.

## Coherent evidence

Every extracted quotation retains the reader fact ID shared by all supporting
spans, document and passage identity, the complete exact span and observation,
and any uncertainty attached to the handoff. Prompt projections must not
silently remove source identity or truncate retained evidence. Reader unresolved
needs are carried into the initial summary instead of being discarded.

## Candidate comparison and stopping

Research synthesis returns candidate assessments rather than disconnected
candidate, contradiction, and assumption lists. Each assessment names the
candidate and references supporting quotation IDs, conflicting quotation IDs,
missing identification links, and a short rationale.

The lead's finalization decision records one of `supported`,
`best_effort_no_promising_search`, or `budget_or_interruption`. A supported stop
requires a selected candidate, at least one known supporting quotation, no
known conflicting quotations, no unresolved gaps, and a comparison rationale.
Best-effort stopping may retain gaps and uncertainty. Invalid or unknown
references cause a candidate-independent recovery assignment while budget
remains.

## Finalization

The finalizer receives all retained evidence and every candidate assessment.
It is instructed to compare alternatives against the authoritative original
question, distinguish a source statement from its relationship to the requested
target, and return an English answer with uncertainty. The structured response
declares `language="en"`; schema-invalid output receives the existing bounded
repair. Host citation validation remains authoritative.

## Document and cache boundaries

A follow-up read sends one complete document to one isolated reader call and
combines only the resulting compact evidence. No reader call receives a batch of
complete documents.

Validated LLM artifacts are written to L1 synchronously. L2 publication uses a
single daemon publisher with durable local pending markers. Failed or
interrupted publication leaves the marker and complete L1 object for a later
drain. Synchronous `ArtifactStore.write` remains available where callers require
confirmed remote durability.

## Offline acceptance

- Evidence projections preserve fact groups, provenance, full text, and
  uncertainty.
- Candidate assessments reject unknown quotation IDs and survive researcher to
  lead to finalizer handoffs.
- Supported finalization cannot ignore reported conflicts or missing links;
  honest best-effort finalization remains possible.
- A non-English or undeclared final payload triggers bounded repair.
- Serverless follow-up reading invokes the delegate once per document.
- Deferred writes return after L1 and pending-marker creation; draining publishes
  L2, while failures retain recoverable local state.
- The original-query invariant and existing controller budget tests remain
  green. No provider or GPU call is part of acceptance.
