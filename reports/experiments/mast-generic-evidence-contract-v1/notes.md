# Generic evidence-obligation contract spike

## Result

Retain `generic-evidence-obligation-v1` for a bounded model-operated gate. The
contract represented seven synthetic question shapes without candidate-specific
core state or raw-document controller context: direct fact, optional identity
linkage, comparison/calculation, timeline, bounded list with a missing source,
bounded negative/conflicting evidence, and clarification of a vague need.

This is an expressiveness and invariant result, not an answer-accuracy or
retrieval-quality result. It consumed no benchmark questions and made no model,
retrieval, reranker, or paid provider calls.

## Contract

The original question and intent remain immutable. An LLM creates provisional
answer-critical evidence obligations, each with a short acceptance condition.
Clarifications preserve the superseded obligation and revision reason. Grounded
evidence links to obligations as support, contradiction, or qualification; that
compact relation map remains in immutable controller state.
Calculations, comparisons, ordering, and cross-document joins may use compact
derived conclusions that cite their input evidence IDs.

The global limit is eight searches and 40 unique documents per question. A
search reads up to five documents, then reflects. There is no hard per-need
allowance. Two consecutive zero-evidence batches for the same obligation and
stable strategy family require a new strategy, a different obligation, or
finalization.
Every terminal state produces a supported, partial, or best-effort answer.

## Verification

- The first seven-case tabletop run exposed one real state bug: a later
  reflection could erase the reason a vague obligation had been clarified.
  Preserving revision metadata fixed it; all seven cases then passed.
- The real experiment CLI completed a non-entity comparison using five
  synthetic documents, two grounded evidence items, one grounded derivation,
  the untouched original query, and zero external calls.
- An independent adversarial review found false-supported supersession,
  answer/state drift, generic/legacy extraction bypass, weak replay validation,
  discarded contradiction relations, unbound document provenance, soft budget
  ceilings, cosmetic strategy changes, unsafe resumptions, and incomplete index
  identities. The contract and tests now reject those paths.
- Eighty-one focused contract, runner, subresearcher, and compatibility tests
  passed, including 27 generic contract test functions and a JSON checkpoint
  round trip with its configured budget.
- The final independent adversarial review reported no Critical or Important
  findings. The complete repository suite passed 390 tests with one skip.
- Ten previously stored grounded facts from the consumed `en-1174` calibration
  case revalidated through the current exact-quote validator with zero
  rejections. The historical result and credential-free replay retain identical
  answer and evidence-packet hashes.

## Cache-retention finding

A new credential-free execution of the old focused calibration stopped at its
first assignment cache miss and made zero provider calls. Investigation found
that the current exact request identities were absent from both the available
machine-local L1 and the private L2 cache prefix. The private bucket was
reachable and contained 92 other objects for the same cache schema. The earlier
historical replay recorded nine cache hits, but its local cache and complete
request identity are no longer available. This is therefore a cache-retention
or request-provenance gap, not evidence that the new extraction compatibility
layer changed the request.

Do not claim a successful current LLM-cache replay. Do not regenerate the old
responses solely to satisfy this gate. The next model-operated experiment must
preflight durable L2 publication and restore before relying on cache replay.

## Decision and next action

The contract is expressive enough to implement. It does not yet establish that
an LLM will plan good obligations, judge acceptance conditions correctly,
choose productive strategies, or improve answers over raw-query RAG.

Next, run one bounded, cache-enabled model-operated gate using already consumed
English calibration material and the generic prompts. Freeze a small cost cap,
verify L2 round-trip before the call, and compare the generic treatment with the
existing raw-query control. Do not consume another benchmark question or resume
the full English run before that gate passes.

Private tabletop artifacts remain under
`artifacts/private/generic-evidence-loop-prototype/`. Stored calibration
documents and answers remain private and ignored.
