# Sequential English recovery zero-yield audit

## Decision

Retain the sequential architecture and add one generic question-level circuit
breaker: after two consecutive subresearchers recover no accepted facts and no
documents linked to accepted facts, stop delegating and produce the best
grounded answer with its evidence indicator. Productive packets reset the
streak. Per-worker and global maximum budgets remain unchanged.

This is a cost and stopping-policy adjustment, not a claim that retrieval has
improved.

## Observed run

The frozen 18-case unresolved-English run completed one case before it was
stopped because the local projection was several hours. That case used seven
focused searches, 35 documents, three subresearchers, 53 provider calls,
262,760 prompt tokens, 13,517 completion tokens, `$0.07626423`, and 994.14
seconds wall time. It recovered zero accepted facts and marked zero documents
relevant. Its final deterministic evidence status remained `partial` because
only carried-forward evidence partially supported two of six requirements.

The next case had begun its first rerank but had not completed; it is not
included as outcome evidence. All artifacts remain under ignored private
storage.

## Failure diagnosis

The first two workers each exhausted three searches and 15 documents without a
new accepted fact. The third worker then used one more search, five documents,
and seven provider calls and also found nothing.

A provider-free comparison with the earlier trace showed that documents which
the old run had treated as useful were present—and in two cases actually
selected for reading—in the stricter run. Their old extracted facts concerned
unrelated entities and did not establish the linkage required by the question.
The current extractor therefore rejected them correctly. This was not evidence
that expanding beyond 500 reranked passages or beyond five read documents would
have fixed this case.

## Packet-only counterfactual

Applying the new stop to the stored packets would have ended delegation after
worker two. It would have saved one search, five document reads, seven provider
calls, 15,770 prompt tokens, 920 completion tokens, and `$0.00492085`. The set
of accepted facts, requirement support, and deterministic `partial` evidence
status would be unchanged; only the third requirement's unsuccessful assignment
record would be absent.

This is a modest saving on the observed case. The purpose of the rule is to
prevent repeated zero-yield work without shrinking the budget available when a
worker is finding grounded evidence.

## Verification

The full repository suite passed with 441 tests and one expected skip. Ruff,
mypy, JSON validation, and `git diff --check` passed. Focused tests prove both
that useful evidence resets the zero-yield streak and that an attempted third
delegation is rejected after two consecutive empty workers.

## Independent advice

A sanitized, read-only standard panel used Codex `gpt-5.6-sol`, Claude
`fable`, and Gemini `gemini-3.7-flash-high`; all three lanes completed. The
shared recommendation was to retain sequential coordination, avoid restoring
waves or entity-specific heuristics, and use the two-consecutive-zero-yield
stop. Training use was disabled because the repository and experiment
artifacts are private.

## Runtime and next action

The attempted run used the digest-pinned ROCm image and optimized Transformers
path on the local AMD GPU. A remote dstack launch was not attempted because
preflight could not authenticate to the required private Hugging Face artifact
store. Fix that authentication separately, then run a small resumed batch
before restarting the remaining English cases. Multilingual work remains out
of scope.
