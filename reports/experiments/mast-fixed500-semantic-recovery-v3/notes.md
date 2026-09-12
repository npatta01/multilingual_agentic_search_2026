# Fixed-500 semantic recovery hard-case replay

## Result

Retain the requirement ledger, strict evidence validation, and complete
500-candidate ranking checkpoints. Do not retain the current automatic
two-wave continuation policy as the default.

On consumed English case `en-149`, the revised path recovered five accepted
facts and ended with two supported and two partial requirements. It used the
entire remaining budget: seven focused searches, 35 documents, four
subresearchers, 53 provider calls, 218,834 prompt tokens, 12,348 completion
tokens, `$0.06747405`, and 969.21 seconds wall time.

This is a development diagnosis, not an accuracy estimate. The case was
already consumed, and no organizer gold answer was used.

## What paid off

One first-wave subresearcher used two searches and ten documents to recover
four accepted facts clarifying both authors' affiliations and the relevant
university-history evidence. This was the only clearly useful new recovery in
the run.

The requirement ledger preserved earlier support instead of resetting the
case, and the final evidence indicator was derived from the resulting
per-requirement state. The final LLM selected its own valid ledger citations;
the orchestrator did not synthesize citations.

## What did not pay off

The other first-wave subresearcher used one search and five documents but
accepted no facts. The second wave then used four searches and 20 documents.
It accepted one fact from an unrelated person or work and resolved no
requirement. In aggregate, five of seven searches and 25 of 35 documents did
not add useful answer evidence.

The main cause was not a ranking cutoff. A predecessor requirement had added
an initials-to-section mapping that the original question did not state. The
existing paper evidence used the opposite mapping, so the coordinator treated
an invented constraint as a contradiction and repeatedly searched for it.
The no-fact worker also emitted candidate updates that restated existing
evidence; the semantic-progress gate treated those restatements as sufficient
reason to open wave two.

## Retrieval and runtime

Every focused search reranked exactly 500 passages and saved all 500 ranks and
scores in its ignored private checkpoint. The optimized local Transformers
path ran in the pinned ROCm container on the Framework GPU. Seven dense
retrievals took 76.24 seconds and seven reranks took 783.36 seconds; the latest
rerank processed 500 pairs in 104.99 seconds. LLM calls accounted for 185.48
seconds of summed provider latency.

The local L1 cache passed readback. The configured Hugging Face token could
not publish to the private L2, so complete validated results remained local.
No raw question, query, document, fact, answer, or provider response is stored
in this report.

## Decision

Keep:

- the original-query provenance gate;
- requirement-level evidence state;
- isolated document extraction and compact worker handoff;
- strict supported/no-gap/no-contradiction invariants;
- LLM-selected citations checked against the ledger; and
- the complete text-free 500-candidate diagnostic trace.

Change before another replay:

1. Audit or revise requirements against the exact original question and the
   current evidence before delegation. A requirement may be relaxed when the
   earlier decomposition invented a constraint.
2. Remove the named two-wave abstraction. Let the coordinator assign one
   bounded subresearcher to one currently missing need, merge its packet, then
   choose the next missing need if budget remains.
3. Do not count a candidate-update restatement as semantic progress. A
   continuation should require new grounded evidence, a new contradiction, or
   an explicitly different justified recovery strategy.
4. Stop revisiting a need after a bounded subresearcher exhausts three focused
   searches unless newly merged evidence materially changes that need.

Do not run the other English hard cases until this simpler scheduling and
requirement-revision policy is frozen. Multilingual adaptation remains out of
scope.
