# English agentic document stress test

## Result

The document-focused treatment produced structurally grounded, cited answers
for 32 of 50 released English queries (64%). All 32 answers passed mechanical
citation closure against exact quotes in retrieved passages. This is an
evidence-availability result, not a gold-answer accuracy score.

The run stopped after six searches rather than using the configured maximum of
eight. Thirteen answers were ready after the untouched original-query search,
12 more after search two, four after search three, two after search four, none
after search five, and one after search six. The last two rounds therefore cost
180 document reads and yielded one additional answer. More searches are not the
best next change.

## Method

Every query first searched the untouched organizer question. A search retrieved
500 distinct documents with up to eight passages per document, reranked all
candidates with the pinned Qwen 0.6B reranker, and retained the raw top 100
passages. The controller then selected five unseen documents using their
passage evidence.

Each selected document was handled in an isolated extraction call. The
controller received validated facts and exact-quote citations, never raw
documents. Documents over the frozen character threshold used their best
reranked passages instead of full text. After every five-document batch, a
fact-only reflection either stopped, produced one focused missing-need query,
or abstained. Final answers cited fact IDs that mapped mechanically back to
document passages.

Query embedding stayed on the local AMD ROCm runtime because each 18-query
round took about 20 seconds. Reranking moved to cloud GPUs. Rounds one through
three used dstack; capacity failures later led to a direct Runpod fallback for
rounds four through six. In round six, two parallel L40S shards reranked 38,267
pairs; the slower shard reported 832.3 seconds of model inference. Both outputs
were uploaded privately, downloaded, and SHA-256 verified before the pods were
deleted. The final Runpod pod list was empty.

## Aggregate results

| Round | Active queries | New answers | Documents | Grounded facts |
|---:|---:|---:|---:|---:|
| 1 | 50 | 13 | 250 | 957 |
| 2 | 36 | 12 | 180 | 574 |
| 3 | 24 | 4 | 120 | 305 |
| 4 | 20 | 2 | 100 | 154 |
| 5 | 18 | 0 | 90 | 157 |
| 6 | 18 | 1 | 90 | 160 |

The run made 166 searches, read 830 documents, retained 2,307 grounded facts,
and rejected 140 proposed facts whose quotes did not ground their claims. The
mean query used 3.32 searches and 16.6 documents; the median used two searches.
Fourteen queries stopped after one search, 12 after two, four after three, two
after four, and 18 reached the round-six stopping decision.

Seven document extractions were cache hits. The controller produced 1,076
valid cached responses with 10,154,383 prompt tokens and 424,808 completion
tokens. Reported OpenRouter cost for those responses was `$2.345884`.
The run used 26 of its final 50-attempt transport-retry allowance for invalid
HTTP-success error envelopes; those 429 envelopes reported no model cost and
were never accepted as cache hits.

## Token-pollution finding

Document isolation prevented raw-document accumulation in the controller, but
it did not make context growth disappear:

- document extraction used 8,941,335 prompt tokens across 831 cached valid
  responses, averaging 10,760 tokens and reaching 90,555 tokens for one call;
- reflection used 1,043,256 prompt tokens across 163 responses, averaging 6,400
  and reaching 27,331 tokens;
- the 17 unresolved follow-up queries accumulated 1,220 facts from 510
  documents and `$1.4016` of accepted extraction output, while all 32
  answer-ready queries used 315 documents and `$0.5489` of accepted extraction
  output.

The current 250,000-character cutoff is too permissive. A large document below
that threshold can still generate a very large prompt. The next version should
use a tokenizer-based limit and construct document-local windows around the
best requirement-specific passages. Full extracted facts should remain in the
audit store, while reflection receives only a compact per-requirement evidence
view plus explicit contradictions and identity links.

## Unresolved-query attribution

The 18 non-answer-ready cases fall into four sanitized controller-level
categories:

- sparse or source-specific atomic fact still missing (8): `en-865`, `en-354`,
  `en-1264`, `en-943`, `en-963`, `en-679`, `en-1110`, `en-408`;
- multi-hop identity or source linkage unresolved (5): `en-798`, `en-553`,
  `en-1174`, `en-371`, `en-156`;
- contradictory or noisy clues (4): `en-255`, `en-362`, `en-618`, `en-149`;
- premature zero-fact abstention (1): `en-174`.

These categories describe the controller's final evidence state. They do not
yet prove whether the missing evidence was absent from retrieval, present in a
raw top 100 but not selected, present in a read document but missed by
extraction, or extracted and mishandled by reflection. That attribution audit
must precede another paid search round.

## Cost

dstack recorded `$3.7938`, including failed capacity attempts. Direct Runpod
billing posted `$1.225883` for rounds four and five and `$0.707041` for round
six. Of round six, `$0.595199` came from the two successful L40S pods and
`$0.111842` from two failed-start/replacement pods. Together with `$2.345884`
of reported OpenRouter responses, the recorded treatment total is `$8.072608`,
which exceeded the `$8` cap by `$0.072608`. The earlier runtime estimate
understated delayed provider billing and has been replaced by this exact ledger
value.

## Decision

Retain the document-focused separation: passage retrieval chooses documents,
one isolated call extracts grounded facts, and the main researcher reflects on
facts rather than raw documents. Do not promote the treatment over the raw-RAG
control yet because the full control and gold scoring were not run.

Revise before spending on more searches:

1. rerank the existing raw top 100 for the current missing requirement before
   retrieving again;
2. select up to five unseen documents using several strong passages, not only a
   document's single best score;
3. use token-bounded document-local windows around those passages;
4. give reflection a compact evidence graph by requirement, candidate entity,
   identity link, and contradiction instead of every accumulated fact;
5. allow a focused follow-up from requirements and anchors when extraction
   yields zero facts, fixing the `en-174` premature abstention;
6. default to four searches, and permit searches five through eight only when
   the previous round added evidence for a still-blocking requirement.

The released English queries are now consumed exploratory cases. Freeze this
policy before any multilingual adaptation, then evaluate the revised design on
fresh English questions.

## Artifacts and privacy

Private local artifacts are under
`artifacts/private/agentic-doc-english-stress-v1/full-run/` and matching durable
artifacts are in the configured private Hugging Face Bucket. Plaintext queries,
raw documents, facts, provider responses, and generated answers remain ignored
and are not included in this report.
