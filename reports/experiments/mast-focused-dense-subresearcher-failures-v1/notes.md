# Focused dense subresearcher failure-case calibration

## Result

The bounded document-focused subresearcher recovered the answer target for one
of three previously failed English calibration cases. `en-1174` recovered six
grounded facts from one relevant document after one focused search. `en-679`
remained unanswered after three searches and fifteen documents. `en-865`
retained partial evidence that rejected mismatched candidates, but it did not
identify the target person after three searches and fifteen documents.

This is a mechanics and failure-diagnosis result, not an accuracy estimate.
All three questions were already consumed during development, and no organizer
gold answer was used.

## Executed flow

```text
verified prior untouched-original-query search
                    |
                    v
main researcher selects one missing need
                    |
                    v
LLM writes one short semantic query for that need
                    |
                    v
fresh Qwen3-Embedding-8B full-corpus search
                    |
                    v
500 documents / up to 8 passages each -> Qwen 0.6B rerank
                    |
                    v
five unseen documents -> isolated grounded extraction calls
                    |
                    v
fact-only reflection -> complete evidence packet -> main answer/status
                    |
                    v
repeat only when the answer target remains unresolved (maximum 3 searches)
```

The main researcher received one packet after every five-document batch. Each
packet recorded the assignment, attempted query and outcome, all document
decisions, accepted fact IDs, candidate updates and rejections,
contradictions, remaining gap, suggested next investigation, and usage. Raw
documents did not enter the main context.

## Case outcomes

| Case | Searches | Documents | New grounded facts | Outcome |
| --- | ---: | ---: | ---: | --- |
| `en-679` | 3 | 15 | 0 | Answer target not recovered; `best_effort` |
| `en-865` | 3 | 15 | 3 | Candidate-elimination evidence only; target identity unresolved; `partial` |
| `en-1174` | 1 | 5 | 6 | Answer target recovered; secondary clues unresolved; `partial` |

All nine accepted facts reproduced their exact quotations in the cited
passages. Every search returned a structurally complete handoff packet. The
final state of each case reproduced through a provider-disabled replay with
nine cache hits, zero provider calls, zero cost, and identical normalized
answer and packet hashes.

## Why the two cases remained unresolved

### `en-679`: corpus-content and linkage gap

The second focused search strongly promoted one previously read lab-news
document containing useful identity clues, but it did not contain the thesis
acknowledgment or requested project name. The third search selected five
different Purdue-repository documents and none supplied a grounded fact.

A complete-corpus diagnostic found only one passage mentioning the 2021
symposium. That ingested record omitted its presentation title and authors.
All occurrences of the discovered person and lab clues came from the same
already-read news page. Increasing the number of semantically similar
documents cannot reconstruct the missing thesis-to-author-to-presentation
link. The next useful capability is source expansion or fetching the actual
thesis/PDF when a landing record lacks the required fields.

### `en-865`: entity-linkage failure

The clues occur frequently across long pages containing many people. Dense
retrieval and passage reranking therefore found the requested years and role
terms, but often for different people within one document. Reading five more
high-ranking documents repeated this pattern. Two candidates were rejected and
one partial lead was retained, but no source bundle proved that one person
satisfied the decisive clues together.

The next useful capability is candidate-first research: extract a candidate
name from one clue, then assign candidate-specific verification searches that
carry the name plus one discriminative claim. Reflection must require explicit
same-entity linkage before combining facts. Merely increasing top-k would add
more multi-person pages and more false joins.

## Design corrections learned during the run

- Focused queries for dense retrieval must be short natural-language semantic
  terms. Web operators such as `site:` are inappropriate for an embedding
  backend. This is a modality rule, not a question-specific heuristic.
- The seen-document ledger must be transitive across every wave. An overlap
  found before extraction was removed and the next unseen document was selected
  without spending another search.
- Five documents per search is a useful batch, not a global limit. Difficult
  cases used the full three-search/fifteen-document ceiling; the recovered case
  stopped after one search.
- Full documents may remain in private storage, but each isolated extraction
  call should receive a bounded relevant window. Across the seven searches,
  3,763,776 characters were stored while individual prompts stayed at roughly
  26,000 characters or less.
- Add an append-only provider-call ledger. Several deliberately retained
  development failures happened before a result summary was written, so their
  exact charges cannot be reconstructed from the canonical summaries.

## Cost and latency

Seven focused searches produced 14,171 reranker candidates. Local AMD ROCm
dense retrieval took 129.92 seconds in total. The three batched cloud reranks
took 554.64, 364.52, and 360.92 seconds and cost `$0.2413` together.

Canonical successful LLM work cost `$0.06220145`; two discarded broad planning
calls cost another `$0.001364`. Measured external spend was therefore
`$0.30486545`. A few failed/truncated development calls predated the
append-only ledger and add an unknown amount; their configured caps bound total
external spend below approximately `$0.467`. The canonical agent calls used
177,315 prompt tokens and 12,498 completion tokens. This is much lower than the
earlier approach that repeatedly exposed large raw-document contexts.

## Decision

Retain the document-focused subresearcher mechanics, but do not promote this
calibration result over the raw-query RAG control yet. The one-of-three target
recovery demonstrates value; the other two cases show two distinct recovery
needs that should be added before fresh English evaluation:

1. detect missing/metadata-only sources and expand or fetch the actual source;
2. switch to candidate-specific verification when clues are being joined
   across people.

Keep the adaptive limit at three searches and five documents per search for
the next bounded test. Add more budget only when a reflection reports a new,
grounded candidate or a specific missing source; stop when a complete batch
adds no grounded progress. Run fresh English questions only after freezing
these two policies. Multilingual adaptation remains out of scope.

All plaintext queries, documents, extracted facts, provider responses, and
generated answers remain under ignored private artifact paths or the private
Hugging Face bucket.
