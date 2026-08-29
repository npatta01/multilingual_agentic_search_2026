# Multilingual raw-query expansion

## Outcome

The larger candidate pool helped, but it did not make raw multilingual retrieval
reliable. Two of five new translations produced the expected answer, two
correctly abstained, and one produced a wrong answer from plausible but
misleading evidence.

This is evidence against both simple explanations. The embedding model is not
uniformly bad: it retrieved the known source for three cases, including two at
document ranks 471 and 496. Nuggetization was not involved in this run, so it
cannot explain these failures. The remaining weakness is the retrieval and
selection boundary: some source-language queries miss the needed document,
while another retrieved the document but left its best passage at reranker rank
129, outside the final top 100.

## Method

- Five source-language queries were selected from Arabic, Bengali, German,
  Tamil, and Urdu. They are paired translations of three questions whose
  expected answers were already established in prior English/multilingual
  diagnostics.
- Qwen3-Embedding-8B searched all seven saved corpus shards exactly with the
  untouched organizer query.
- Retrieval retained the top 500 documents and up to eight passages per
  document, yielding 1,831 to 3,064 passages per query.
- Qwen3-Reranker-0.6B scored all 10,770 query-passage pairs.
- GPT-5.6 Sol received the top 100 reranked original passages with their normal
  document citation handles. No planner, deduplication, clustering, claims, or
  nuggetization was used.

## Per-case diagnosis

| Language | Known source in top 500 | Best known-source passage | Answer outcome |
|---|---:|---:|---|
| Arabic | no | absent | wrong answer from misleading evidence |
| Bengali | rank 471 | reranker rank 129 | supported abstention |
| German | rank 7 | reranker rank 5 | correct answer from alternate cited evidence |
| Tamil | rank 496 | reranker rank 58 | correct answer with the known source cited |
| Urdu | no | absent | supported abstention |

The Bengali row shows why “top 100” is not a universal guarantee. A top-150
diagnostic was attempted, but the existing RAG contract rejects passage limits
above 100 before any provider call. We did not modify experiment code merely to
force that ablation, so the rank-129 passage remains a plausible—not proven—fix.

## Cost and reproducibility

Query embedding cost `$0.0319`; the successful A100 reranker cost `$0.3833`;
and a stalled A40 provisioning attempt cost `$0.0170`, for `$0.4322` total GPU
cost. Reranking took 687.69 seconds.

Generation used five primary attempts and three bounded repairs. Successful
cached responses contain `$1.9064025` of reported cost. The first invocation
crossed its `$2` post-query guard and exited before writing its cumulative
summary; the identical cached resume spent another `$0.739407`. Therefore total
provider spend is known to exceed `$2.739407`, but the exact amount is not
recoverable from the experiment artifacts. This is a cost-recording limitation,
not a quality ambiguity.

Both credential-free warm replay and a fresh-L1 restore returned five cache
hits, zero provider calls, and the identical private output hash. Query
embeddings, retrieval, reranker output, answer caches, and the private run
artifacts are stored under the private Hugging Face experiment prefix recorded
in the manifest.

## Decision

Keep `top_documents=500` and `passages_per_document=8` for the pilot. They fixed
the earlier two-passages-per-document failure and recovered very deep relevant
documents in some languages. Do not solve the remaining misses by blindly
raising every limit: absent top-500 evidence needs better query formulation or
retrieval, while the Bengali case needs better final evidence selection. The
next bounded comparison should add source-language planner queries while
retaining the untouched organizer query as the control.
