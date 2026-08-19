# Native-to-English Query Alignment: Three-Model Audit

## Decision summary

All three candidate embedding models pass this multilingual alignment sanity
check. Each matched the correct English query at rank 1 for 999 of 1,000
non-English queries. The sole failure was the same released pair, `fi-10`, for
all three models; every model instead selected English query `549`. Excluding
that previously identified query anomaly, every model is 999/999 at rank 1
over the remaining paired rows.

This test rules out a broad cross-language alignment failure. It does **not**
select a retrieval winner: matching a translation in embedding space is easier
than ranking the relevant English documents, and cosine scales are not directly
comparable across independently trained models. Qwen has the largest within-model
median margin over the best wrong English query, but the qrel-backed retrieval
screen remains the decision metric.

## Overall results

| Model | Correct English @1 | Median paired cosine | 5th-percentile cosine | Median margin over best wrong English |
|---|---:|---:|---:|---:|
| Qwen3-Embedding-8B | 99.9% | 0.8530 | 0.7269 | 0.4251 |
| KaLM-Embedding-Gemma3-12B-2511 | 99.9% | 0.8019 | 0.7253 | 0.3310 |
| Harrier-OSS-v1-27B | 99.9% | 0.8523 | 0.7870 | 0.2761 |

The paired cosine asks whether a native query is near its released English
counterpart. Correct-English @1 is stricter: it asks whether that counterpart is
closer than all 49 unrelated English queries. The margin is paired cosine minus
the strongest wrong-query cosine; positive is desirable.

## Language cuts

Each language has 50 query pairs. Correct-English @1 is 100% for every language
except Finnish, which is 98% for all three models because of `fi-10`.

| Language | Harrier cosine | Harrier margin | KaLM cosine | KaLM margin | Qwen cosine | Qwen margin |
|---|---:|---:|---:|---:|---:|---:|
| ar | 0.8475 | 0.2606 | 0.8098 | 0.3272 | 0.8817 | 0.4395 |
| bn | 0.8337 | 0.2730 | 0.7891 | 0.3328 | 0.8377 | 0.4206 |
| cy | 0.8398 | 0.2495 | 0.8233 | 0.3093 | 0.7759 | 0.3367 |
| de | 0.8809 | 0.3101 | 0.8583 | 0.3567 | 0.9201 | 0.4870 |
| es | 0.9052 | 0.3175 | 0.8729 | 0.3695 | 0.9350 | 0.4833 |
| fi | 0.8432 | 0.2721 | 0.8297 | 0.3362 | 0.8254 | 0.4164 |
| fr | 0.8741 | 0.2938 | 0.8648 | 0.3597 | 0.9043 | 0.4729 |
| gu | 0.8474 | 0.2735 | 0.7774 | 0.3080 | 0.8570 | 0.4279 |
| hi | 0.8715 | 0.2983 | 0.8106 | 0.3369 | 0.8765 | 0.4428 |
| kn | 0.8528 | 0.2678 | 0.7696 | 0.2998 | 0.8301 | 0.3961 |
| ml | 0.8528 | 0.2737 | 0.7673 | 0.3083 | 0.8514 | 0.4071 |
| or | 0.8575 | 0.2643 | 0.7578 | 0.2860 | 0.8361 | 0.3976 |
| pa | 0.8704 | 0.2776 | 0.7645 | 0.3039 | 0.8606 | 0.4149 |
| ru | 0.8619 | 0.2933 | 0.8292 | 0.3767 | 0.8896 | 0.4742 |
| sw | 0.8085 | 0.2172 | 0.8225 | 0.3037 | 0.7113 | 0.2666 |
| ta | 0.8238 | 0.2447 | 0.7598 | 0.3152 | 0.8157 | 0.3772 |
| te | 0.8489 | 0.2785 | 0.7859 | 0.3319 | 0.8335 | 0.4169 |
| th | 0.8349 | 0.2646 | 0.7932 | 0.3333 | 0.8623 | 0.4466 |
| ur | 0.8518 | 0.2729 | 0.7807 | 0.3122 | 0.8254 | 0.4129 |
| zh | 0.8531 | 0.2996 | 0.8395 | 0.3651 | 0.9036 | 0.4694 |

## Scope and method

- Population: all 50 released query IDs in 20 non-English languages, paired
  with the released English query for the same ID (1,000 pairs per model).
- Candidate set: the 50 English queries. Each native query is ranked against
  its matching English query and the 49 wrong English queries.
- Models: the same immutable revisions, model-card instructions, last-token
  pooling, and float32 unit normalization used by the retrieval experiment.
  This alignment audit used BF16 for all three models; the earlier Qwen
  retrieval run used FP16.
- Truncation: disabled. Model limits were 40,960 tokens for Qwen and 32,768 for
  KaLM and Harrier.
- Privacy: the runner did not serialize decrypted query text or vectors. Saved
  artifacts contain aggregate metrics and query identifiers only. The networked
  Runpod execution used the models' Hugging Face `trust_remote_code` path, so
  this is verified output hygiene rather than proof of formally isolated
  execution.

## Limitations and next decision

The paired queries are released equivalents, not independently adjudicated
semantic labels. The agreement of five embedding models across prior and current
audits makes `fi-10` a likely source-pair anomaly, but bilingual human review
would be needed for definitive adjudication. More importantly, translation
alignment is a necessary diagnostic, not evidence that the model retrieves the
right documents. Select one model from qrel-backed document retrieval quality,
cost, index size, and latency; use this audit only to confirm that multilingual
query alignment is not the limiting factor.

If one retriever must be selected now, retain **KaLM as the reversible
baseline**: its prior qrel-backed screen had the best native candidate-recall
point estimates and it used much less GPU memory than Harrier. That is a
pragmatic tie-break, not a statistically established win; this alignment audit
does not change it.
