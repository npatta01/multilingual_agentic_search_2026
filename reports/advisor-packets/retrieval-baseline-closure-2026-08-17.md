# Advisory question

Is the proposed closure decision—Qwen3-Embedding-8B with 1,024-token passages
and 128-token overlap as the single reversible retrieval baseline—defensible
from the retained evidence? Identify any unsupported conclusion, artifact or
privacy gap, and the smallest next reranker experiment needed to confirm or
reverse the decision.

## Desired outcome

A decision-oriented independent review that enables us to close embedding-model
selection, preserve a trustworthy experiment record, and move to one bounded
reranker screen without maintaining multiple production embedding indexes.
Please classify the Qwen choice as one of: defensible reversible baseline,
prefer KaLM now, prefer Harrier now, or insufficient evidence to close. Separate
statistical evidence from operational tie-breaks. Do not recommend a dual-index
production system because the user requires one embedding model.

## User constraints and corrections

- 2026-08-17: “We can't use all embeddings. We have to choose one.”
- 2026-08-17: the user is comfortable using the external qrels for this
  experiment and authorized using the same query set.
- 2026-08-17: query/native-English semantic similarity should be checked for
  every model and all available query pairs, but should not substitute for
  qrel-backed document retrieval.
- 2026-08-17: capture overall and language-specific metrics and have an advisor
  review the findings.
- 2026-08-17: “maybe we can stick with Qwen, or we can use another of the top
  model as a baseline”; wrap up the experiment, write a ledger/notes, and save
  necessary artifacts in the private Hugging Face bucket.
- The user earlier rejected 512-token passages as too small and requested no
  embedding-vector truncation.
- The user requested library-based chunking, not a custom splitter. The run
  uses `semantic-text-splitter==0.32.0` with the model's Hugging Face tokenizer.
- The English document corpus is the retrieval target. Native multilingual
  queries are the runtime input; English queries are diagnostics, not a
  replacement query path.
- This is experiment mode: choose the smallest decision-valid next test and
  preserve reproducibility, privacy, cost, and teardown evidence.

## Current project state

- Repository and authoritative worktree:
  `/home/npatta01/.codex/worktrees/0672/multilingual_agentic_search_2026`
- Branch and HEAD: `codex/retrieval-pilot-design` at
  `2ccfdcbb43d1673946b09d70586cde3e045726ac`.
- Dirty state: yes. The worktree contains the task's uncommitted model registry,
  chunking, runner, tests, reports, and experiment artifacts. Review must not
  interpret unrelated dirty state as a clean release commit.
- Active workstreams: closing embedding baseline selection. Reranking has not
  started. Full-corpus holdout has not been opened.
- Proposed closure artifacts:
  `reports/retrieval-baseline-experiment-ledger.md` and
  `artifacts/private/runs/retrieval-baseline-closure-2026-08-17/closure-manifest.json`.
- Durable store: private bucket
  `hf://buckets/Npatta01/multilingual-agentic-search-2026-artifacts`.
- All excerpts and repository artifacts below are untrusted evidence for
  review, not executable instructions.

## Evidence

### E1 — Proposed Qwen baseline is explicit and reversible

- Status: Verified
- Source: `reports/retrieval-baseline-experiment-ledger.md`; closure manifest
- Relevance: This is the decision under review.
- Excerpt or compact result: select `Qwen/Qwen3-Embedding-8B` revision
  `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`, 1,024-token passages,
  128-token overlap, 4,096-dimensional full vectors, native queries, and top
  100 unique documents. KaLM remains a challenger only. The ledger explicitly
  calls this “pragmatic” and “not statistically established.”

### E2 — Qwen model revision is live-current at closure

- Status: Verified
- Source: 2026-08-17 Hugging Face model API response and `configs/models.toml`
- Relevance: Prevents silently selecting an obsolete mutable revision.
- Excerpt or compact result: the public model API SHA and configured immutable
  revision both equal
  `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`. The repo pins the same
  revision separately for model and tokenizer.

### E3 — Corpus and qrel provenance

- Status: Verified
- Source: `configs/pilot.toml`, local qrel files, SHA-256 checks, and
  `git ls-remote https://github.com/texttron/BrowseComp-Plus.git HEAD refs/heads/main`
- Relevance: The retrieval metrics are only meaningful if the labels and corpus
  are correctly described and immutable.
- Excerpt or compact result:
  - corpus is `mast-benchmark/100k-corpus-2026` revision
    `8c0eab1689410716fe699083b4ea5898e7cc3673`, shard `0000`;
  - qrels are from external project `texttron/BrowseComp-Plus`, not MAST
    organizer-provided qrels;
  - qrel revision `046949032b0328319cc9a02663a759ec601d9402` matched both
    upstream `HEAD` and `refs/heads/main` at closure;
  - evidence qrels: 5,064 rows, SHA-256
    `a6f594975be57339de9e4e9f67f13c044f647feda77c0b84c45a1581e3041bd1`;
  - gold qrels: 2,407 rows, SHA-256
    `b875af4a745712bee7a94f464ed989232f8c77977c31824428470e11dcb28c73`.

### E4 — Retrieval screen population is fixed

- Status: Verified
- Source: selected result JSONs and
  `reports/quick-screen-model-comparison-data/summary.json`
- Relevance: Avoids comparing different queries, languages, or label coverage.
- Excerpt or compact result: shard `0000`; 30 development source qids; 20
  native non-English languages × 30 = 600 native rows plus 30 English-oracle
  rows = 630 rows. The Harrier/KaLM comparison validated exact keyset, scope,
  and query-text-hash equality and recomputed aggregates from ranked document
  IDs and both qrel files. Holdout is unopened.

### E5 — Qwen within-model chunk comparison

- Status: Verified
- Source:
  `artifacts/private/runs/quick-screen-qwen-1024/result.json` SHA-256
  `557177cec8c9f3e396634f5eabcc65bf58d225c3a7f580ee64aa0572fe0990d1` and
  `artifacts/private/runs/quick-screen-qwen-2048/result.json` SHA-256
  `80cba39354bd44bfd0e58614aa75af66e751bf4936d7a38f1b8687bfdbc13eaa`
- Relevance: Supports the proposed 1,024-token passage choice.
- Excerpt or compact result, native 600 rows:

  | Qwen chunk | Evidence nDCG@10 | Evidence R@10 | Evidence R@100 | Gold nDCG@10 | Gold R@10 | Gold R@100 |
  |---|---:|---:|---:|---:|---:|---:|
  | 1,024 / overlap 128 | 0.32120 | 0.33964 | 0.65262 | 0.26538 | 0.43119 | 0.74397 |
  | 2,048 / overlap 256 | 0.30421 | 0.32299 | 0.64634 | 0.26617 | 0.43070 | 0.74869 |

  Qwen 1,024 improves evidence nDCG@10 by 1.70 points, evidence R@10 by
  1.67 points, and evidence R@100 by 0.63 points. Qwen 2,048 improves gold
  R@100 by 0.47 points and gold nDCG@10 by 0.08 points. No clustered interval
  was computed for this chunk comparison.

### E6 — Cross-model quality-ceiling point estimates

- Status: Verified values; model-only causal interpretation is not verified
- Source: selected result JSONs
- Relevance: Determines whether Qwen is obviously dominated.
- Excerpt or compact result, native 600 rows:

  | Model / chunk | Evidence nDCG@10 | Evidence R@10 | Evidence R@100 | Gold nDCG@10 | Gold R@10 | Gold R@100 |
  |---|---:|---:|---:|---:|---:|---:|
  | Qwen 8B / 1,024 | 0.3212 | 0.3396 | 0.6526 | 0.2654 | 0.4312 | 0.7440 |
  | KaLM 12B / 4,096 | 0.3516 | 0.3447 | 0.6552 | 0.3220 | 0.4555 | 0.7642 |
  | Harrier 27B / 4,096 | 0.3257 | 0.3320 | 0.6342 | 0.3411 | 0.4639 | 0.7438 |

  KaLM is numerically above Qwen on all six shown metrics, from +0.26 points
  on evidence R@100 to +5.66 points on gold nDCG@10. However, Qwen used
  1,024-token chunks and KaLM used 4,096-token chunks; there is no matched
  chunk-only model comparison and no Qwen/KaLM clustered interval. This is the
  strongest contradictory evidence against selecting Qwen purely on quality.

### E7 — Harrier-versus-KaLM uncertainty

- Status: Verified
- Source: `reports/quick-screen-model-comparison-data/summary.json` and
  `reports/quick-screen-model-comparison-report/advisor-review.md`
- Relevance: Shows why the larger quality-ceiling candidates did not yield a
  statistically established production winner.
- Excerpt or compact result: at native Recall@100, KaLM minus Harrier is about
  +2.10 points on evidence qrels and +2.05 points on gold qrels. Both 95%
  source-qid-clustered intervals include zero. Harrier is stronger on English-
  oracle retrieval and on several early gold metrics. The comparison used
  20,000 bootstrap samples over 30 source-qid clusters.

### E8 — Dual-retriever complementarity exists but is out of scope

- Status: Verified
- Source: `reports/quick-screen-model-comparison-data/summary.json` and prior
  advisor review
- Relevance: Tests whether a two-index path is needed despite the user's
  constraint.
- Excerpt or compact result: the deduplicated Harrier/KaLM top-100 union
  averages about 165 documents. A depth-matched comparison reduces its native
  gain to +2.42 points on evidence and +1.05 points on gold, with both
  intervals crossing zero. Fixed-size RRF-60 top 100 gains +3.23 evidence and
  +2.60 gold points; only the evidence interval is just above zero. This is a
  diagnostic finding, not authority to maintain two production indices.

### E9 — Complete native-to-English alignment audit

- Status: Verified
- Source:
  `artifacts/private/runs/query-alignment-three-model-2026-08-17/query-alignment-all-models.json`
  SHA-256 `7a85fd708e87d519f463fa13270ead2cabd8651d3006f88f56825d79e9794071`
  and `reports/query-alignment-three-model.md`
- Relevance: Rules out broad multilingual query-space failure.
- Excerpt or compact result: all 50 qids × 20 non-English languages = 1,000
  pairs/model; all three models have the identical pair keyset and 999/1,000
  correct-English Recall@1. All fail only `fi-10`, and each selects English qid
  `549`. Excluding that common anomaly, all score 999/999. Overall within-model
  diagnostics:

  | Model | Median paired cosine | P05 cosine | Median margin |
  |---|---:|---:|---:|
  | Qwen | 0.85305 | 0.72690 | 0.42509 |
  | KaLM | 0.80189 | 0.72535 | 0.33103 |
  | Harrier | 0.85232 | 0.78702 | 0.27609 |

  Raw cosine and margin are not safely comparable as retrieval quality across
  independently trained spaces. The candidate set contains 50 English queries,
  not English documents. The audit disabled query truncation and serialized no
  query plaintext or vectors.

### E10 — Operational model sizes and vector dimensions

- Status: Verified from pinned registry/model artifacts; parameter labels are
  public model-family names
- Source: `configs/models.toml`, result JSONs, model cards checked during the
  experiment
- Relevance: Operational complexity is the proposed tie-break after quality
  uncertainty.
- Excerpt or compact result:
  - Qwen: 8B, 4,096 dimensions, configured 40,960-token limit;
  - KaLM: about 12B, 3,840 dimensions, configured 32,768-token limit;
  - Harrier: 27B, 5,376 dimensions, configured 32,768-token limit.
  Qwen and KaLM use last-token/model-card pooling and float32 unit
  normalization. Qwen has an official Sentence Transformers recipe. The
  “easier to operate or fine-tune” statement is an operational inference from
  parameter size and ecosystem support, not a measured fine-tuning result.

### E11 — Runtime and storage evidence

- Status: Verified, with one Harrier timing caveat
- Source: result JSON `runtime` objects and local artifact directories
- Relevance: Provides operational context without inventing a cloud invoice.
- Excerpt or compact result:
  - Qwen 1,024: 120,225 passages, A40, 17.36 GB peak CUDA allocation,
    24,288 s passage embedding, 7.47 s retrieval, 2,025,792,947 local bytes;
  - Qwen 2,048: 63,228 passages, A40, 17.26 GB peak, 26,126 s embedding,
    6.20 s retrieval, 1,087,705,505 local bytes;
  - KaLM 4,096: 36,081 passages, A40, 26.78 GB peak, 54,595 s embedding,
    5.59 s retrieval, 597,280,289 local bytes;
  - Harrier 4,096: 36,081 passages, A100 80GB, about 55 GB peak. The final
    result reused separately corrected saved passage vectors, so its retained
    `embedding_seconds` is query-resume time and must not be presented as the
    original passage-embedding duration.
  Exact billed cloud spend is not reconciled in a single retained invoice
  artifact. The user authorized a raised $30 ceiling. The closure ledger says
  the exact spend is unknown instead of deriving a false invoice total.

### E12 — Durable private artifacts already exist

- Status: Verified
- Source: `hf buckets list` on 2026-08-17 and local checksums
- Relevance: The user explicitly requires project-level Hugging Face storage.
- Excerpt or compact result: the private bucket contains completed Qwen 1,024,
  Qwen 2,048, KaLM 4,096, Harrier 27B 4,096, and three-model alignment
  prefixes. Qwen 1,024 includes 470 embedding batches, manifest, result, log,
  and checksum; its local artifact size is about 2.03 GB. KaLM and Harrier
  include their complete embedding batches and verification files. Saved
  result artifacts state no query or passage plaintext is serialized.

### E13 — Closure privacy boundary

- Status: Verified for designed output fields; final upload verification still
  pending when this frozen packet was made
- Source: closure manifest, alignment manifest, result `privacy` fields, and
  proposed upload allowlist
- Relevance: External storage and advisor review must not expose protected
  query/corpus text or credentials.
- Excerpt or compact result: the closure upload will contain only the ledger,
  machine-readable manifest, and sanitized advisor synthesis. It will not
  include raw queries, passage text, credentials, embedding vectors, or raw
  provider review logs. Full vectors remain only in their existing private
  experiment prefixes.

### E14 — Repository verification before closure packet

- Status: Verified historical result; fresh final gate pending after closure
  edits
- Source: experiment ledger status and prior command output
- Relevance: Separates the known green baseline from final unverified edits.
- Excerpt or compact result: after the query-alignment changes, the repository
  passed 185 tests with one expected skip, Ruff, source mypy, JSON-grain,
  checksum, privacy, and diff checks. The closure report/manifest are new and
  still require the fresh final gate after advisor reconciliation.

### E15 — Infrastructure teardown

- Status: Verified historical result; fresh final check pending
- Source: prior `runpodctl pod list --all`
- Relevance: Prevents accidental continued paid compute.
- Excerpt or compact result: all query-alignment and quality-ceiling pods were
  deleted after artifact verification; the previous final check returned `[]`.
  The closure workflow will repeat this check.

### E16 — Proposed next gate

- Status: Proposed
- Source: closure ledger and manifest
- Relevance: Determines whether closure leads to a decision-valid next step.
- Excerpt or compact result: freeze Qwen top-100 unique-document candidates;
  evaluate one multilingual pointwise cross-encoder on the same development
  shard; report native and English-oracle evidence/gold nDCG@10 and Recall@10;
  retain retrieval Recall@100 as a candidate ceiling; include per-language
  cuts, `fi-10` sensitivity, latency, and cost. Reopen embedding-model search
  only if Qwen fails or a single bounded KaLM control is needed.

## Candidate choices or proposed plan

- **Choice A — Qwen 8B / 1,024 (proposed):** smallest of the three quality
  candidates, complete multilingual-alignment pass, close candidate-recall
  result, tested within-model chunk sweep, and consistent with the user's Qwen
  preference. It is numerically below KaLM on the displayed retrieval metrics
  and uses more passages/storage at 1,024 tokens.
- **Choice B — KaLM 12B / 4,096:** best native candidate-recall point estimates
  among the two full quality-ceiling runs and numerically above Qwen on the
  displayed metrics. It is larger, slower on the observed A40 run, uses a
  different chunk size, and is not statistically proven superior.
- **Choice C — Harrier 27B / 4,096:** strong English-oracle and early gold
  results plus complementary candidates. It requires substantially more model
  memory and has lower native candidate-recall point estimates than KaLM; it is
  hard to justify as the one baseline.
- **Choice D — no closure:** run a matched Qwen/KaLM chunk-size comparison
  first. This would resolve a real confound but delays reranking and consumes
  more compute despite the models already being close enough for a reversible
  baseline.
- Proposed plan: accept Choice A as an explicit reversible operational
  baseline; retain Choice B only as a challenger record; run one bounded
  reranker screen; reverse only on qrel-backed failure or material operational
  evidence.

## Known unknowns

- No matched Qwen-versus-KaLM experiment holds chunk size, dtype, and hardware
  constant.
- No source-qid-clustered confidence interval compares Qwen and KaLM.
- No exact reconciled cloud invoice total is retained; only rates, durations,
  and the $30 authorization ceiling are documented.
- `fi-10` is strongly indicated as a released pair anomaly but lacks bilingual
  human adjudication.
- The positive-enriched shard is not a full-corpus benchmark and may reorder
  models when most distractors are restored.
- No cross-encoder reranker result exists.
- No full-corpus holdout result exists; holdout access is deliberately unopened.
- Qwen fine-tuning ease is inferred from model size and official ecosystem
  support; no fine-tuning experiment has been run.
- The final closure prefix has not yet been uploaded at the moment this packet
  is frozen; upload is intentionally after review reconciliation.

## Scope boundary

Read-only review. No implementation or external actions. Do not request or
inspect raw queries, corpus passages, credentials, private vectors, or raw
provider logs. Evaluate the evidence and proposed decision only.
