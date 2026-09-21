# Indic embedding + Luna submission arm

Date: 2026-09-21  
Decision: retain as a validated second Indic submission candidate.

## Controlled change

This arm holds passage chunking, the 500-document / 500-passage retrieval contract,
`Qwen/Qwen3-Reranker-0.6B`, the Luna reader/answer models, prompts, and organizer
format fixed. The controlled change is the embedding model and index:
`LingoIITGN/qwen-indic-v1` at revision
`df0f8b2c7565e6a630f50ae4e50a480f2fe9004d`.

The existing Qwen submission candidate and index were not modified.

## Retrieval comparison

- Population: 450 official queries, 50 for each of the nine Indic languages.
- Corpus: 100,195 documents / 488,083 passages across seven verified shards.
- Indic full-index manifest SHA-256:
  `18afda5574071649e671a3de612d957bdbad545bce8bc5de0e6b4ee3722da951`.
- Evidence recall@100: Qwen `0.354576`; Indic `0.356766`; delta `+0.002190`.
- Gold recall@100: Qwen `0.496545`; Indic `0.498600`; delta `+0.002055`.
- Mean top-100 overlap: `0.978311`.
- Both recall confidence intervals cross zero, so the measured lift is small and
  not statistically decisive. Detailed sanitized evidence is in
  `retrieval-comparison.json`.

## Luna execution

The final 450 cases contain:

- 381 validated reader outputs and 69 raw-reader fallbacks.
- 65 `supported`, 312 `partial`, and 73 `best_effort` evidence outcomes.
- 4 answer fallbacks caused by missing citations; all 450 cases still contain a
  final answer as required by the experiment contract.
- 1,048 production provider calls and `$16.3864801` reported production-provider
  spend.

The original Tamil/Telugu partition completed 85 cases and then stopped before a
provider call because one 50-passage request exceeded the configured 440,000-byte
host-side ceiling. A separate, immutable 15-query Telugu tail used the repository's
proven 1,000,000-byte recovery ceiling without changing models, prompts, passages,
or decoding. The merge verified compatible frozen identities and exactly 50 cases
per language.

## Validation and artifact

- Merged cases: 450 total; exactly 50 each for `bn`, `gu`, `hi`, `kn`, `ml`,
  `or`, `pa`, `ta`, and `te`.
- Official pinned strict validator: 9 files, 450 records, 0 errors, 0 warnings.
- Archive: `mast-luna-reader-indic-embedding-v1.tar.gz`.
- Archive SHA-256:
  `d5c693ef72f8e62448bbe9c7c82ba3a1ca9a4d9e6eb60df3f9a58f4bd1efb1ad`.
- Private local artifact directory:
  `artifacts/private/submissions/mast-indic-embedding-luna-v1/`.

## Cost reconciliation

| Component | Actual USD |
|---|---:|
| Seven-shard embedding, including blocked preflight | 28.9636000 |
| Two Luna canaries, provider plus compute | 0.8294995 |
| Full production provider usage | 16.3864801 |
| Full production compute, including recovery | 6.6153000 |
| **Total** | **52.7948796** |
| **Headroom under $60 cap** | **7.2051204** |

The configured public Hugging Face bucket contains the explicitly authorized
corpus-derived cache and experiment artifacts. Organizer-facing submission files
remain in ignored private local storage and have not been uploaded to a portal.
