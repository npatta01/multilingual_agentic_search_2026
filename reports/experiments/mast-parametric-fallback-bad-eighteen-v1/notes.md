# Parametric fallback on the historical weak English cases

## Summary

Reject the isolated world-knowledge resolver as an automatic answer override.
It was extremely cheap and fast, but only one of four independently checked
novel exact guesses was correct. Keep the implementation disabled by default
and use it, if at all, to propose candidates for a subsequent corpus
verification search.

## Method

The input was all 18 historical fixed-500 English recovery cases used in the
canonical development closure. The two corpus-supported controls were skipped;
each of the 16 partial cases received one separate GPT-5.6 Luna call. The
corpus-only answer remained the control. Each call received:

- the untouched original English question;
- the corpus answer and requirement-status ledger;
- compact claims for facts cited by the final ledger; and
- no raw documents, passage text, exact quotations, live web, or corpus tools.

The resolver was explicitly permitted to use internal model knowledge. Its
output was stored separately, labeled `parametric_model_knowledge`, and forced
to report `corpus_supported: false`. The code requires the explicit
`--allow-parametric-fallback` flag.

## Results

| Outcome | Cases |
|---|---:|
| Historical cases considered | 18 |
| Already-supported controls skipped | 2 |
| Partial cases receiving fallback | 16 |
| Repeated an existing corpus candidate without closing the gap | 9 |
| Produced a novel exact candidate | 6 |
| Declined to produce a usable exact answer | 1 |
| Novel candidates independently checked | 4 |
| Checked novel candidates correct | 1 |

The 16 uncached calls used 25,525 prompt tokens and 7,274 completion tokens,
cost $0.01510765, and required about 88 seconds of summed provider latency.
Parallel shard execution reduced wall time. A repeated aggregate invocation
demonstrated five valid local cache hits. Remote Hugging Face cache publication
was unavailable, but complete local L1 cache objects were retained.

Independent post-run checks did not feed evidence back into the resolver:

- One fallback selected a different computer despite a grounded contradiction.
  The [WebSailor research artifact](https://r.jordan.im/download/language-models/li2025.pdf)
  identifies the answer as Atari 130XE.
- Another guessed the wrong tenth soundtrack track. Public track listings from
  [VGMdb](https://vgmdb.net/album/102287) and
  [Spotify](https://open.spotify.com/album/6CBmbvnkAVOlzyNXhfI9f8) identify track
  10 as *Perfect Dark: Alien Conflict*.
- One novel birth-month/year answer was corroborated as November 1969 by a
  [public legislator profile](https://www.constrack.ng/legislator_details?id=6).
- One proposed identity was incompatible with the required PhD clue: the
  [candidate's official faculty profile](https://www.babson.edu/about/our-leaders-and-scholars/faculty-and-academic-divisions/faculty-profiles/mary-pinard.php)
  lists BA, MA, and MFA education rather than a PhD.

## Observations

The fallback was good at restating a strong existing candidate while preserving
uncertainty. It was not reliable when the decisive fact was obscure—the exact
situation in which this fallback was supposed to help. Self-reported confidence
did not make it safe: one contradicted-query candidate was labeled high
confidence, while the two checked novel guesses were wrong.

This does not show that internal model knowledge has zero value. It shows that a
single model answer cannot replace retrieval provenance. A parametric candidate
may still be useful as a query anchor if it is treated as untrusted and must be
verified from the competition corpus before becoming a cited answer.

## Limitations

This was a development sample, not an unbiased benchmark estimate. Organizer
gold answers were unavailable. Only four novel guesses had convenient public
verification, and public verification is diagnostic only—it is not part of the
competition retrieval path.

## Decision

- Do not merge parametric output into the final answer automatically.
- Retain the explicit opt-in flag for experiments and diagnostics.
- If revisited, use the output only as an untrusted candidate for one focused
  corpus verification search. Promote it only when normal document evidence
  verifies the answer and citations.
- Do not spend GPU budget on this path; it is a small provider-only stage.

## Artifacts

Tracked sanitized evidence:

- `reports/experiments/mast-parametric-fallback-bad-eighteen-v1/manifest.yaml`
- `reports/experiments/mast-parametric-fallback-bad-eighteen-v1/notes.md`

Ignored private artifacts:

- `artifacts/private/mast-parametric-fallback-bad-five-v1/`
- `artifacts/private/mast-parametric-fallback-bad-seven-v1/`
- `artifacts/private/mast-parametric-fallback-bad-v2-shard-v1/`
- `artifacts/private/mast-parametric-fallback-bad-canary-v1/`
- `artifacts/private/mast-parametric-fallback-bad-en255-v1/`
