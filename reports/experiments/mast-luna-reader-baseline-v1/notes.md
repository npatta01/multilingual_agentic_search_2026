# Luna reader baseline V1

## Summary

The one-search Luna reader baseline completed all 1,050 query-language rows. The corrected V2 candidates contain 750 multilingual-track rows and 450 Indic-track rows. All 24 track-language files and both final archives pass the pinned strict organizer validator.

[Visual pipeline and result summary](../../../docs/luna-reader-baseline.md)

## Method

Each query-language row is independent. The system searches the untouched native-language question, densely retrieves 500 documents, reranks 500 indexed passages with Qwen3-Reranker-0.6B, sends the top 50 passages and full question to one Luna reader, and sends the validated reader facts to one Luna answer generator. No evidence is shared across languages and no follow-up query is issued.

Every reader fact contains exact source spans with passage hashes and offsets. A malformed reader response gets one repair. If both reader outputs are invalid, the answer generator receives the same raw top-50 packet and the private audit records the fallback and validation codes. The answer stage always returns a best-supported answer.

## Results

The full run completed 1,050 of 1,050 cases, with exactly 50 cases in each of 21 languages. Every case used one untouched native-language search and exactly 50 reranked passages. All query IDs are unique and every reader request stayed within its recorded byte budget.

The question-aware reader produced a validated evidence record for 869 cases (82.76%) and used the raw top-50 fallback for 181 cases (17.24%). A reader repair was needed in 348 cases (33.14%). The answer stage used 23 repairs (2.19%) and six forced-answer fallbacks (0.57%). It always returned an answer as required. In the corrected artifacts, those six cases are marked `best_effort` and carry no citation because the model supplied none.

The main weakness is coverage: 653 cases (62.19%) retained at least one explicit unresolved evidence need after reading the top 50. This does not prove that all 653 final answers are wrong, but it shows that a single retrieval query often fails to establish every clue needed by the question.

The completed case envelopes contain 2,392 provider calls, 128,984,296 prompt tokens, 2,192,621 completion tokens, and $34.5740693 of reported model cost. The canary envelopes add $0.10930245. These provider figures exclude failed attempts that ended before a case envelope was written, so they are lower bounds rather than total provider usage. The complete dstack lineage, including failed, stopped, and tail-recovery jobs, cost $15.6821. The resulting $50.36547175 recorded experiment spend is also a lower bound. The runner now writes an attempt-level call and cost journal before returning or raising so future retry totals remain auditable.

## Observations

The reader caught evidence gaps that the always-answer generator could not resolve. This separates retrieval or coverage failure from extraction failure and gives the paper a measurable trigger for the planned follow-up-query arm.

An eight-language spot check found four plausible, directly supported exact answers and four cases with explicit evidence gaps. The weak cases included an answer that said the reviewer was not identified, a speculative Hawaiian-history answer, and two answers that selected a plausible entity while acknowledging missing constraints. This confirms that structural citation validity is insufficient when the retrieved packet does not cover the full question.

Two live validation defects were fixed before the successful canary: OpenRouter's canonical Luna model alias was rejected despite matching the pinned model, and a uniquely matched exact quote used a one-based occurrence label. The final resolver accepts a canonical model alias and ignores the occurrence label only when the exact quote has one unambiguous source location.

During the full run, malformed answer outputs initially stopped two partitions even though Luna had supplied usable text. Six of 1,050 cases used the old forced fallback, which attached the first passage handle when the model supplied no valid citation. That citation was structurally valid but did not prove support. The V2 artifact migration rebuilt those six envelopes from their sealed reader audits, preserved the model answer text, removed the injected citation, marked each case `best_effort`, and made zero provider calls. All other 1,044 case envelopes are byte-identical to V1. One Gujarati packet exceeded the original 440,000-byte guard, so the affected recovery shards used a 1,000,000-byte guard while preserving all 50 passages. The frozen module hashes and request budgets remain recorded in each private case artifact.

Tail shards intentionally contained fewer than 50 rows and therefore exited with status 2 when the pinned organizer validator checked per-language coverage. Their research summaries were complete and their checksums passed. Partial recovery configs now skip complete-language validation; strict coverage validation runs after the disjoint shards are merged. The hardened merge verifies every result, submission, reader-audit hash, source frozen-manifest hash, and compatible model/retrieval contract. Replaying it over the 21 actual source runs reproduced all 1,050 case hashes and every language-file hash.

## Limitations

The original aggregate marked every case `supported` whenever the final answer had a structurally valid citation. That legacy status does not prove that the evidence covered every question constraint or directly supported the final target. The repaired runner marks explicit reader gaps `partial` and malformed-reader or forced-answer fallbacks `best_effort`. Manual canary review remains separate from structural validation.

Answer accuracy cannot be measured for the full private test set. Unresolved-needs rate, fallback rate, cost, and qualitative spot checks are the available diagnostics.

## Decision

Retain this configuration as Baseline V1. Use the reader's unresolved-needs record to trigger focused follow-up retrieval in the next arm. The high trigger rate means the follow-up arm should be evaluated on a bounded sample first, then applied only where it materially improves evidence coverage.

## Artifacts

The successful canary and original partitions are stored under the private Hugging Face Bucket URIs recorded in `manifest.yaml`. The sealed V1 merge remains private provenance. The corrected cases are under `artifacts/private/mast-luna-reader-baseline-merged-v2`; the V2 candidate archives and 26 strict-validation reports are under `artifacts/private/mast-luna-reader-baseline-submissions-v2`. Historical partition and recovery configs are archived under `configs/archive/mast-luna-reader-baseline-v1`, leaving only the reusable full and canary research configs active. These private artifact paths remain ignored; this report contains only sanitized aggregate evidence.
