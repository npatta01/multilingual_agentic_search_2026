# Issue 14 grounded rolling nuggetization

## Archive boundary

This closure record preserves sanitized evidence from a working tree based on
commit `6ded0fbe4c7aa3710cd9297624b89bfded236b4c`. The post-commit nuggetizer
adapter, runner, package submodule, and tests are deliberately not merged by
the documentation-only closure PR because the experiment did not earn
promotion. Their exact bytes are preserved in a checksum-pinned private source
archive recorded in the manifest, alongside the private model outputs.

## Summary

The offline implementation passed, and the one-query English calibration was
completed against the saved raw top-20 and raw top-100 controls. The current
rolling nuggetizer is not suitable for the answer path: three of eight final
nuggets asserted clue-to-passage support that was absent on manual inspection.
The downstream answer model detected the missing evidence and abstained, while
both raw controls returned the expected entity.

A follow-up support-verification calibration fixed that observed failure on the
same query. A separate cheap verifier judged all eight final nuggets against
each of the 100 original passages without seeing the organizer question,
required verbatim evidence spans for every support label, and quarantined
claims with no verified passage. It retained exactly the five manually
supported nuggets, rejected exactly the three manually unsupported nuggets,
and restored the same exact answer as the raw-query baseline. This is positive
single-query evidence for separating nugget creation from support assignment,
not evidence for multilingual deployment yet.

On 2026-08-25, the next-pilot implementation was simplified to use the actual
Castorini Nuggetizer package contracts. The pinned source now supplies nugget
creation, importance scoring, and binary passage assignment prompts. A thin
MAST adapter retains only project-specific caching, cost limits, typed response
validation, opaque passage handles, evidence selection, and organizer output.
The custom exact-span verifier remains useful experiment evidence but is not in
the next default pilot path.

On 2026-08-26, the answer handoff was changed to match the intended pilot:
send every retained package claim, its complete supporting-passage handle map,
and each selected original passage once. The answer model is told to treat the
retained claims as valid factual guidance for this pilot, while citations remain
restricted to original passage handles. This is a claim-guided RAG test, not an
independent proof that every package claim is entailed.

The bounded expansion is now complete. Three additional English queries and a
paired three-query multilingual smoke (Chinese, Hindi, and Swahili) were run
against raw controls. The claim-guided path returned the expected answers for
the answerable cases and honest abstentions for known evidence misses. It did
not recover a Hindi answer whose relevant source never entered the retrieval
pool. This supports end-to-end multilingual functionality, but not a claim that
nuggetization improves retrieval recall or answer accuracy over raw top-100.

The exact `0.0.6` revision is not available from PyPI, and its normal Git-built
wheel omits the prompt package and an undeclared PyYAML runtime dependency. The
experimental branch therefore pinned the unmodified upstream revision as a Git
submodule, installed it as an editable `uv` source, and declared PyYAML
explicitly. This was a packaging workaround, not a fork.

## Method

### Current upstream-package path

The current runner reads the saved Issue 13 top-100 reranked boundary and uses
the pinned package's public creator, scorer, and binary two-grade assigner
prompt APIs. Creation processes ten passages at a time and keeps at most 30
nuggets. Scoring labels ten nuggets at a time as `vital` or `okay`. Assignment
checks up to ten nuggets against each original passage and returns `support` or
`not_support`; nuggets with no supporting passage are removed.

The MAST adapter does not reproduce Nuggetizer prompts or model logic. It adds
per-call typed validation, content-addressed L1/private-HF caching, one shared
cost cap, deterministic nugget IDs, and opaque passage-handle mapping. Evidence
selection takes the highest-scored supporting passage for each nugget, then
greedily adds passages with new nugget coverage. The answer generator receives
all retained claims and support mappings plus the unique original passage text.
It maps passage citations back to real document IDs only after local validation;
claim IDs cannot be cited.

Every uncached creator, scorer, assigner, answer, or repair call reserves the
shared remaining budget before invocation. Provider usage is charged before
semantic validation, so invalid output still counts. Creator reservations use
the pinned GPT-5.6 Sol rates of $4/M input and $20/M output; scorer and assigner
reservations use the recorded Gemini rates of $0.675/M input and $3.375/M
output. Cache reads and writes remain best-effort for remote failures while
validated local work is retained. `--run-dir` resolves through symlinks and
must remain below the ignored `artifacts/private` root.

One provider-specific failure was observed in both creation and answer calls:
GPT-5.6 could spend the full 1,500-token completion allowance on hidden
reasoning and return no visible content. Only the exact `length` /
`max_output_tokens` / missing-content shape permits one cached recovery with
low reasoning and a 3,000-token ceiling. Other semantic validation failures do
not gain an extra retry. When package assignment finds zero supported claims,
the runner emits a local deterministic abstention instead of making an answer
call; that local result is recorded separately and is not counted as a cache
hit.

### Historical custom calibration

The earlier v4 experiment used a custom grounded JSON creator with stable
nugget IDs, predecessor lineage, and claimed support handles. Its follow-up
custom verifier judged each nugget against every passage without the question
and required exact evidence spans. Those paths produced the historical results
below but are no longer invoked by the current runner. Their implementation is
retained only so the paid calibration remains reproducible while stronger
grounding is deferred.

## Results

- Targeted Issue 14 and RAG tests: 63 passed.
- Full project tests: 354 passed, 1 skipped.
- `ruff check .`: passed.
- `mypy src`: passed.
- The pre-existing tracked-test mypy baseline is 115 unrelated errors in 21
  files. The unfiltered directory command reports 117 because the new runner
  test's two script imports are not on mypy's default module path; the new
  production module, runner, and targeted test command pass mypy.
- `mypy src` passes with no source errors. The exact requested `mypy src tests`
  command remains at 117 errors for the same two script-import discovery errors
  plus the 115 pre-existing tracked-test errors; the 115-error result is the
  separately recorded baseline, not a new production regression.
- The current package runner preflight constructs 10 logical creator windows
  for a 100-passage candidate pool, three logical scorer operations, and 300
  logical binary assignment operations. Because each package operation permits
  at most one bounded format or length recovery, the true one-query provider
  bound is 20 creator, six scorer, 600 assigner, and two answer attempts: 628
  total. Logical operations and maximum provider attempts are recorded
  separately in the sanitized preflight.
- The paid v4 path processed 100 candidates in 10 windows, retained 8 final
  nuggets, selected 7 original passages, and generated one schema-valid answer
  without repair. Two window responses were cache hits on the completing
  invocation; the other 8 windows and answer cost `$0.3500612`. Including the
  two earlier valid v4 window responses, the successful v4 path cost
  `$0.4176507`.
- Manual passage inspection found 5 of 8 final nugget claims directly supported
  by their cited passages and 3 unsupported. The selected bundle contained
  repeated coverage of already-supported events and did not recover evidence
  missing from the top-100 pool.
- The raw top-20 control cited 3 documents and returned the expected entity.
  The raw top-100 control cited 4 documents and returned the expected entity.
  The nuggetized arm cited 4 documents but abstained because several requested
  clues remained unsupported by the selected original passages.
- The raw top-20 answer call used 21,122 prompt tokens and cost `$0.0093898`;
  raw top-100 used 133,508 prompt tokens and cost `$0.3373885`. Nuggetization
  reduced its final answer call to 4,527 prompt tokens and `$0.015596`, but the
  ten rolling calls raised the successful-path total to 150,650 prompt tokens
  and `$0.4176507`: about 24% more cost than raw top-100 while producing the
  worse exact answer.
- All 10 nugget response objects and the answer response were published through
  the private Hugging Face-backed cache. Credential-free replay produced 10
  nugget hits, 1 answer hit, zero provider calls, zero Hugging Face calls, zero
  new cost, and the identical output SHA-256.
- A separate empty L1 directory then restored all 10 nugget responses and the
  answer from the private Hugging Face bucket with the provider credential
  removed. It made zero provider calls, incurred zero new cost, and reproduced
  the identical output SHA-256.
- The support-verification follow-up made 100 new Gemini verifier calls and one
  new answer call; all 10 creator windows were cache hits. The verifier emitted
  800 binary labels: 10 support and 790 not-support labels across six unique
  supporting passages.
- Verification retained 5 of 8 nuggets and quarantined 3 of 8, exactly matching
  the prior manual support audit. Each retained nugget had two independently
  supporting passages. Evidence selection used six original passages.
- The verified answer did not abstain and its exact answer matched the raw
  top-20 baseline. Verifier calls used 217,373 prompt tokens and 36,290
  completion tokens and cost `$0.149558625`; the new answer call cost
  `$0.012636`, for `$0.162194625` in new follow-up spend.
- A cold run of the verified pipeline would cost approximately `$0.564249325`:
  `$0.4020547` for nugget creation, `$0.149558625` for support verification,
  and `$0.012636` for the verified answer. That is about 1.67 times the raw
  top-100 answer call. Correctness
  improved, but the full 100-passage matrix is not yet cost-competitive.
- Credential-free L1 replay returned 10 creator hits, 100 verifier hits, and one
  answer hit with zero provider calls and the identical output SHA-256. A fresh
  L1 then restored all 111 objects from the private Hugging Face bucket with the
  provider credential removed, again with zero provider calls and identical
  output.
- The paid upstream-package calibration used 10 creation calls, one scoring
  call, 100 binary assignment calls, and one answer call. It created six
  supported nuggets, 17 positive nugget-to-passage assignments across seven
  unique passages, and selected seven passages from seven distinct documents.
- Package creation cost `$0.36214`, scoring cost `$0.0006165`, assignment cost
  `$0.089058`, and answer generation cost `$0.019146`, for `$0.4709605` total.
  This is lower than the `$0.564249325` cold estimate for the custom strict
  verifier path.
- The package path returned the same exact answer as the previously verified
  variant. It cited four documents rather than the verified variant's three, so
  this is an answer-level success rather than proof that every assignment is
  semantically perfect.
- Credential-free L1 replay returned 111 package-call hits plus one answer hit
  with zero provider calls and the identical output SHA-256. A fresh L1 then
  restored all 112 objects from the private Hugging Face bucket, again with
  zero provider calls and identical output.
- The claim-guided rerun reused all 111 package calls and made only one new
  answer call. Its prompt contained all six retained claims, all 17 positive
  claim-to-passage assignments, and seven unique original passages with no
  duplicated passage text. The answer call used 6,362 prompt tokens and 196
  completion tokens, cost `$0.0178635`, and required no repair.
- The claim-guided answer returned the same exact entity as the raw and verified
  controls. It cited three documents and gave a concise explanation grounded in
  the resignation, August 2020 share issuance/admission, and October 2023
  settlement evidence. Its citation set differs from the prior verified
  variant, so exact-answer agreement remains the primary result.
- Credential-free warm replay returned 111 package hits plus one answer hit with
  zero provider calls and identical output SHA-256. A fresh L1 restored all 112
  objects from the private Hugging Face bucket with the provider credential
  removed, again with zero provider calls and identical output.

### English expansion and multilingual smoke

- The English expansion covered two answerable queries plus one known retrieval
  miss. Claim-guided RAG returned the expected film for `en-1212`, the expected
  month and year for `en-354`, and `Insufficient evidence` for `en-58`. Manual
  inspection found the final claims and cited passages directly supportive.
- The paired multilingual smoke used `zh-1212`, `hi-354`, and `sw-58`, each
  sharing a source question with an English case. Retrieval and reranking used
  all seven embedded corpus shards and 100 reranked passages per query.
- Chinese retained nine supported claims with 13 support assignments and
  compressed the answer context to two passages from one document. It returned
  the expected film title, matching raw top-100; the supporting filmography also
  contains the requested identifying evidence.
- Hindi retained no supported claims. The known relevant documents were absent
  from its retrieval candidate pool, so claim extraction could not recover the
  requested birth month and year. The runner used a local deterministic
  `Insufficient evidence` response over the top-ranked context rather than
  repeatedly asking an answer model to rediscover an already-proven miss.
- Swahili retained four supported claims with 18 support assignments and
  selected ten passages from eight documents. Those claims correctly identified
  the paper, authors, therapy, FDA approval, and NETTER-1 basis, but no retrieved
  passage contained the requested acknowledgment award. The answer correctly
  abstained, matching raw top-100.
- The completing multilingual invocation made 111 new package calls, reused 222
  package calls, made one new answer call, and cost `$0.605330625`. Validated
  package-call records across all three queries contain `$1.593259` in historical
  reported cost. Invalid diagnostic and interrupted-run spend means total paid
  experiment spend remains a lower bound.
- The final multilingual output SHA-256 is
  `52b4e1fba1a99d82b97273a84bcbfe183aa61a8c521cc5512fd8ca528f03821f`.
  A credential-free L1 replay returned 333 package hits, three answer/local hits,
  zero provider calls, zero Hugging Face calls, zero new cost, and the identical
  output. The corrected no-call preflight records 30/9/900 logical operations
  and 60/18/1800 maximum package provider attempts plus six answer attempts:
  1,884 maximum provider calls under the independent `$6` cost cap.

## Limitations

Opaque-handle validation proves that a cited passage exists; it does not prove
that the passage semantically supports the generated claim. This distinction
caused the observed false nugget-to-passage links. The 128,000-token check is
enforced per actual nugget request; the no-call preflight cannot know the future
rolling list exactly. Three invalid paid responses from diagnostic attempts
were rejected, but their usage was not persisted after process failure. The
known total spend is therefore a lower bound rather than complete experiment
cost accounting.

The verifier itself remains an LLM semantic judgment; a verbatim span proves
that quoted text exists, not that the model's entailment decision is infallible.
The positive result covers one English query selected after the original
failure was known. It establishes a repair mechanism for this failure, not an
unbiased accuracy estimate. The 100-call matrix also repeats the nugget list and
is deliberately unoptimized experiment code.

The six package claims did not represent every clue in the organizer question:
the selected claim map omitted the September 2020 contract, 2018 headquarters,
and CEO-education clues. The answer was still correct on this query, but this
run does not show that package extraction has complete facet recall. A future
multi-query test should measure that separately from answer correctness.

The expansion is only three English and three paired multilingual queries. The
multilingual set was deliberately chosen to include answerable controls and an
evidence miss; it is not an unbiased benchmark estimate. Chinese and Swahili
show that source-language questions can drive English-corpus retrieval, claim
extraction, and cited answers. Hindi shows the boundary: nuggetization cannot
repair evidence absent from the retrieval candidate pool.

## Decision

Reject the original combined creator/citation variant. It reduced the
answer context from 20 or 100 passages to 7, but failed the issue's grounding
rule and changed a correct raw-control exact answer into an abstention. Do not
expand that variant to multilingual queries.

Retain the separate support-assignment architecture for a small English
expansion. On this calibration it reproduced the manual 5/3 support split and
restored the correct exact answer. Do not make it the default answer path or
optimize/batch the matrix until it succeeds on additional queries.

Retain the upstream Nuggetizer package as an experimental claim-guided arm, not
as the default over raw top-100. The English and multilingual smoke proves the
path works and can compress supported evidence, but it does not yet show an
answer-quality gain. Keep raw top-100 as the baseline, evaluate more fixed
queries before promotion, and treat retrieval recall separately from claim
extraction. Defer further custom grounding work unless assignment errors or
missing facets cause a material answer failure.

## Artifacts

Historical implementation paths and targeted tests are listed in the manifest;
they are not present in this closure PR. The paid run remains private under
`artifacts/private/issue14/paid-calibration-v2`; no
candidate passages, prompt text, nuggets, provider responses, or generated
answers are committed.

The follow-up paid run remains private under
`artifacts/private/issue14/support-verifier-en52-v1` with cold L2 restore under
`artifacts/private/issue14/l2-support-restore-cache-v1`.

The upstream-package calibration remains private under
`artifacts/private/issue14/nuggetizer-package-en52-v1`; its cold L2 restore used
`artifacts/private/issue14/nuggetizer-package-l2-restore-cache-v1`.

The claim-guided answer calibration remains private under
`artifacts/private/issue14/nuggetizer-claims-rag-en52-v1`; its cold L2 restore
used `artifacts/private/issue14/nuggetizer-claims-rag-l2-restore-cache-v1`.

The multilingual smoke remains private under
`artifacts/private/issue14/multilingual-smoke-v1`; its corrected credential-free
replay is under the `claims-replay-v3` child directory. All validated model
responses remain in the private Hugging Face-backed cache.
