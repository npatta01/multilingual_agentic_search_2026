# Paper validation — October 10, 2026

Objective: improve PR #40 against current main, preserve shared method and track-specific results, verify claims and render both notes.

Inputs: PR head 9c3d7c7; origin/main c67b78f. Integrated locally on codex/mast-paper-validation. Earlier untracked papers/ and ledger edits preserved.

Current phase: source audit and revision.

Confirmed corrections needed:
- Architecture: researcher receives reader findings, then reports to lead; stop also includes budget boundaries; up to two focused researchers.
- Different candidate depths/models/read units prevent attributing score gains to repeated search alone.
- Search turns are not dollar cost; support flags do not estimate error prevalence or language calibration.
- Diagnostic five-case table lacks attributable source for the claimed exact ranks; remove unsupported numbers.
- Selection/reuse means cross-track differences are not an unbiased rerun reliability estimate.
- Baseline and agentic serving artifacts differ; Indic variant uses a separate embedding index.
- Provider aliases and missing worker digests prevent full replay claims.
- Official snapshot needs a citation and reproducible result chart.

Next: revise, generate deterministic figures, compile, inspect every page, verify score/manifest checks.

## Completed verification

- Official Google Sheet re-read October 10 (both full-coverage tables); NP slots, EM, recall, turns and ranks agree with the saved snapshot. Tables retain the organizer values.
- `python paper/verify_evidence.py` passes: all NP table numbers, headline deltas/ranks, trace mean search counts, coverage, supported counts by language, overlap identities, recorded reuse totals, PDF page bounds and resolved references.
- Architecture checked against baseline notes, `configs/serverless/browsecomp-plus.toml`, final config, host first-query/read-or-dismiss code, and paper-evidence context boundaries.
- Removed five-case exact ranks and the 37/54 rerun statistic: no reproducible supporting derivation was present in the branch/evidence pack. Kept supported qualitative observations and documented selection bias.
- Corrected BrowseComp author Amelia Glaese from primary arXiv metadata. BrowseComp-Plus publication metadata and Qwen report authors match their primary pages. FIRE dates/place match the official conference site.
- Both LuaLaTeX builds succeed at seven pages with resolved citations/references. All fourteen pages visually inspected; chart label overlap corrected and relevant pages rechecked. Remaining class title-block overfull warnings have no visible clipping; no body overflows.
- Figure sources now reproduce referenced PDF assets; no raw benchmark text or answer content added.

## Remaining limits and next action

The audit validates the draft against retained evidence, not a rerun of the benchmark.
The complete private trace release was not restored/recomputed. Its engineering
aggregates retain the original recorded provenance limitations. Per-language
organizer correctness labels are unavailable in the released sheet. Indic slot 2's
embedding-label discrepancy remains open. Confirm author/affiliation, registration,
and AI declaration before submission; this revision does not claim author sign-off.

Changes are local; PR #40 and CMT have not been updated remotely. The pre-existing
ledger edit and older `papers/` drafts remain outside this paper revision.


## Follow-up: architecture, compaction, and paired cases

This pass supersedes the earlier statement that private traces were not restored.
Both trace release archives were downloaded and verified against the ledger SHA-256.
Only trace/answer records and original inputs needed for this audit were restored;
query inputs live under ignored `decrypted-queries/`, all other raw data under ignored
`artifacts/private/`. No benchmark text, named answer, or raw source excerpt is added
to the paper.

- Original first dispatched query: exact equality in 750/750 Multilingual and 450/450
  Indic selected rows. First request failed in 3/19 rows; first successful search is
  not guaranteed original in those rows. Host replaced a proposed query in 479/280 rows.
- All selected trace configs record researcher thresholds 160k/16 recent messages,
  100k/4 recent tool results. Lead Deep Agents context management is described separately.
- Selected English/Welsh/Swahili address case: English 11 searches/9 reads/4 reports;
  Welsh 90/21/10; Swahili 52/8/5. English-cited documents are comparison anchors,
  not official relevance labels. Welsh retrieved one but did not read it; Swahili did
  not retrieve one. Unresolved answers match the frozen exports despite `supported`
  trace labels. No correctness or prevalence claim is inferred.
- Film pair: same title/year apart from Markdown formatting, with 4 vs 29 searches;
  narrative inspection found a female-performer interpretation in Welsh assignments.
  Counts, source selection, and output text were inspected in the private traces.
- Qwen Indic has a dedicated section/table: +0.22pp evidence recall@100 and +0.21pp
  gold recall@100; both clustered intervals include zero. Official EM -1.56pp.
  The leaderboard model-label mismatch remains disclosed.
- Reduced six figures to three: retrieval, agents/tools/context, recorded report sequence.
  Replaced aggregate-only appendix example with the detailed main-text paired case.
- Validation script covers new trace audit, case/export consistency, Indic recall
  values/intervals, and three-figure scope. Both PDFs are eight pages.
- Rendered all pages of both final PDFs and inspected figure labels, tables,
  pagination, and references. Corrected the finalizer label spacing; no body
  clipping or unresolved references remain. CEUR title-block warnings remain
  cosmetic in the inspected output.

Next action: final author review of the deidentified case paraphrases and publication
metadata, then any separately authorized submission. No paid inference or remote write.

## Concrete query walkthrough revision

- Replaced the abstract address-report figure with a selected English awards trace:
  searches 1-11 ended in a partial report, 12-15 in another partial report, and
  16-20 in a final report with an answer. The cited ceremony record first appeared
  at search 17. Verified 20 successful searches, 22 reads, three reports and frozen
  export equality through the extended private audit.
- Figure uses author-written question/action paraphrases and a small reviewed
  result illustration; no verbatim benchmark question, raw document excerpt,
  provider response or trace is committed. Public film/award facts were independently
  checked against the Academy's 2012 ceremony page during paper preparation.
- Preserved the distinction between a correct category/year, remaining unchecked
  clues, and absent organizer per-case judgments. The live Academy page was not an
  agent tool result. The run only searched the fixed corpus.
- Removed the duplicated prose walkthrough so the figure carries the sequence.
  Paired language failure analysis remains alongside the new successful-output case.
- Final build and evidence checks pass: Multilingual eight pages, Indic nine.
  Inspected the rendered walkthrough and subsequent tables/references in both
  PDFs. No body overflow or unresolved references; existing CEUR title warnings
  remain cosmetic. Query text and raw trace data remain in ignored private paths.

## PDF comments: query identity, examples and broader analysis

- Comment 1: clarified that movie titles are unknown in the input. The trace's
  final panel names Hugo as winner and all four other nominees, keeping discoveries
  separate from information supplied in the original question.
- Comment 2: included the original English address query as explicitly requested
  by the author. Whitespace-normalized text matches the archived first search.
  This is a scoped exception for one reviewed query, not release of raw inputs.
- Comments 3-4: replaced the opaque per-language self-support counts with a
  descriptive analysis of all 50 matched English/Welsh/Swahili question identities.
  Search medians are 15.5/13/14.5; summary-call medians are 1/1/0.5. Welsh used more
  searches than English in 24/50 pairs, Swahili in 26/50. Thus the address trace's
  unusually high effort is not a general shift in these selected runs. No causal
  or accuracy inference is made. The self-label limitation remains in plain prose.
- Reproducible aggregate script and table checks added; raw traces stay private.
- Final evidence checks passed, including exact displayed-query comparison and
  matched-table values. Rendered and inspected revised figure/query/table pages
  and following pages in both outputs. Multilingual remains eight pages; Indic
  remains nine. No new overfull body boxes or unresolved references.

## Language-effort charts

- Replaced the language-effort table with two quantitative panels: dot distributions
  of successful searches for all 50 runs per language, and matched fewer/equal/more
  search counts versus English. Highlighted address-case counts come from the
  separate trace audit. Medians use all 50 runs; distributions retain the full tail.
- Extended aggregate evidence with per-metric frequency counts. Checks expand
  frequencies, verify 50 observations and recompute medians. Paired counts are
  computed before dropping question identities. No run-level raw records published.
- The plot uses common axes, explicit counts/denominators, full language names,
  median marks and outlined case points. Direct labels complement color encoding.
- Both builds and evidence checks pass. Inspected charts and subsequent pages in
  the final PDFs: nine pages Multilingual, ten Indic. No clipping, unresolved
  references or new body overflow. Existing CEUR title warnings remain cosmetic.

## Multi-pass clarity revision

Two standard advisor passes completed with Sol, Astra and Gemini; Claude failed
in pass 1 and was interrupted as the sole remaining call in pass 2. See
`ADVISOR-REVISION-PLAN.md` for sanitized review and provider accounting.

Official results now appear first; method figures have explicit offline preparation,
retrieval handovers and evidence boundaries. Runtime/audit details move to the
appendix. The Indic comparison groups paired retrieval and official outcomes,
shows intervals beside deltas, and defines positive-document recall and clustered
bootstrap resampling from the existing evaluation implementation. Edited wording
avoids claiming tool-use necessity or treating partial reports as useless.

Both builds and evidence checks pass; exact query and matched-language calculations
were rerun. Rendered pages inspected (8 Multilingual, 9 Indic), including figures,
Indic intervals, appendix and references. No unresolved references or body overflow.

## October 11: annotated-PDF revision closeout

All 18 author annotations addressed in the shared source and track wrappers.
Redrawn retrieval/agent figures, explicit original-search step and complete
awards clues, all-language effort charts, and simpler audit prose. Removed
introductory diagnostic aside, recheck date, slot jargon, “Best” baseline label,
and the historical compaction paragraph. The Indic embedding evaluation remains.

Recomputed statistics from restored selected traces include cached search
responses, matching the submission serializer. Multilingual: median 14, P90 50,
maximum 100, 78/750 runs at 50+. Indic: median 14, P90 47, maximum 87, 41/450
runs at 50+. Charts cover every language and reconcile with official mean turns.
First-search ADMISSION_FULL errors affect 22 submission rows but 19 distinct
runs: three failing runs were reused across tracks. The serving code maps this
to HTTP 429 capacity admission failure, not an empty retrieved result.
The Welsh address example has 90 successful, distinct queries and no search
failures; its 21 reads are separate events.

Two additional read-only Sol advisor passes reviewed the comment responses;
the second identified the cache-hit and duplicate-row corrections above.
Both PDFs rebuilt successfully (8/9 pages), all final pages visually inspected,
with detailed inspection of architecture, awards trace, and effort chart.
Evidence verifier passes, including cached-turn reconciliation, all-language
distributions, failure deduplication, official scores, Qwen intervals, and
selected example counts. No model inference or benchmark rerun was performed.
Changes remain local; no submission or remote publication.

## October 11: highlight the 100/98-search outliers

The author requested emphasis on the English and Bengali maxima in Figure 4.
`audit_effort_outliers.py` selects each language maximum from the frozen traces
and checks its final answer against the submitted JSONL. Both are unresolved:
English 100 calls (99 backend + 1 cache), 6 reads, 10 reports; Bengali 98 calls
(97 backend + 1 cache), 29 reads, 10 reports. Neither has a search_failure event.
No organizer correctness label is inferred. The chart now rings the two points,
labels their maxima A/B, and states each read count and unresolved outcome.
The accompanying paragraph summarizes the requested entities and missing links
without publishing raw query text, source documents, or trace IDs.
Rebuilt PDFs remain 8/9 pages. Evidence checks and rendered-page inspection pass.

## October 12: simplified method narrative and post-median evidence

All 22 annotations addressed. Plain team/track titles, explicit team NP identity,
mean and maximum search counts in abstract. Removed baseline-gain rhetoric,
training aside, elapsed-time prose, redundant provenance caveat, capacity/retry
paragraphs, shared-attempt and reproducibility sections, and detailed AI-tool
attribution from the manuscript. Internal evidence remains in these records.

Methods now interleave seven compact figures: retrieval, one-shot reader with
fallback, agent/tool scope, context compaction, awards trace, language effort,
and late cited evidence. No changes to official scores or frozen submissions.
The read-or-dismiss rule remains visible within researcher tool scope.

`analyze_late_evidence.py` checks all 750 selected Multilingual trajectories.
Of 366 exceeding median 14 successful search calls, 73 first retrieve at least
one final-cited source after 14; 214 already have all final-cited sources by 14;
79 end without citations. Every cited ID was located in search results. This
is additional cited evidence, not an accuracy gain or an early-stop experiment.
The new count check agrees with the all-language distribution.

Retry clarification (read-only advisor source/trace audit): the client schedule
is three retries after the initial HTTP request, with waits 5/10/20 seconds.
The runner does not override it. Capacity admission failures are retryable
HTTP 429. The 19 distinct failing first logical searches are not 19 isolated
HTTP attempts. Afterward, 17 succeeded on the next logical search and 2 had
one further logical capacity failure. First successful calls repeat the
original question in 5 runs and reformulate it in 14. Successful-call telemetry
shows multiple HTTP attempts in 17/19, confirming active adapter retrying.
Failed calls do not retain each HTTP attempt, so the exact failed-attempt count
is unknown. Historical traces identify runtime c9478f; serving image digest
is absent from the full-run manifest. See integrations/browsecomp_plus.py
(retry schedule and loop), deep_research/tools.py (logical error/first-query
state), serving/app.py (capacity error), and run_browsecomp_deep_agent.py
(adapter construction). No code or experiment behavior was changed.

Evidence verifier passes; final PDFs remain 8/9 pages, with no unresolved
references or new body overflow. All pages inspected, including new figures.
Multilingual extracted text is about 2,942 words (including figure labels and
references), reduced from the preceding draft despite added analysis.

## October 12: six figure and execution-detail annotations

Replaced generic retrieval boxes with document stacks, overlapping passage
strips, embedding marks, and ranked results. Reduced agent scope figure height
from 3.25 to 2.45 inches and compaction from 2.05 to 1.55 inches. Removed the
one-shot fallback branch and retained its measured frequency in the caption.

The baseline manifest and notes record 295 raw-passage answer inputs among
1,050 unique pooled cases (28.1%): 114 valid reader records without facts plus
181 invalid records after repair. The historical `raw_fallback_rate` counts
only the latter; it is not the total raw-input rate.

Reader source (`deep_research/reader.py`, `_all_windows` and `_windows`) uses
four characters per approximate token: 192,000-character windows with
8,192-character overlap. The runner leaves `max_windows` unset, so longer
documents can span multiple windows. The appendix now distinguishes the
approximate document window from model context capacity. No reader setting
or experiment was changed. The Codex declaration now includes code generation.

Both manuscripts compile and the evidence verifier passes (8/9 pages).
Rendered method and appendix pages checked for legibility and clipping.

## October 12: compact style alternatives

Compared editorial strips, a route map, and a monochrome schematic using the
same retrieval stages and settings. Selected the editorial strips: pale bands
and color identify index preparation, one-shot retrieval, and repeated agent
retrieval; labels also identify every lane without relying on color.

Four method figure canvases total 5.29 inches in height, down from 8.35
(36.6% reduction), at the same 7.2-inch width. Individual heights are retrieval
2.05, role scope 1.85, one-shot reader 0.56, and compaction 0.83 inches.
Reduced the recorded case from 6.15 to 4.5 inches without deleting trace rows
or clues. Tool scope, source isolation, read-or-dismiss behavior, retained
context thresholds, fallback frequency, and all retrieval limits remain stated.

Removed forced breaks between methods and between the recorded cases; float
barriers keep scope and compaction beside their explanations. Final builds are
8 pages for each track (Indic previously 9). Evidence checks and source diff
checks pass. All rendered pages inspected via contact sheets; changed method
and recorded-case pages inspected individually for overlap and clipping.

## October 12: Section 4 rebuilt around search value and language recovery

Inputs: 750 Multilingual and 450 Indic selected trajectories (reused selected
rows count in their respective tracks), restored and first-query-audited as
previously documented. `analyze_search_progress.py` emits aggregate JSON only;
its combined trace checksum and detector configuration are saved in that JSON.
No new generated answers or paid model evaluations were run.

Multilingual: 15,522 successful calls (20.696 mean, rounding to official 20.70).
After 14: 366 continuing runs, 73 adding a final-cited source, 214 already
having all such sources, 79 without citations; 7,755 later calls. After 40:
114 continuing, 13 new-source, 58 already-found, 43 without citations; 2,207
later calls. Thresholds are nested; later calls are 50.0% and 14.2% of all
successful calls. New final-cited document counts are 198 and 31 respectively.

Indic: 8,935 successful calls. After 14: 219 continuing, 47 new-source,
127 already-found, 45 without citations, 4,241 later calls. After 40: 67
continuing, 9 new-source, 33 already-found, 25 without citations, 1,136 later
calls. This analysis measures source discovery, not EM gain or dollars saved.

Matched Multilingual recovery: 47 English runs cite sources. Excluding the
three English questions without citations yields 658 non-English comparisons;
two Tamil runs with no returned initial result set are excluded, leaving 656.
168 first-query result sets contain an English-cited source, 476 recover one
only in follow-ups, and 12 never recover one. 467 of the 476 also read an
anchor. Of these first recoveries, 40 occur after 14 searches and 5 after 40.
English initial results contain an own-cited anchor in 27/47 runs. Anchoring
on English citations favors English-selected sources and is not a gold-label
or randomized language comparison; no language-level accuracy is inferred.

Lingua 2.2.0 runs offline with 18 specified candidate languages. A label needs
score >=0.8 and runner-up margin >=0.2. Non-English Multilingual inputs have
13,865 successful follow-ups: 9,447 English, 259 other, 4,159 ambiguous. Of
the 476 source-recovering queries, labels are 371 English, 5 other, and 100
ambiguous. Local inspection confirms actual native-language repeats and
other-language reformulations, so follow-ups were not exclusively English.
Names/fragments can be mislabeled; classifier outputs are explicitly labelled
as such in the paper. Successful follow-ups include a successful response
after an initial failure, rather than silently treating that as the native
first query. Package release/runtime/license checked against PyPI and upstream.

The page-1 redundant comparison and per-language-score caveats are removed;
the comparison boundary remains in Limitations. One-shot caption now explains
114 empty fact outputs and 181 invalid structured outputs after repair, with
retrieved passages still available in all 1,050 baseline cases.

Section 4 now starts with budget yield and all-language recovery, followed by
the address/awards mechanisms and effort distributions. Eight figures per
note. Both PDF builds and expanded aggregate checks pass (nine pages each).
All rendered pages inspected, with individual source-yield, recovery, case,
method, and appendix pages checked for legibility and clipping.

Cross-check without English anchors: own final-cited sources are entirely
absent from first returned results in 463/662 eligible citation-bearing
Multilingual runs and 328/383 Indic runs. This is also reported to distinguish
a broad discovery-stage pattern from selection of English reference sources.
Reported query-language percentages use the Multilingual track, whose 15
languages are all included among the detector candidates.

Read-selection cross-check: all 467 recovered-anchor reads include a reader
result whose status is not `failed`; the analysis now requires this explicitly.
This verifies completed read operations, not the semantic accuracy of findings.

### October 14: annotated clarity revision

Addressed eight PDF comments in the shared manuscript: explicit document-ID
handoff; finalizer answers from its brief; shorter search-yield prose with exact
counts retained in the chart; recovery title names the English-cited reference;
address question uses a blue evidence box; execution table labels means per
question and explains LLM calls across roles; Lingua is identified as a post-run
query-language audit; document windows are explicitly part of reading, separate
from indexing. Retained the distinction between source discovery and answer
benefit. Updated evidence checks to inspect chart counts rather than require
repetition in prose. Both LuaLaTeX builds and the evidence verifier pass, both
PDFs remain nine pages, and rendered pages were inspected. Only the existing
CEUR title-block overfull warnings remain.

### October 14: full readability and claim audit

See `CLAIM-AUDIT-2026-10-14.md` for the claim-to-source ledger and limits.
Fresh trace and search-progress replays reproduce existing aggregates. Corrected
finalizer inputs (brief plus researcher findings), narrowed multilingual claims,
moved detailed audit counts to the appendix, removed repeated prose and excessive
Indic numerical narration, and replaced titles with descriptive compliant titles.
Retained the two examples with distinct purposes and explicit Multilingual scope.
Both builds and evidence checks pass; both PDFs remain nine pages.

### October 14: conservative appendix trial

Checkpoint: pre-trial commit `5bbf8e0`, also retained as branch
`codex/paper-before-appendix-2026-10-14`. The trial preserves all eight figures
and the address example. Main text now follows the awards question; detailed
source-yield, language, effort, context, embedding, and audit material is in
appendices. Both PDFs are ten pages including references; the main account
ends on page 5.

The author clarified that 20 searches was the intended limit. Selected trace
configs independently record `research.max_searches=120` in all 1,200 submitted
rows. The paper describes this mismatch as an unintended overrun, not a deliberate
budget experiment. No deeper code defect or counterfactual answer loss is asserted.

Added `evidence/awards-language-comparison.json`, reproducible via `audit_traces.py`:
English first source at 17/20 total searches, Swahili 5/14, Welsh 54/55,
Hindi 27/79. All read the reference source; all but Hindi cite it. Frozen exports
match the recorded answers. Hindi's first read returned two findings from other
award categories. Welsh output distinguishes 2011 films from the 2012 ceremony.
These are selected paths, not organizer accuracy labels.

Both builds and the evidence verifier pass. Rendered pages inspected. No new
body overflows; existing CEUR title-block warnings remain. No paid calls or
remote writes. Unrelated ledger changes and older `papers/` drafts preserved.

### October 14: whitespace and float placement

Compacted the role diagram vertically without shrinking its label fonts, removed
the tools-only background, shortened its repetitive caption, and relaxed table
placement. The role diagram now fits on the method page; the awards walkthrough
starts a page earlier. All eight figures and analysis content retained. Multilingual
is nine pages; Indic remains ten. The CEUR class, margins, and body font are
unchanged. Both builds and evidence checks pass; rendered pages inspected.

### October 14: remove low-value execution appendix

Recounted all 750 selected Multilingual traces: 70,107 `model_end` events,
with 70,107 distinct per-trace run IDs, versus 70,163 starts. Completed calls
per question = 93.476, rounding to 93.48. Saved sanitized count evidence in
`evidence/model-call-audit-2026-10-14.json`. This is not a search-call or billing
request count. Removed the execution table and long audit appendix from both
papers because they distract from the system description. Detailed evidence
remains in repository artifacts and prior commits. Kept only a short reference
population and offline language-method note beside the relevant analysis.
Renamed the model/version section “Models and data”; reduced gaps around floats
without changing text size or page margins. Deep Agents heading now says
“repeated search.” Both PDFs are nine pages; builds, evidence checks, and
rendered-page inspection pass.
### October 15: nine annotation comments

Clarified that repeated original queries are verbatim, in the same language;
`audit_traces.py` now records aggregate follow-up equality checks. Added concrete
Welsh and Hindi paths to the awards comparison. Hindi retrieved the page at 27,
first read it at 51 with a visual-effects question, extracted visual-effects and
editing entries, and ended without a verified matching lineup. Welsh's reports
checked animation candidates before the later cinematography discovery. Existing
structured reports and final outputs support these descriptions; no hidden
reasoning or new model evaluation is inferred.

Simplified the limit/configuration, language-effect, citation, and median-search
wording. Removed the organizer-release sentence and failed-first-request aside;
the comparison sample sizes remain in the caption and evidence.

Fresh audit of 1,200 selected rows, both LuaLaTeX builds, the evidence verifier,
and `git diff --check -- paper` pass. Both PDFs remain nine pages. All rendered
pages inspected; no clipping or new body overflow. The existing CEUR title-block
warnings remain. Unrelated ledger changes and older `papers/` drafts preserved.
### October 15: Indic-specific narrative and evidence

The Indic note now has an independent abstract/introduction, the embedding
comparison in the main text, an actual Indic Bengali awards walkthrough,
Hindi/Kannada comparisons, and Indic-only source-discovery/later-search figures.
Removed the Multilingual English/Welsh/Swahili examples and English-anchor
comparison from that PDF. The standalone architecture remains shared.

`audit_traces.py` regenerates `evidence/indic-awards-comparison.json` for all
nine selected Indic versions. The three displayed runs are not reused from
Multilingual. Bengali's first ceremony read returned Best Director entries;
its second returned the five cinematography films. Indic Hindi's first read
mixed art-direction and cinematography entries without the latter heading;
later reads also returned neighboring categories. The text preserves that
distinction rather than claiming an exact extraction whenever it was requested.

The nine-language source-discovery chart reconciles to 55 initial discoveries
and 328 later discoveries among 383 runs with citations and returned initial
results. It follows each Indic run's own citations, not English-run anchors.
These counts do not establish answer improvement or a causal language effect.

Fresh trace audit, both LuaLaTeX builds, evidence checks, rendered track-scope
checks, eight-figure checks, and whitespace checks pass. All 17 rendered pages
inspected; Indic is eight pages and Multilingual nine. No new body overflows;
the pre-existing CEUR title-block warnings remain. Changes remain local and
uncommitted; unrelated ledger and older drafts are untouched.
### October 15: simplify the embedding-comparison takeaway

Replaced the bootstrap-heavy paragraph with the observed takeaway: about 98%
overlap in returned top-100 documents, no clear retrieval improvement, and a
lower official answer score. Kept a short plain-language table note describing
question-group resampling and the lack of an official answer-score uncertainty
estimate. Exact resampling settings remain in the experiment evidence.
Indic rebuild, evidence verifier, whitespace check, and rendered-page inspection
pass; the PDF remains eight pages.

### October 16: bounded clarity pass after advisor review

Moved the accidental search-limit disclosure into Methods, clarified rereads in
the Bengali example, removed the pooled fallback percentage, and defined the
local retrieval measures and one-shot-only embedding comparison. Simplified
repeated caveats and updated the AI-use declaration from documented tool use.
The official scores, track-specific evidence, and eight figures per note remain.

Both fresh LuaLaTeX builds, `verify_evidence.py`, and `git diff --check -- paper`
pass. Inspected all 17 rendered pages and the revised Indic analysis at full
size. Indic remains eight pages and Multilingual nine, with no new body
overflows; pre-existing CEUR title-block warnings remain. Checkpoint `7969c90`
is preserved. The author reviewed the before/after comparison and authorized
a commit and PR on October 16. Both build targets and the evidence verifier
were rechecked before staging. Comparison copies remain local; unrelated
ledger edits and older drafts were left untouched.

### October 16: replace awkward wording

Replaced the abstract's "complete systems" comparison shorthand in both notes
with the concrete explanation that models and retrieval methods also differ,
so the scores do not tell us how much extra searches helped. Simplified the
metric explanation, shared-run caveat, citation analysis, overlapping threshold
groups, and uncertainty wording. Preserved the numerical results, figures,
scientific limitations, and separate Indic/Multilingual examples.

Both LuaLaTeX builds, `verify_evidence.py`, and the paper whitespace check pass.
Inspected all 17 rendered pages and the revised Multilingual abstract at full
size. Indic remains eight pages and Multilingual nine, with eight figures
each and no new body overflows. Existing CEUR title-block warnings remain.
The author requested a PR for this wording revision on October 16. Both build
targets and the evidence verifier were rechecked before committing. Issue #42
will identify the new revision, abstracts, and exact PDF hashes as part of the
PR handoff. Previous local upload copies are preserved; no CMT submission is
performed by this revision.
