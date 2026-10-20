# Combined MAST draft — October 17, 2026

## Current handoff — October 19

The author approved committing and pushing the combined paper and its
supporting material to the existing `codex/mast-paper-submission` branch.
The drafting-only restrictions and local/uncommitted statements below record
earlier stages. This approval does not include CMT changes. Original papers
and unrelated ledger edits, `output/`, and `papers/` remain outside this commit.

Next action: commit the nine combined-paper files and verify the remote push.


## Objective and authorization

Prepare one combined working note for author review only. The user approved
preparing the combined draft through the existing writer task. Do not upload,
withdraw, send organizer messages, push, publish, run experiments, or make paid
model calls. Keep both original papers and unrelated local files intact.

The organizer's October 17 email, message `1a1486ebb4efe38e`, was read directly:
one paper covering all submitted runs; CEUR-WS single column; 6–10 pages
including references; descriptive title without team/track names; registered
author. Requested upload deadline: October 20, 2026, 08:00 PT / 11:00 EDT.
The later organizer email supersedes earlier one-note-per-evaluation-set advice.
CMT changes are outside this draft task.

## Source state and preservation

- Source checkout: `codex/mast-paper-submission`, HEAD `9c41436`.
- Originals: `paper/multilingual.tex`, `paper/indic.tex`, their shared body,
  abstracts, figures, evidence, and PDFs. Do not change these files.
- Pre-existing modified `submissions/mast-2026/SUBMISSION_LEDGER.md` and
  untracked `output/` and `papers/` directories are unrelated; preserve them.
- Original paper-file checksums were captured before authoring under ignored
  `tmp/pdfs/combined-oct17/preserved-originals.json`.

## Consolidation decisions

- Draft a separate `paper/combined.tex` and abstract, reusing existing figure
  assets read-only, with one separately named Bengali figure copy to improve
  its column spacing. Explain the shared one-shot and research-agent methods once.
- Cover all five team submissions: Multilingual slots 1/2 and Indic slots 1/2/3.
  Keep each evaluation set's denominator separate; do not pool reused runs.
- Keep the paired Indic embedding comparison, including the unresolved local
  versus leaderboard model-label difference and unchanged official scores.
- Use one awards question throughout: English follow-up retrieval, Bengali
  rereading, and the selected Welsh/Hindi/Kannada contrasts. Distinguish separate
  Hindi executions and examples from organizer case-level correctness.
- Retain aggregate source-discovery and later-search analysis. Define each
  denominator beside the table or figure. Put the English-reference language
  comparison and exact model/configuration details in a short appendix.
- Omit the separate address anecdote and duplicated method/results narrative.
  Original notes and audit history retain that evidence for future revisions.
- Preserve the accidental intended-20/configured-120 search-limit disclosure;
  do not portray overruns as an intentional experiment or an accuracy gain.
- Keep the plain-language caveat: models, retrieval, and reading context also
  differ, so the scores cannot identify how much extra searches helped.

## Verification and next action

Completed: the combined PDF is nine pages including references, with nine
figures. The latest full review clarified the matched 50-question design,
reader verification, enforced first query, and stopping mechanism; tightened
the Indic embedding claim; shortened repeated prose; and removed the requested
reviewer sentence. All numerical tables, figures, and original files are
preserved. Fresh evidence, arithmetic, whitespace, and full visual checks
pass. The official Indic model-name mismatch remains explicitly unresolved.
See `COMBINED-VALIDATION.md` for the current artifact hash and checks.
Remaining: author review/final AI disclosure and any separately authorized
CMT update.
All new files are local and uncommitted; no pushes or external writes occurred.


## October 19 revision

Restored the existing Multilingual and Indic language-effort plots, with
50 selected runs per language, into a new Appendix B. Captions define the
median, P90, and maximum; the text distinguishes search effort from answer
accuracy and reiterates the accidental search overrun. Implementation details
now form Appendix C. Both original plot assets are unchanged. Fresh evidence
verification passes, including coverage and P90/max reconciliation for all
24 language rows. The PDF is ten pages, within the organizer's 6–10-page
limit; the original appendix material and all original files remain intact.


## October 19 follow-up: remove redundant Indic effort plot

The user asked to remove the Indic effort plot if it added no new insight.
Removed only that plot and its cross-reference; retained the Multilingual
plot, all substantive Indic results/examples, and all original assets and
evidence. The paper is now nine pages, including references. The verifier
still checks both evidence datasets and confirms only the Multilingual
plot is included. Updated appendix/reference pages were visually inspected.


## October 19 clarity and duplication pass

- Consolidated observed query-language behavior and the language-detector
  explanation in Section 5.1; Methods now describes query construction.
- Removed repeated case-verification caveats from captions; retained a single
  category/year check and full-clue limitation in the example introduction.
- Removed repeated shared-run and model-label caveats from the conclusion;
  their substantive explanations remain in the introduction and results.
- Simplified the source-discovery denominator and search-threshold prose.
- Removed repeated fallback/context descriptions and the repeated stopping-
  rule conclusion. Fixed the abstract's grammar and expanded Exact Match.
- Five numerical tables and nine figure selections are unchanged. All 56
  original files match their preservation checksums. No new experiments.
- PDF remains nine pages. Every page was rendered at 1600-pixel height and
  inspected; after the last two sentence cuts, only pages 3 and 6 changed
  and were reinspected. Evidence checks pass, with no unresolved references
  or new body overflow. Prior combined source/PDF and revision notes remain
  under `tmp/pdfs/combined-oct19-clarity/`; final renders are in `final/`.


## Latest author annotation

Removed the selected shared-run/non-independence sentence from the
introduction, as requested. Only that manuscript sentence changed. The
nine-page rebuild and evidence checks pass; updated page 1 was inspected.


## Latest four annotation responses

Completed the model-name explanation, explicit purpose for the same-question
Bengali case, chart-reading guide/interpretation, and reader-window account.
The author confirmed that the 48,000-token window was unintended. Source
inspection and an inert execution of the actual window-splitting function
confirm complete three-window coverage of 100,000 estimated tokens; no
model calls or configuration changes were made. PDF remains nine pages;
evidence, preservation, whitespace, and affected-page visual checks pass.
All numerical results and figure assets are unchanged. See the latest
validation section for provenance and exact checks. Author review/final AI
declaration and any separately authorized CMT update remain pending.


## Latest annotations: query-language labels and reader-detail cut

Completed. The Bengali example now explicitly distinguishes its input
language from actual searches: search 1 Bengali; searches 2–15 English,
including source-finding search 10. Verified against the private selected
trace and saved detector cache, with manual inspection of three ambiguous
keyword queries. Added sanitized language-range evidence and updated only
the combined Bengali figure/script. No raw queries or IDs were added.

Removed the long reader-window explanation; retained the configuration in
Table 5. The nine-page PDF, evidence checks, four unchanged results tables,
original-file checksums, and affected-page visual inspection pass. Prior
coverage analysis remains available in supporting notes. No external actions.


## Latest full review completed

The second full pass checked clarity, repetition, result arithmetic, evidence
limits, component descriptions, and missing context. Added only the matched
50-question explanation and brief reader/stopping mechanisms, verified from
manifests, code, and prompts. Reworded the embedding comparison to avoid
attributing an official score difference to an unresolved model identity.
Removed the Gemini/Claude sentence as requested. No new figure, experiment,
or numerical result was added. All nine final pages were inspected and the
final evidence verifier passes. See the latest validation section.


## Latest request: simpler English for the first three changes

Completed using the technical-writing paper profile. Simplified the embedding
claim, explanation of question/language counts, and Bengali example, retaining
the evidence limits and exact results. Added a float barrier to prevent the
retrieval diagram from splitting the next subsection's paragraph. The final
nine-page PDF passes the evidence checks; affected pages 1, 3, and 4 were
visually inspected and all other pages are pixel-identical to the prior
checked version. Numerical tables, figure assets, and originals are unchanged.
