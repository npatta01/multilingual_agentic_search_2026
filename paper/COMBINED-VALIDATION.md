# Combined-paper validation — October 17, 2026

## Current commit/push check — October 19

The author has approved a Git commit and push of the combined paper and
supporting material. Earlier no-push and uncommitted statements below describe
the drafting stages. CMT changes remain outside this authorization.

Fresh `python paper/verify_combined.py` passes for the nine-page PDF. Its
SHA-256 remains `5d0e15e880158cec178b4bb0bb43fb6b105d5b21767f39750d6db920251cdc96`.
The fetched remote task branch matches the local starting HEAD `9c41436`.
Only the nine combined-paper files will be staged; the original manuscripts,
unrelated submission ledger edits, `output/`, and `papers/` are excluded.


## Scope and outcome

The combined draft is for author review only. It covers all five submissions
in one CEUR-WS single-column manuscript, **9 pages including references**, with
nine figures (updated October 19 after removing the redundant Indic effort plot). No new inference, paid calls, experiments, CMT actions, uploads,
withdrawal, push, publication, or organizer messages were performed.

The organizer's October 17 email (`1a1486ebb4efe38e`) was read directly. It asks
for one 6–10-page paper describing all submitted runs and sets October 20,
08:00 PT / 11:00 EDT as the upload deadline. It supersedes earlier guidance
that led to two notes. Any future CMT changes remain outside this draft task.

## Sources and preservation

- Starting writer HEAD: `9c41436`; fresh upstream read shows merged `origin/main`
  at `2e567c8`. The original `paper/` files have no differences between those
  revisions, so the source papers match the approved merged wording revision.
- 56 original source, bibliography, manuscript, script, and figure files
  were checksummed before drafting and remain byte-identical.
- `multilingual.tex`, `indic.tex`, shared body, abstracts, original figures,
  evidence JSON, and both original PDFs are untouched.
- Pre-existing ledger edits and untracked `output/` and `papers/` remain intact.
- New files are local and uncommitted. The combined PDF SHA-256 is
  `5d0e15e880158cec178b4bb0bb43fb6b105d5b21767f39750d6db920251cdc96`.

## Consolidation choices

The shared corpus, retrieval, one-shot reader, agent roles, original-query
behavior, model assignments, and accidental search overrun are explained once.
One official results table includes Multilingual slots 1/2 and Indic slots
1/2/3, with separate question counts. A second table retains only the paired
Indic retrieval measures, avoiding repetition of official scores.

The awards question is the running example throughout. English shows a
follow-up locating the nomination list; Bengali shows a focused reread after
extracting the wrong category. A combined case table retains Welsh late
source discovery, the unresolved Multilingual Hindi run, and distinct Indic
Hindi/Kannada executions. The new Bengali figure copy fixes cramped column
headers; the original figure and its generation script are unchanged.

The source-discovery table uses each run's own final citations with separate
eligible denominators. The later-search figure retains both evaluation sets.
A short appendix preserves the English-reference language comparison, context
management, reading windows, and component versions. The separate address
anecdote remains in the original papers and supporting material. On October
19, both per-language search-effort plots were initially restored into Appendix B.
Following user review, only the Multilingual plot remains; the Indic plot
repeated the broad effort pattern without adding a distinct finding. Both
plot assets and evidence datasets remain preserved.

## Claim-to-evidence checks

| Draft content | Evidence and interpretation |
|---|---|
| All five official rows, slots, EM/recall/search means, and 750/450 coverage | `evidence/official-leaderboard-2026-10-10.json`; parsed row-by-row by `verify_combined.py`. Official values are unchanged; no pooled score is invented. |
| Paired Indic evidence/gold recall, deltas, and 95% ranges | `reports/experiments/mast-indic-embedding-luna-v1/retrieval-comparison.json`; both ranges include no change. The local model label versus leaderboard label remains unresolved and explicitly disclosed. |
| Own-citation discovery: Multilingual 199 + 463 = 662 eligible; Indic 55 + 328 = 383 | `evidence/search-progress.json`. Includes only returned initial result sets with final citations; it measures source discovery, not answer accuracy. |
| Post-14/40 categories, median 14, P90 50/47 | Same progress JSON and `evidence/matched-language-effort.json` / `indic-language-effort.json`. Counts reconcile; no stopped-answer accuracy was measured. |
| English/Welsh/Swahili/Hindi awards paths | `evidence/awards-language-comparison.json`, `trace-audit-2026-10-10.json`, previously checked prose/figure and claim audit. First-found/read counts and exported outcomes agree. |
| Indic Bengali/Hindi/Kannada paths | `evidence/indic-awards-comparison.json`. The focused reread and mixed-category flags agree with the narrative; these are separate executions from the Multilingual examples. |
| English-reference appendix: 656 comparisons, 47 English-citing questions | `evidence/search-progress.json`; original `language-recovery.pdf`. References are selected by English citations, not independent relevance labels. |
| Models, data, retrieval, and context settings | Executed manifest/configuration and `docs/paper-evidence/README.md`; corpus counts also agree with the retrieval-bundle manifest. Approximate reading windows are separate from index passages and model context limits. |
| Intended 20 / configured 120 search limit | Prior author clarification and `evidence/awards-language-comparison.json` configured ceilings, consistent with full-run records. Overruns are described as accidental, not a budget experiment. |
| Case correctness boundary | The existing Academy check verifies category/year, not every clue or a counterfactual stopped answer. No internal support flag is treated as correctness. |

## Verification performed

```bash
python paper/draw_combined_figures.py
latexmk -cd -lualatex -interaction=nonstopmode -halt-on-error paper/combined.tex
python paper/verify_combined.py
python paper/verify_evidence.py
git diff --check -- paper
```

All checks pass. The current PDF has nine figures, five tables, and eleven
references. Every page of the initial eight-page version was inspected at
1600-pixel page height. After the October 19 addition, pages 7–10 were
rendered and inspected again at that size. Pages 1, 2, and 4–6 are pixel-identical
to the prior draft; page 3 differs only in the corrected Appendix C reference. No clipping, overlap, unresolved
reference, or new body overflow remains. Existing CEUR title-block warnings
(407.66833 pt and 4.5 pt at the title command) persist without visible clipping.

## Author decisions and limits

- Review the combined text and proposed descriptive title before any upload.
- The AI declaration deliberately says that this combined draft awaits author
  review. Final disclosure/responsibility wording should be confirmed after
  that review; Gemini and Claude feedback refers to earlier drafts.
- The Indic model-label discrepancy remains disclosed; the draft does not
  resolve it by changing official scores or claiming which model the
  organizers evaluated.
- Choose which existing CMT entry to retain only as part of a separately
  authorized submission update. No entry was updated or withdrawn here.

## Build and artifact locations

- Main source: `paper/combined.tex`.
- Abstract source: `paper/combined-abstract.tex`.
- PDF: `paper/combined.pdf`.
- Combined-only figure script: `paper/draw_combined_figures.py`.
- Combined-only figure: `paper/figures/combined-indic-recorded-case.pdf`.
- Existing reused figures, class, and bibliography remain under `paper/`.
- New verifier: `paper/verify_combined.py`.
- Review renders: ignored `tmp/pdfs/combined-oct17/review/`.


## October 19 restoration checks

- Both existing language-effort PDFs are included at full text width in
  Appendix B; all 15 Multilingual and nine Indic language rows remain legible.
- `python paper/verify_combined.py` passes. It also reconciles 50 runs per
  language and each language's P90/max with its saved frequency distribution.
- All 56 original files match their pre-consolidation checksums.
- No new body overflow or unresolved references; only the two existing CEUR
  title-block warnings remain. No plot regeneration or new experiment was run.
- Updated renders: `tmp/pdfs/combined-oct19/page-07.png` through `page-10.png`.
- Prior combined source/PDF preserved under `tmp/pdfs/combined-oct19/before.*`.


## October 19 follow-up: redundant plot removed

- Removed only the Indic language-effort figure and its manuscript references.
  Indic official scores, the embedding comparison, Bengali reread, Hindi/
  Kannada cases, and aggregate source-discovery analysis remain in the paper.
- The rebuilt PDF is nine pages including references and has nine figures.
- `python paper/verify_combined.py` passes, including both language-effort
  evidence datasets and the expected inclusion/exclusion of the plot assets.
- All 56 original files remain checksum-identical. No assets were deleted.
- Pages 7–9 were rendered at 1600-pixel height and visually inspected; no
  clipping, overlap, or broken references. Only existing title-block warnings.
- Current review renders and pre-removal PDF/source:
  `tmp/pdfs/combined-oct19-remove-indic-effort/`.


## October 19 final clarity pass

Reduced duplicate explanations, clarified the source-discovery denominator,
and simplified query-language and later-search prose. Case selection and
category/year verification are described once in the example introduction;
the model-label mismatch and shared-run qualification remain beside their
relevant results/setup. All scientific limitations remain, including the
accidental 20/120 overrun and the absence of scored fixed-budget runs.

- `python paper/verify_combined.py`: pass on the final nine-page PDF.
- All five table bodies and all nine figure selections exactly match the
  pre-pass combined source. All 56 original files remain checksum-identical.
- Edited source whitespace checks pass. All final pages rendered and inspected
  at 1600-pixel height. Only pages 3 and 6 changed after the last two cuts;
  both were reinspected. No clipping or new body overflow; references resolve.
- Extracted PDF word count: 3,904 before, 3,643 after (including figures and
  references). This is a local editorial diagnostic, not a manuscript metric.
- Current review renders: `tmp/pdfs/combined-oct19-clarity/final/`.
- Earlier verification/render entries above describe the intermediate drafts;
  this section and the top-level SHA-256 describe the current PDF.
- No CMT actions, commits, pushes, publication, or paid calls performed.


## Author annotation: introduction sentence removed

Removed only the sentence about shared runs/non-independence from the
introduction at the author's request. The evaluation sets remain reported
separately; no scores or other manuscript text changed. Rebuilt PDF remains
nine pages and passes `verify_combined.py`. Page 1 was rendered and inspected;
extracted text/layout for pages 2–9 is identical to the prior version.
Review snapshot: `tmp/pdfs/combined-remove-intro-sentence/`.


## Four author annotations: model name, Bengali example, effort plot, reader windows

- Replaced the generic/frozen-record language with the specific mismatch for
  Indic submission 2: saved files name `qwen-indic-v1`; the leaderboard names
  `Qwen3-Embedding-8B`. The official score remains unchanged. The paired local
  retrieval comparison is explicitly separate. The results-table note points
  to Section 3.1 instead of repeating the full explanation.
- Section 4.2 explicitly uses the Bengali version of the same awards question.
  Its purpose is to show the reading-stage wrong-category extraction and
  focused reread, complementing English follow-up source discovery.
- Appendix B now explains language rows, individual dots, horizontal search
  counts, median bars, P90/max columns, and highlighted unresolved English/
  Bengali runs. These are exported outcomes, not organizer case judgments.
- The author clarified that the small 48,000-token reader window was
  unintended. This intent comes from the author's annotation, not an inference
  from the configuration. The paper now also explains that longer documents
  span multiple windows rather than being truncated at 48,000 tokens.

### Reader coverage check

Inspected `deep_research/reader.py` `_all_windows`, `_windows`, and the selector/
writer sequence; `scripts/run_browsecomp_deep_agent.py` leaves `max_windows`
unset. The implementation estimates four characters per token and uses
192,000-character windows with 8,192-character overlap.

Executed the unmodified production `_all_windows` function in an isolated
namespace on inert 400,000-character text (100,000 estimated tokens). It
returned estimated-token ranges 0–48,000, 45,952–93,952, and 91,904–100,000.
The check confirmed three windows, full character coverage, and 2,048-token
estimated overlap. No provider/model call occurred. This verifies window
coverage, not extraction correctness or the effect of the unintended size.

### Final checks

The rebuilt PDF remains nine pages and passes `verify_combined.py`. All five
numerical tables and all nine figure selections match the prior version;
all 56 original files remain checksum-identical. Edited whitespace is clean.
Rendered pages 3, 4, 7, and 8 were inspected at 1600-pixel height; other pages'
extracted text/layout is unchanged. No new overflow or unresolved references.
Current renders and pre-edit copies: `tmp/pdfs/combined-four-annotations/`;
`page-3-final.png` supersedes the earlier page 3 render.


## Latest annotations: actual search languages and redundant reader detail

### Bengali search-language evidence

Inspected the selected Indic Bengali awards trace through the private
selected-path and walkthrough maps. Search 1 is Bengali; searches 2–15 use
English language or English keyword queries. The ceremony page is first
found by English search 10. The existing Lingua cache classifies 11 follow-ups
as English and leaves searches 12, 13, and 14 ambiguous. Manual inspection
confirms those three are English keyword searches dominated by names and
award terms. No raw query text or benchmark identities were added to Git.

Sanitized evidence: `evidence/combined-bengali-query-languages.json`, including
the selected trace hash, language ranges, and manual-resolution provenance.
The combined-only figure script checks these ranges before drawing. Figure 5
now separates the Bengali input question from the query languages (1 Bengali;
2–15 English). The case paragraph records that the source-finding query was
English. This is one observed trajectory, not a causal language comparison.

### Reader-detail cut

Removed the document-reading paragraph and 100,000-token worked explanation:
these were configuration details rather than a new result. The configuration
is retained compactly in Table 5, including the unintended 48,000-token size,
2,048-token overlap, and multiple-window handling of longer documents. The
full earlier coverage check remains in these supporting notes.

### Validation

Regenerated only the combined Bengali figure and rebuilt the PDF. The paper
remains nine pages. `verify_combined.py` passes and checks the sanitized
language evidence and figure labels. All four result/analysis tables remain
unchanged; Table 5 gained the reader-settings row. All 56 original files
remain checksum-identical. No queries, documents, or raw traces were published;
no model/provider calls or new experiments ran.

Affected pages 4, 5, 6, 8, and 9 were rendered at 1600-pixel height and
inspected. The final settings row is aligned and references resolve; only
existing title-block warnings remain. Review renders and pre-edit copies:
`tmp/pdfs/combined-search-language/`. `page-9-final.png` is the final page 9.


## Second full readability and error pass

Completed the requested removal of the Gemini/Claude editorial-review
sentence from the AI declaration. The Codex assistance disclosure remains.

### Substantive findings and changes

- Tightened the Indic embedding claim in the abstract, Section 3.1, and
  conclusion. The paired local test supports no clear retrieval improvement.
  The official submission recorded as the variant scored lower, but the
  unresolved model-name mismatch prevents treating that official difference
  as an unqualified measured effect of the embedding swap.
- Added essential dataset context: within each evaluation set, the language
  versions are translations of 50 underlying questions. Fresh checks of the
  selected Global/Indic manifests found 750/450 rows, 15/9 languages, exactly
  50 underlying identities each, and equal question-identity sets per language.
  No benchmark identities or query text were printed or added to the paper.
- Added a brief explanation of how the isolated reader checks selected text
  against the document before the writing step. Verified against
  `reader-select.md`, `reader-write.md`, and the implemented selector/writer
  boundary; this is textual provenance checking, not an answer-correctness test.
- Explained that the first query is enforced by the search tool and that the
  lead decides when to stop, subject to separate limits. Checked the lead
  prompt, canonical configuration, and tool/runner implementation.
- Shortened the Bengali paragraph and simplified the source-discovery opening
  and evidence/gold label explanation. Kept the verified language-switch labels.
- No additional figure or experimental analysis is needed to state the current
  descriptive claims. Fixed-budget answer-accuracy comparisons and the official
  Indic model identity remain evidence limits, not findings supplied by edits.

### Verification

`python paper/verify_combined.py` passes on the final nine-page PDF. All five
numerical table bodies, nine figure selections, and 56 preserved original
files remain unchanged. The search-count medians and P90 values were freshly
recomputed from the saved distributions (14 in both sets; P90 50/47).
Edited-source whitespace checks pass. All nine pages were rendered at
1600-pixel height and inspected, including captions, tables, page transitions,
appendices, AI declaration, and references. After the final jargon correction,
only page 2 changed; it was rendered and inspected again. There are no new
body overflow or unresolved-reference warnings; existing CEUR title warnings
remain without visible clipping.

Pre-edit source/PDF and review renders: `tmp/pdfs/combined-second-review/`.
`page-2-final.png` supersedes the earlier page 2. No new experiment, paid model
call, commit, push, publication, or CMT action was performed.


## Plain-English rewrite of the three selected passages

At the author's request, simplified only the embedding-result explanation,
question-count explanation, and Bengali example, plus the matching abstract
sentence. The model-label qualification, all numerical results, all tables,
and all figure assets remain unchanged. The text now says that each set has
50 questions with multiple language versions, and describes the English and
Bengali examples as finding the page versus getting the right facts from it.

Shorter text initially allowed the retrieval diagram to interrupt the
one-shot paragraph. Added a float barrier before Section 2.2 so the diagram
stays before that subsection. The final PDF is nine pages and passes
`verify_combined.py`. The only rendered pages that differ from the prior
checked PDF are 1, 3, and 4; all were inspected at 1600-pixel height. All other
pages are pixel-identical. Only existing title-block warnings remain.

All 56 original files remain checksum-identical; edited whitespace is clean.
Snapshots and final review renders: `tmp/pdfs/combined-simple-three/` and its
`final/` directory. No experiments, publication, or CMT changes occurred.
