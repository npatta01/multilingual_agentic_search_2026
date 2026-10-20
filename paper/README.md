# FIRE 2026 working notes

Current drafts: `multilingual.tex` and `indic.tex`, sharing `working-note-body.tex`.

The October 15 Indic revision has its own abstract, introduction, main analysis,
and trace appendix. It foregrounds the embedding comparison, follows the Bengali
awards trajectory and actual Indic Hindi/Kannada versions, and uses source-discovery
and effort figures computed only from the nine-language Indic submission. The
architecture is shared; the Multilingual English/Welsh/Swahili examples are not
included in the Indic PDF. Indic is eight pages; Multilingual is nine.

The October 14 appendix trial keeps the core account on pages 1–5, with the
awards walkthrough and four-language comparison. Detailed trace analyses, the
address example, context management, and embedding comparison are in appendices.
The pre-trial draft is preserved at commit `5bbf8e0` and branch
`codex/paper-before-appendix-2026-10-14`. Both complete PDFs are within the
10-page organizer limit, including appendices and references.
This revision integrates PR #40 (9c3d7c7) and main (c67b78f). The older local
`papers/mast-2026/` drafts are preserved but are not the active manuscript.

## Build and verify

```bash
cd paper
python draw_figures.py
latexmk -lualatex -interaction=nonstopmode -halt-on-error multilingual.tex
latexmk -lualatex -interaction=nonstopmode -halt-on-error indic.tex
python verify_evidence.py
```

`draw_figures.py` rebuilds the shared and Multilingual figures; `draw_indic_figures.py` rebuilds the Indic walkthrough, source-discovery, and later-search figures. Each note contains eight figures. Architecture figures use settings checked against code and selected-trace configuration. The recorded-case figure follows an English awards query through 20 searches, two unresolved reports, a narrower director-based search, and the final answer. Figure wording is paraphrased. The address comparison includes its original English query at the author's explicit request; document excerpts and raw traces remain private. The official scores are retained in a table rather than duplicated in a plot. Older figures remain for history but are not referenced. The Indic embedding evaluation is in its main text.

The unmodified bundled CEUR class uses the single-column layout. `VALIDATION.md`
records evidence checks, corrections, verification, and remaining author actions.

## Sources

- Live organizer leaderboard, re-read October 10: snapshot in `evidence/` and a bibliography citation.
- `docs/paper-evidence/`: method, organizer requirements, and sanitized trajectory patterns.
- `reports/experiments/mast-agentic-deep-research-full-v1/`: executed configuration, trace aggregates, limitations.
- `reports/experiments/mast-luna-reader-baseline-v1/`: one-pass pipeline and reader diagnostics.
- `reports/experiments/mast-indic-embedding-luna-v1/`: alternate embedding and retrieval comparison.
- `submissions/mast-2026/`: selected manifests, frozen exports, and portal receipts.

## Before submission

Confirm author name/affiliation, registration, and final AI-use declaration;
review this revision. The inherited author metadata is preserved, not independently
verified. Indic slot 2 has an unresolved embedding-label discrepancy between
local provenance and the official leaderboard. The aggregate release supplies
no per-language scores for our runs. CMT submission and receipts remain pending.
No submission or remote publication is performed by this revision.

## Private trace audit

`audit_traces.py` recomputes original-query equality across all 1,200 selected
track rows, checks researcher compaction settings, and emits deidentified case
metrics. `evidence/trace-audit-2026-10-10.json` is the sanitized output.

Local audit inputs (ignored):
- Checksummed release archives under `artifacts/private/paper-audit/`.
- Finalized `trajectory.json` and `answers.jsonl` archive members preserved under
  `artifacts/private/paper-audit/restored/<archive member path>`.
- Archived `decrypted-queries/*.jsonl` members restored only under
  `decrypted-queries/paper-audit/<path below decrypted-queries/>`.
- `artifacts/private/paper-audit/case-map.json` and `walkthrough-map.json`: publication aliases mapped to
  benchmark IDs. Kept private to avoid publishing selected query identities.

Run `python paper/audit_traces.py` from the repository root after restoring those
inputs. Archive hashes are in the submission trace ledger and were verified before
inspection. This step makes no model/provider calls. Completed model calls are
`model_end` events; summary calls are model starts with a summarization ancestor;
reads are `document_read` events, not reader model calls. Example outputs are also
checked against the frozen submission JSONL. First-query equality includes failed
attempts and counts reused cross-track rows twice. The case narrative is an authoring
paraphrase checked against reports; it is not inferred from counts alone.

## Matched language analysis

Run `python paper/analyze_language_effort.py` after the private trace audit.
It uses the verified local `selected_paths.json` and `case-map.json`, checks that
all 15 Multilingual languages and all 9 Indic languages each cover their track’s
same 50 question identities. It emits aggregate effort metrics to
`evidence/matched-language-effort.json` and `evidence/indic-language-effort.json`,
and deduplicated first-search failures to `evidence/first-search-failures.json`. It also
checks the author-requested English query quotation against its recorded search.
Counts describe selected runs, not answer correctness or causal language effects.

The language-effort figure replaces the median table with a distribution of all
50 selected runs per language, with median/P90/maximum columns. Successful
search calls include both `search_result` and `search_cache_hit`, matching the
submission serializer and official mean turns. Paired comparisons remain in prose. Public
chart inputs are frequency counts and paired aggregate counts; no query IDs or
raw answers are needed to rebuild it. `draw_figures.py` exports PDF and PNG.

`ADVISOR-REVISION-PLAN.md` records two independent advisor passes, accepted and
rejected recommendations, reviewer availability, data-use boundaries, and the
final source/render verification. Results now precede methods; detailed audits
and execution settings are retained in the appendix.

`python paper/audit_effort_outliers.py` verifies the author-highlighted English
and Bengali maxima against private traces and frozen submitted answers. It emits
only counts and unresolved-outcome flags to `evidence/effort-outliers.json`;
The language-effort figure uses those inputs for its A/B highlights.

`python paper/analyze_late_evidence.py` measures when final cited sources first
appear for selected Multilingual runs above the 14-search median. The output
`evidence/late-cited-evidence.json` contains aggregate counts only. This analysis
does not score intermediate answers or estimate an early-stopping accuracy gain.
The methods now interleave retrieval, one-shot reader, tool scope, and
context-compaction figures. Internal retry/counting details remain in the
validation records, not the manuscript.

The compact method style uses editorial strips for retrieval, a labeled role
map, and short evidence/history strips. `figures/method-style-comparison.png`
shows the selected treatment beside route-map and monochrome alternatives;
`draw_figures.py` rebuilds this local comparison with the final figures.

`analyze_search_progress.py` is the current Section 4 audit: both tracks at
14/40 successful searches, source-discovery recovery against matched English
citations, and uncertainty-aware follow-up language labels. It emits only
`evidence/search-progress.json`; private traces and query-label caches stay
under `artifacts/private/paper-audit`. Rebuilding figures needs only the
committed aggregate JSON, not those private inputs.

To rerun the private audit locally (Python 3.12+), after restoring and auditing
selected traces as above:

```bash
python -m pip install --target tmp/paper-analysis-deps lingua-language-detector==2.2.0
python paper/analyze_search_progress.py
```

See `reports/experiments/paper-search-progress-2026-10-12/notes.md` for the
hypothesis, input identity, method, outcomes, and interpretation limits.
