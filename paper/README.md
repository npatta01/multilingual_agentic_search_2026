# FIRE 2026 working notes

Current drafts: `multilingual.tex` and `indic.tex`, sharing `working-note-body.tex`.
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

`draw_figures.py` rebuilds the four referenced PDF figures. Architecture figures
use the settings documented in the source evidence; the search-turn plot reads
`evidence/official-leaderboard-2026-10-10.json`. The old PNG assets remain for
history but are not referenced. Role-flow figures are native TikZ.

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
