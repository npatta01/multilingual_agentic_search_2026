# FIRE 2026 working-note drafts

Two CEURART single-column drafts, one per entered track:

- `multilingual.tex` → `multilingual.pdf` (6 pages)
- `indic.tex` → `indic.pdf` (6 pages)

Both wrappers include `working-note-body.tex` plus a track-specific official
results table. References include the MAST site, BrowseComp, BrowseComp-Plus,
the Qwen3 embedding report, and Hugging Face model cards for Qwen3-Embedding-8B,
Qwen3-Reranker-0.6B, and (Indic only) qwen-indic-v1. Luna models have no public
card; they are identified by exact provider alias and reasoning config in the
pins table. The checked-in `ceurart.cls` comes from the CEURART v0.6.4
release (2026-07-19); the class identifies itself as v0.6.2, matching the v0.62
organizer-linked Overleaf template. Its LPPL license is in
`vendor/CEURART-LICENSE-LPPL.txt`.

## Figures

Architecture diagrams are recreated TikZ vectors in the shared body, not pasted
screenshots: Figure 1 (one-shot vertical chain with validation fallback) and
Figure 2 (Deep Agents lead → focused researcher → isolated reader → finalizer
with report returns). Official-result charts are generated from the organizer
leaderboard release:

```bash
python3 -c "..."  # see working-note-body build; outputs below
```

- `figures/official-multilingual.png`
- `figures/official-indic.png`
- `figures/turns-vs-em.png`
- `figures/corpus-build.png` (one doc to overlapping passages)
- `figures/retrieval-lanes.png` (Lane A one-shot depths, Lane B agent depths)
- `figures/e2e-waves.png` (retained canary wave totals for Appendix A)

The old `luna-reader-baseline-v1.png` / `deep-agent-architecture.png` PNGs are
superseded and no longer referenced.

## Build

From this directory:

```bash
latexmk -lualatex multilingual.tex
latexmk -lualatex indic.tex
```

Generated LaTeX files are ignored. Both PDFs are 6 pages, within the
organizer's 6–10 page limit including references.

## Official scores used

- Multilingual: Deep Agents slot 2 — 94.27% EM, 94.76% recall, 20.70 turns
  (rank 4/20); one-shot slot 1 — 42.40% EM, 71.32% recall, 1.00 turn.
- Indic: Deep Agents slot 3 — 92.67% EM, 93.82% recall, 19.86 turns (rank 1/20);
  one-shot slot 1 — 27.56% / 69.71%; Indic-embedding slot 2 — 26.00% / 70.20%.

The release supplied track-level aggregates only; both notes state that
per-language and tier scores were not included rather than reconstructing them.

## Required before submission

1. Author review of both PDFs (names, affiliation, and FIRE registration
   already filled as NP Labs / Nidhin Pattaniyil — confirm exact CMT order).
2. Record CMT paper IDs and receipts after upload.
3. Confirm each compiled paper still passes the current CEUR/FIRE camera-ready
   checks.
