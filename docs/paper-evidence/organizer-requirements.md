# Organizer requirements and working-note readiness

**Checked:** 2026-09-26 against the current
[MAST 2026 website](https://mast-benchmark.github.io/) and official
[`mast-validate`](https://github.com/mast-benchmark/mast-validate) repository.

This is the control sheet for what the organizers require, where the evidence
already lives, and what must still be collected. The website may change; recheck
it before submitting either working note.

## Run-submission contract

| Organizer requirement | Repository evidence | Status |
|---|---|---|
| Multilingual: 15 languages, 50 rows each | [`agentic-global-r1`](../../submissions/mast-2026/agentic-global-r1/README.md) | Captured: 750 rows |
| Indic: 9 languages, 50 rows each | [`agentic-indic-r2`](../../submissions/mast-2026/agentic-indic-r2/README.md) | Captured: 450 rows |
| One JSONL object per query with `query_id`, `language`, `retriever`, `llm`, tool counts, per-search-round document IDs, typed result steps, and final `Exact Answer:` | Frozen archives and their strict validation reports | Captured and validator-clean |
| One file per language; constant language, retriever, and LLM within a file | Frozen per-language files and validation reports | Captured |
| No more than three runs per team, track, and language | [Submission ledger](../../submissions/mast-2026/SUBMISSION_LEDGER.md) | Captured; slot use and priorities recorded |
| English evidence retrieval and a short English answer | Finalizer prompt, search traces, and frozen outputs | Captured |
| Preserve each search round because recall and search efficiency are evaluated | `retrieved_docids`, `tool_call_counts.search`, private trajectories | Captured |
| Validate with the official CLI; errors block upload and warnings cost score | Pinned validation commands and reports in each frozen artifact directory | Captured: zero errors and warnings |
| Keep the portal receipt ID and portal SHA-256 as proof of submission | Submission ledger | Existing baselines captured; final agentic files were emailed after the deadline, but organizer acceptance and portal receipts remain pending |

The official validator's `main` revision was
`642724aa243f777665af8d9f9b53eff0bed3b9bc` on 2026-09-26. This is the exact
revision already pinned by both agentic artifact READMEs.

## Evaluation contract

The organizers report:

- headline Exact Match accuracy over the English `Exact Answer`, with Opus 5
  judging semantically equivalent answers;
- retrieval recall against human-verified BrowseComp-Plus relevance labels;
- search efficiency as average search calls per query;
- per-language results and simple averages across language/resource groups.

The current public leaderboard is a baseline snapshot rather than our result.
As of 2026-09-26, its top displayed `gpt-oss-20b` baseline reports:

| Track | EM | Recall | Mean search turns |
|---|---:|---:|---:|
| Multilingual | 39.47 | 54.34 | 27.79 |
| Indic | 41.56 | 57.21 | 27.68 |

Do not compare our system with these values until the organizers publish our
scores under the same evaluation. The declared results date is 2026-09-30.

## Working-note contract

The organizers require **one working note per entered track**, so plan two
papers: one for Multilingual and one for Indic.

| Requirement | Evidence already available | Missing before submission |
|---|---|---|
| CEUR-WS single-column `ceurart` format, 6–10 pages including references | Organizer template link below | Create two formatted manuscripts; do not enable the template's `twocolumn` or `hf` options or alter its layout |
| Descriptive title without the team or track name | — | Choose two compliant titles |
| System description: retriever, LLM, agentic pipeline | [Evidence index](README.md), [architecture](architecture.svg), prompts, config, code | Convert to paper prose |
| Experimental setup and training/fine-tuning details | Full-run manifest, config, revisions, run record | Explicitly state whether any task-specific training occurred; current records show pretrained/provider-hosted components and no recorded fine-tuning |
| Per-language and per-resource-tier results | Frozen track/language identities | Add organizer results after 2026-09-30 and document the tier aggregation |
| Error analysis and qualitative observations | [Trajectory patterns](trajectory-patterns.md), private trace release, full-run failure counts | Select publication-safe cases and add organizer-score-linked errors |
| Limitations and future directions | [Evidence index](README.md), [approach history](approach-history.md), full-run record | Condense for each track |
| At least one registered author; no `Dr.`/`Prof.` prefixes | Registered team `NP` is recorded in the ledger | Record final author names, affiliations, order, and which author is FIRE-registered |
| CMT submission | [FIRE 2026 CMT portal](https://cmt3.research.microsoft.com/FIRE2026) | Record CMT paper IDs and receipts |

Useful organizer links:

- [MAST submission format and portal instructions](https://mast-benchmark.github.io/#submission-format)
- [MAST working-note requirements](https://mast-benchmark.github.io/#working-notes)
- [Official validator](https://github.com/mast-benchmark/mast-validate)
- [CEUR-WS Overleaf template linked by MAST](https://www.overleaf.com/latex/templates/template-for-submissions-to-ceur-workshop-proceedings-ceur-ws-dot-org/hpvjjzhjxzjk)
- [FIRE 2026 CMT portal](https://cmt3.research.microsoft.com/FIRE2026)

## Dates and proof still needed

| Date | Event | Repository action |
|---|---|---|
| 2026-09-25, 23:59 AoE | Extended run deadline | Passed; final agentic archives were emailed on 2026-09-26 and need organizer confirmation |
| 2026-09-30 | Results declaration and public leaderboard | Save per-language, tier, and aggregate scores with source/receipt |
| 2026-10-15 | Camera-ready working notes due | Submit both CEUR-WS notes and record CMT receipts |
| 2026-10-30 | Organizer overview paper due | Organizer milestone; no participant submission action stated |

Teams without a working note may be excluded from the final leaderboard. The
highest-priority missing evidence is therefore organizer acceptance of the two
emailed agentic archives, followed by official scores, author metadata, and two
working-note receipts.
