# Search progress audit for Section 4

Hypotheses: (1) searches after the median and after 40 sometimes discover new
sources but have diminishing yield; (2) follow-ups recover sources missed by
native-language initial queries, often through English reformulation.

Inputs: frozen selected Multilingual (750) and Indic (450) trajectories,
`selected_paths.json` produced by the existing private restore/audit. The
aggregate SHA256 identity of all 1,200 selected trace rows is in
`paper/evidence/search-progress.json`. Shared rows remain in each track's
statistics. The 50 matched question identities per language were previously
verified. Private query text, source IDs, and case IDs are not emitted.

Configuration: successful search-result and cache-hit events; thresholds 14
and 40 are successful search-call ordinals. Source discovery uses final cited
document IDs, verified present in search results. Cross-language anchors use
English-run citations, not qrels. Initial failures are excluded from returned
initial-result comparisons. All successful queries after the first logical
attempt count as follow-ups. Lingua 2.2.0 (Apache-2.0; Python >=3.12) with 18
specified language candidates runs locally; score >=0.8 and margin >=0.2 are
needed, otherwise ambiguous. Package/model settings are in aggregate JSON;
query SHA256 labels are cached privately. The detector is not a language gold
label and short names or mixed strings can be misclassified.

Artifacts: `paper/analyze_search_progress.py`, `paper/evidence/search-progress.json`,
source-yield and language-recovery figures, shared Section 4 text, and expanded
`paper/verify_evidence.py`. The old median-only aggregate remains as a cross-check.

Outcome: Multilingual new-source rates among continuing runs decrease from
73/366 after 14 to 13/114 after 40; later call volumes are 7,755 and 2,207.
Indic rates decrease from 47/219 to 9/67; call volumes 4,241 and 1,136.
For 656 returned native initial result sets, 168 contain an English-cited
anchor, 476 recover one only later, and 12 never recover one. 467 recoveries
also read the source. 371/476 discovery queries are labelled English, five
other languages, and 100 ambiguous. Only 40 recoveries first occur after 14
and five after 40. Full per-language counts are in aggregate JSON.

Cost: local CPU audit and offline statistical language identification only;
zero provider calls, no GPU infrastructure, no paid answer replay. Search-call
counts are a historical resource proxy, not measured monetary savings.

Decision: retain the descriptive findings and replace anecdote-led Section 4.
Reject causal claims that initial query language lowered EM, switching to
English alone caused recovery, or every later call without a new citation was
wasted. No-citation answers are not counted as incorrect. Already retrieved
sources can still need reading/verification. A matched, scored stopping
comparison is needed to select a search budget; none was run in this audit.

Verification: fresh aggregate replay, reconciliation against independent
language-effort distributions, baseline extraction-outcome checks, source/figure
checks, both LaTeX builds, and rendered page inspection. Both notes are nine pages.
