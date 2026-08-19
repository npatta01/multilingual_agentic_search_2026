# Experiment records

Each `reports/experiments/<experiment_id>/` directory is the source of truth for
one experiment. Copy `_template/` to a stable experiment ID before a run, then
record the exact configuration and decision evidence without overwriting older
variants.

Required files:

- `manifest.yaml`: identity, pinned inputs, system configuration, artifacts,
  metrics, cost, decision, and privacy declarations.
- `notes.md`: answer-first summary, method, results, observations, limitations,
  decision, and artifact locations.

Large outputs, caches, decrypted queries, raw documents, provider responses,
prompt/event traces, and generated answers stay ignored and private. Track only
sanitized aggregate evidence and deliberately reviewed submission candidates.

Only merged records belong in the chronology in `../../experiment.md`. Keep
active or branch-only findings in its separately labeled section.
