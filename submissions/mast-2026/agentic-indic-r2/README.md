# Agentic Indic R2 submission

Frozen organizer-facing artifact for the Luna deep-research agentic pipeline.

- Track: Indic
- Languages: `bn`, `gu`, `hi`, `kn`, `ml`, `or`, `pa`, `ta`, `te`
- Records: 450 total, 50 per language
- Official strict validation: 0 errors, 0 warnings
- Archive: `mast-agentic-indic-r2.tar.gz`
- Archive SHA-256: `0aa4997cd98bf4aaa5f3bbe9d020beebb81458085ae0e88369884f5260e81341`

The archive contains the nine JSONL files at its root, matching the organizer's accepted Indic archive layout. Do not regenerate or rewrite the JSONL records before submission. Verify all tracked bytes with:

```bash
sha256sum -c SHA256SUMS
```

Then validate the archive with the pinned organizer validator:

```bash
uv run --no-project \
  --with 'mast-validate @ https://github.com/mast-benchmark/mast-validate/archive/642724aa243f777665af8d9f9b53eff0bed3b9bc.tar.gz' \
  mast-validate mast-agentic-indic-r2.tar.gz \
  --track indic --strict --no-color
```
