# Agentic Global R1 submission

Frozen organizer-facing artifact for the Luna deep-research agentic pipeline.

- Track: Multilingual (Global)
- Languages: `ar`, `bn`, `cy`, `de`, `en`, `es`, `fi`, `fr`, `hi`, `ru`, `sw`, `ta`, `th`, `ur`, `zh`
- Records: 750 total, 50 per language
- Official strict validation: 0 errors, 0 warnings
- Archive: `mast-agentic-global-r1.tar.gz`
- Archive SHA-256: `b752bdd09a39008c9c6e4eb55b52c35a5e452551aad0ed12f0a7721977a7f564`

The archive contains the fifteen JSONL files at its root. Do not regenerate or rewrite the records before submission.

Verify every tracked file:

```bash
cd submissions/mast-2026/agentic-global-r1
sha256sum -c SHA256SUMS
```

Run the pinned organizer validator:

```bash
uv run --no-project \
  --with 'mast-validate @ https://github.com/mast-benchmark/mast-validate/archive/642724aa243f777665af8d9f9b53eff0bed3b9bc.tar.gz' \
  mast-validate mast-agentic-global-r1.tar.gz \
  --track multilingual --strict --no-color
```
