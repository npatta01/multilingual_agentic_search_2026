# Luna reader baseline V1 — submission artifact V2

This directory freezes the exact MAST 2026 submission candidates produced by
the completed Luna reader baseline. The two archives are the organizer upload
files. They must not be regenerated, normalized, or repacked after a portal
receipt is recorded.

The repository owner explicitly authorized tracking this snapshot in the
private GitHub repository. The archives contain organizer query text,
generated answers, and retrieval traces. Review or remove them before changing
the repository visibility or granting additional access.

## Upload files

| Track | File | Rows | Languages | SHA-256 |
|---|---|---:|---:|---|
| Multilingual | `mast-luna-reader-baseline-multilingual-v2.tar.gz` | 750 | 15 | `a98bab591a908d83f95f9084156aaf635a0810326542c73407bee0d25b3a8f09` |
| Indic | `mast-luna-reader-baseline-indic-v2.tar.gz` | 450 | 9 | `2a18fb825626434f0e0367114420ecbc5239fdee2b48f0c05f940f89ec115e19` |

`manifest.json` records every archive member and its checksum. `validation/`
contains the 24 per-language reports and two archive-level reports from the
pinned strict organizer validator. `SHA256SUMS` covers the two upload archives,
manifest, and architecture sources.

## Frozen provenance

- Original sealed partition implementation:
  `f0f42ff84523ec33ccfc5db3973e0bb5ab0bc3ae`
- Forced-answer repair implementation:
  `6c40f68bb81c8adede6960b6c91ceac85db17e79`
- Corrected V2 artifact regeneration:
  `08ffb7b4b139a67e455d7bccd1c7407619b1a0d1`
- Reconciled architecture and artifact documentation:
  `96a9d5ae63d1a5dd4b7f4c8e030fc30ee00378c5`
- Organizer validator:
  `mast-benchmark/mast-validate@642724aa243f777665af8d9f9b53eff0bed3b9bc`

The artifact spans multiple historical revisions. A release tag must record
the full lineage above rather than imply that one source commit generated every
case.

## Architecture

![Luna reader baseline V1](architecture/luna-reader-baseline-v1.png)

The editable vector source is
[`architecture/luna-reader-baseline-v1.svg`](architecture/luna-reader-baseline-v1.svg).
Blue is the executed baseline, amber is fallback or incomplete evidence, and
the dashed purple follow-up arm was not executed in V1.

## Verification

First verify the frozen bytes:

```bash
cd submissions/mast-2026/luna-reader-baseline-v1-artifact-v2
sha256sum --check SHA256SUMS
```

Then run the same pinned strict validator against both upload archives:

```bash
uv run --no-project \
  --with 'mast-validate @ https://github.com/mast-benchmark/mast-validate/archive/642724aa243f777665af8d9f9b53eff0bed3b9bc.tar.gz' \
  mast-validate mast-luna-reader-baseline-multilingual-v2.tar.gz \
  --track multilingual --strict --no-color

uv run --no-project \
  --with 'mast-validate @ https://github.com/mast-benchmark/mast-validate/archive/642724aa243f777665af8d9f9b53eff0bed3b9bc.tar.gz' \
  mast-validate mast-luna-reader-baseline-indic-v2.tar.gz \
  --track indic --strict --no-color
```

The frozen validation result is zero errors and zero warnings across 750
Multilingual rows and 450 Indic rows. Validation establishes organizer-format
compliance, not answer correctness.

## Related records

- [`../SUBMISSION_LEDGER.md`](../SUBMISSION_LEDGER.md)
- [`../../../reports/experiments/mast-luna-reader-baseline-v1/notes.md`](../../../reports/experiments/mast-luna-reader-baseline-v1/notes.md)
- [`../../../reports/experiments/mast-luna-reader-baseline-v1/manifest.yaml`](../../../reports/experiments/mast-luna-reader-baseline-v1/manifest.yaml)
- [`../../../docs/luna-reader-baseline.md`](../../../docs/luna-reader-baseline.md)

These artifacts are validated candidates. They are not recorded as submitted
or accepted until the organizer portal returns a receipt and SHA-256.
