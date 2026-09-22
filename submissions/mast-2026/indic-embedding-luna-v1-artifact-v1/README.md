# Indic embedding + Luna V1 — submission artifact V1

This directory freezes the exact MAST 2026 Indic-track submission candidate
produced by the completed Indic embedding experiment. The archive is the
organizer upload file. It must not be regenerated, normalized, or repacked
after a portal receipt is recorded.

The repository owner explicitly authorized tracking this snapshot in the
private GitHub repository. The archive contains organizer query text,
generated answers, and retrieval traces. Review or remove it before changing
the repository visibility or granting additional access.

## Upload file

| Track | File | Rows | Languages | SHA-256 |
|---|---|---:|---:|---|
| Indic | `mast-luna-reader-indic-embedding-v1.tar.gz` | 450 | 9 | `d5c693ef72f8e62448bbe9c7c82ba3a1ca9a4d9e6eb60df3f9a58f4bd1efb1ad` |

`manifest.json` records every archive member and its checksum. `validation/`
contains nine per-language reports and one archive-level report from the
pinned strict organizer validator. `SHA256SUMS` covers every frozen file other
than this README.

## Portal receipt

The organizer accepted the unchanged archive for team `NP` on
`2026-09-22T16:03:25+00:00`, assigned slot 2 to all nine languages, and issued
bulk receipt `20260922T160325Z-6c25e7ba`. The downloaded organizer receipt,
including every per-language receipt and portal-stored SHA-256, is preserved in
[`mast-receipt-20260922T160325Z-6c25e7ba.json`](mast-receipt-20260922T160325Z-6c25e7ba.json).

The receipt contains the registered submitter email. Keep it private with the
rest of this artifact directory.

## Frozen provenance

- Indic model contract: `e955f68`
- Full-corpus embedding runner: `8d580f4`
- Revision-pinned full-index verification: `bec7ad0`
- Indic retrieval and Luna configuration: `a41aaf7`
- Public-bucket support already present on `main`: `a28f20c`
- Verified query/index binding and retrieval comparison: `133cac3`, `fdfc7fa`,
  `13319bd`
- Full Luna partitions and recovery tail: `e051b1d`, `7bd96b6`, `a51d76b`
- Final experiment and ledger record: `a5ad65c`
- Organizer validator:
  `mast-benchmark/mast-validate@642724aa243f777665af8d9f9b53eff0bed3b9bc`

The Tamil/Telugu production partition checkpointed 85 valid cases before one
unusually large 50-passage reader packet exceeded the original host-side byte
ceiling. The immutable recovery tail produced only the 15 missing Telugu cases
using the repository's documented 1,000,000-byte recovery ceiling. The final
merge verified compatible model, prompt, retrieval, query, and code identities
and exactly 50 cases per language.

## Verification

Verify the frozen bytes:

```bash
cd submissions/mast-2026/indic-embedding-luna-v1-artifact-v1
sha256sum --check SHA256SUMS
```

Then run the same pinned strict validator against the upload archive:

```bash
uv run --no-project \
  --with 'mast-validate @ https://github.com/mast-benchmark/mast-validate/archive/642724aa243f777665af8d9f9b53eff0bed3b9bc.tar.gz' \
  mast-validate mast-luna-reader-indic-embedding-v1.tar.gz \
  --track indic --strict --no-color
```

The frozen validation result is zero errors and zero warnings across 450 Indic
rows. Validation establishes organizer-format compliance, not answer
correctness.

## Related records

- [`../SUBMISSION_LEDGER.md`](../SUBMISSION_LEDGER.md)
- [`../../../reports/experiments/mast-indic-embedding-luna-v1/final-report.md`](../../../reports/experiments/mast-indic-embedding-luna-v1/final-report.md)
- [`../../../reports/experiments/mast-indic-embedding-luna-v1/retrieval-comparison.json`](../../../reports/experiments/mast-indic-embedding-luna-v1/retrieval-comparison.json)

This is a validated priority-2 candidate. It is not recorded as submitted or
accepted until the organizer portal returns a receipt and SHA-256.
