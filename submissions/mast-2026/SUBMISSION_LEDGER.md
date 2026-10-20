# MAST 2026 submission ledger

This is the control sheet for organizer-facing JSONL files. MAST permits at most three files per language.
Add rows only for concrete candidate runs; do not invent hashes, counts,
organizer identifiers, or portal timestamps.

Allowed statuses are `candidate`, `validated`, `submitted`, `accepted`, and
`rejected`.

## Frozen artifact V2

The exact validated upload archives, member manifest, strict validation
reports, checksums, and architecture visual are tracked under
[`luna-reader-baseline-v1-artifact-v2/`](luna-reader-baseline-v1-artifact-v2/README.md).
The repository owner explicitly authorized this private-repository snapshot.
Portal submission is recorded only from the organizer receipts below.

| Track | Tracked upload archive | Archive validation |
|---|---|---|
| Multilingual | [`mast-luna-reader-baseline-multilingual-v2.tar.gz`](luna-reader-baseline-v1-artifact-v2/mast-luna-reader-baseline-multilingual-v2.tar.gz) | [`multilingual-archive.json`](luna-reader-baseline-v1-artifact-v2/validation/multilingual-archive.json) |
| Indic | [`mast-luna-reader-baseline-indic-v2.tar.gz`](luna-reader-baseline-v1-artifact-v2/mast-luna-reader-baseline-indic-v2.tar.gz) | [`indic-archive.json`](luna-reader-baseline-v1-artifact-v2/validation/indic-archive.json) |

The per-language `Upload file` cells below preserve the historical extracted-file
provenance. For a clean clone, use the tracked archives above; their mirrored
per-language validation reports are under
[`luna-reader-baseline-v1-artifact-v2/validation/`](luna-reader-baseline-v1-artifact-v2/validation/).

## Portal submission evidence

Both tracked archives were submitted unchanged for registered team `NP` using
the registered contact on 2026-09-21. The portal validated every language with
zero errors and zero warnings and assigned slot 1 throughout. The portal
receipt hashes below identify its stored per-language payloads; they are
distinct from the source JSONL and archive hashes because the portal stores
its own normalized submission objects.

| Track | Uploaded at (UTC) | Bulk receipt | Coverage | Slot |
|---|---|---|---:|---:|
| Multilingual | `2026-09-21T01:35:28+00:00` | `20260921T013528Z-1a7867d9` | 15 / 15 | 1 |
| Indic | `2026-09-21T01:36:57+00:00` | `20260921T013657Z-151ad526` | 9 / 9 | 1 |

### Indic embedding + Luna V1 portal submission

The frozen Indic embedding + Luna V1 archive was submitted unchanged for team
`NP`. The portal validated all nine languages, assigned slot 2 throughout, and
stored normalized per-language payloads whose hashes are recorded below.

| Track | Uploaded at (UTC) | Bulk receipt | Coverage | Slot | Local archive SHA-256 |
|---|---|---|---:|---:|---|
| Indic | `2026-09-22T16:03:25+00:00` | `20260922T160325Z-6c25e7ba` | 9 / 9 | 2 | `d5c693ef72f8e62448bbe9c7c82ba3a1ca9a4d9e6eb60df3f9a58f4bd1efb1ad` |

#### Indic embedding + Luna V1 portal receipts

| Language | Receipt | Portal-stored SHA-256 |
|---|---|---|
| bn | `20260922T160325Z-f775e3b6` | `f775e3b603425e456e0505cbaed395c28d41a5d4f1b48e2ea06385f9b0088b28` |
| gu | `20260922T160325Z-d083ad5c` | `d083ad5c929c62972a3fe19ca55a0704fd9b90ac76c617ffe4f8e7a25b8c41f4` |
| hi | `20260922T160325Z-704199bc` | `704199bcc8b55a41d3077a94675e61c2fd3cf19badfd56353a2f9888e39f747c` |
| kn | `20260922T160325Z-8b0a987d` | `8b0a987dd2fca337c2e6f00b20d86ed2fd244073d9759fe16f8abc443a657b61` |
| ml | `20260922T160325Z-9ce9eb32` | `9ce9eb32e1b21d556a197e39679fe35fced0c992e227c7f8f904490e211293ca` |
| or | `20260922T160325Z-84f6ff60` | `84f6ff608d37ee16566e8a1151ae17958daa303a3ab697d5208816310ade4e08` |
| pa | `20260922T160325Z-14de5f3c` | `14de5f3cdb0d2202e6df75617781eb33cc1935d8364eb88c95d6578113aa5e35` |
| ta | `20260922T160325Z-58916d1f` | `58916d1ffeef89fa15144a14e6b5ed5d2a58a9d533b6ae77accb0ce5fadb0856` |
| te | `20260922T160325Z-3514fa0a` | `3514fa0aaae3f8806ca044e60abbbba38edb8eb019c05fe631316815b15778d8` |

### Multilingual portal receipts

| Language | Receipt | Portal-stored SHA-256 |
|---|---|---|
| ar | `20260921T013528Z-a66d67e7` | `a66d67e77b287e8ceb26d5a0bca38eccc426480ec65f8d6c44d662b922563643` |
| bn | `20260921T013528Z-2bf8d9fc` | `2bf8d9fcc32e9e6bcb4fbaceb266cbebcbdaa342d29b878596fab69e29f2e1ba` |
| cy | `20260921T013528Z-a324b392` | `a324b3923d7943d6f8bedfddbc4bebb368e31c0263c2398a95a7cb4cb932e8ea` |
| de | `20260921T013528Z-91ba8320` | `91ba83202ddfcb6284d28912de6a88314a85e46c762723be95ac59b30e911b32` |
| en | `20260921T013528Z-622b1aad` | `622b1aadb66dbc3d26fd562cfa6b332630353c0c1c789d40b4d7c74dc7523be1` |
| es | `20260921T013528Z-5071b640` | `5071b6402194e0ec75324ebd5e121855450110e8eb1db38a4ae58d6ef32a9c37` |
| fi | `20260921T013528Z-9c14d59f` | `9c14d59f65067b0e7f05f44fb92e9b588e5e9a36297ef5ac0f6f51e58c174e78` |
| fr | `20260921T013528Z-f6af3507` | `f6af350748a6bb822fc4e88e9c8310a721c686a670e4e15b2753e209a8ef2f83` |
| hi | `20260921T013528Z-64c69a2c` | `64c69a2c02456819564ad521d486513896ab7d452523f2b27032ca0497e2a3e6` |
| ru | `20260921T013528Z-e4d8bd21` | `e4d8bd215fc536eb17e381be581af15e011e886d19a9e100c49be23dd8bf8c42` |
| sw | `20260921T013528Z-d42482d2` | `d42482d2f45d5bf962da607d98b662508600a792899d04c30ca4a70a426708a9` |
| ta | `20260921T013528Z-21407807` | `214078074ea0d0c2da99cd31a0f4b9ff5ef57313e8e657859bc850db156f6622` |
| th | `20260921T013528Z-cd18adab` | `cd18adab7d1d6ac27b2b3aa80e907cab4028533a629132025523d904c02684a7` |
| ur | `20260921T013528Z-c8753ea9` | `c8753ea9bf8704b538538c5296d08de9ee9c737ed9c229bb897d83c09261e559` |
| zh | `20260921T013528Z-95d36cfe` | `95d36cfecf1b42a2032d925d92d4f640ce50a50fc5e4b01ed3053a3a056571f1` |

### Indic portal receipts

| Language | Receipt | Portal-stored SHA-256 |
|---|---|---|
| bn | `20260921T013657Z-2bf8d9fc` | `2bf8d9fcc32e9e6bcb4fbaceb266cbebcbdaa342d29b878596fab69e29f2e1ba` |
| gu | `20260921T013657Z-15018cbe` | `15018cbea9dc05f6c8092b39e4387386a4484c1ff6e408e6f951354330fa21db` |
| hi | `20260921T013657Z-64c69a2c` | `64c69a2c02456819564ad521d486513896ab7d452523f2b27032ca0497e2a3e6` |
| kn | `20260921T013657Z-7510e27e` | `7510e27ea607998131589a7480a52ae482561cfe63b662853924825418ff27ee` |
| ml | `20260921T013657Z-dbdc5d5a` | `dbdc5d5aebd9307db761964acfdfc05261030952ed783d9105c166d8cf23baa0` |
| or | `20260921T013657Z-cd8a7f8d` | `cd8a7f8de9197fd396a96e1d94f82a79310604bdd0b8305e7cbc16f86ba57224` |
| pa | `20260921T013657Z-53078734` | `53078734fe3ec7c6f18d4ea10a875d86416094cf3944a97b186ab35cbc2d5f0c` |
| ta | `20260921T013657Z-21407807` | `214078074ea0d0c2da99cd31a0f4b9ff5ef57313e8e657859bc850db156f6622` |
| te | `20260921T013657Z-f9bb79da` | `f9bb79da843a9f61f4f3a386b68605d747c6dffbe7f27d79668c740660bbd496` |

## Multilingual track

| Priority | Language/config | Run ID | Status | Upload file | SHA-256 | Rows | Validation evidence | Portal receipt |
|---:|---|---|---|---|---|---:|---|---|

| 1 | ar / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/ar.jsonl` | `096d1ce03bcd14c2914cc2cca341625443b55c20d84b12fbd7f3e7b96c9f4359` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-ar.json` | See portal evidence above. |
| 1 | bn / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/bn.jsonl` | `ea8341da5e243c0a3e484b96f921f699a628ad492aa4c0d42170bc9d341a3f28` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-bn.json` | See portal evidence above. |
| 1 | cy / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/cy.jsonl` | `070ca788c86e001fb4f26a25c92f1e470010a2f0dac131017d283c3eeb28aef4` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-cy.json` | See portal evidence above. |
| 1 | de / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/de.jsonl` | `24dc825663f394e77c5dc8f2c108a791be5727d62aab9986ea91a9a189476ffe` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-de.json` | See portal evidence above. |
| 1 | en / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/en.jsonl` | `a7f611e2b6512d2d0e5061fc1677fdea29e050a23c9b8502338e11370250a67d` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-en.json` | See portal evidence above. |
| 1 | es / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/es.jsonl` | `1ebaffba95cec86bd707fed6f84b864953a50aa7e3f4ee5be324b13209ec4d27` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-es.json` | See portal evidence above. |
| 1 | fi / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/fi.jsonl` | `58b66a60c82ff44667df43f7b6f103c396799b8e39c1777c0b7ce3b1795bae4b` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-fi.json` | See portal evidence above. |
| 1 | fr / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/fr.jsonl` | `98385dbf176d55ed120f3369ec3b8bc573d6a040c8b9d8648281490bf6f0e1e3` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-fr.json` | See portal evidence above. |
| 1 | hi / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/hi.jsonl` | `a2440c4d1f03e9d45db7caf910ca81770d79e17cc4d45e5e9e57e53abdc5fc03` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-hi.json` | See portal evidence above. |
| 1 | ru / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/ru.jsonl` | `9e44b7c2d85c5fd445a6b2871b74bed6c8aedc67509b071f7e965821d8b24556` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-ru.json` | See portal evidence above. |
| 1 | sw / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/sw.jsonl` | `c8e446c2cb927e780700921145c7d7816efd65e09a28c12793a9e470e6325c6a` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-sw.json` | See portal evidence above. |
| 1 | ta / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/ta.jsonl` | `ff85d86a1dfe48d9e344a0dc432877512b21cd967923965a512468fcdff30c42` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-ta.json` | See portal evidence above. |
| 1 | th / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/th.jsonl` | `f1bc4f5fabe85478879b6afcac2c069dc24b6be3fc9d57c6dcfe01a40c370b5c` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-th.json` | See portal evidence above. |
| 1 | ur / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/ur.jsonl` | `4b0708f93bd3f26a84c6714c65a5628d334440e6c2335e706d4379276caa65d8` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-ur.json` | See portal evidence above. |
| 1 | zh / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/zh.jsonl` | `9e9c5a29ea2bbf06694d5ad8ad08245a72a966186697ec438da1027d38f53d2c` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/multilingual-zh.json` | See portal evidence above. |

## Indic track

| Priority | Language/config | Run ID | Status | Upload file | SHA-256 | Rows | Validation evidence | Portal receipt |
|---:|---|---|---|---|---|---:|---|---|

| 1 | bn / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/bn.jsonl` | `ea8341da5e243c0a3e484b96f921f699a628ad492aa4c0d42170bc9d341a3f28` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-bn.json` | See portal evidence above. |
| 1 | gu / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/gu.jsonl` | `85b8ef575359f5152cb9841fe6aa9535be38e8574a7232ab6743e69f343eb875` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-gu.json` | See portal evidence above. |
| 1 | hi / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/hi.jsonl` | `a2440c4d1f03e9d45db7caf910ca81770d79e17cc4d45e5e9e57e53abdc5fc03` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-hi.json` | See portal evidence above. |
| 1 | kn / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/kn.jsonl` | `87a724a4d60a3125d677234e3ccec9543c01d6406790c96b8198ed25bc702c89` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-kn.json` | See portal evidence above. |
| 1 | ml / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/ml.jsonl` | `8013a4ee52854b026f5155f0428d79ae46172cf500cd12218207d46d9a666684` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-ml.json` | See portal evidence above. |
| 1 | or / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/or.jsonl` | `63a5cc9274ce6e8f574b9f9c21425631dc0558d860ee06b6c259703361952923` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-or.json` | See portal evidence above. |
| 1 | pa / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/pa.jsonl` | `3c7c6cccea3f8c95c2edb7cb24bc5a1fc327a054a4d3334edb0b3ab83472faec` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-pa.json` | See portal evidence above. |
| 1 | ta / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/ta.jsonl` | `ff85d86a1dfe48d9e344a0dc432877512b21cd967923965a512468fcdff30c42` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-ta.json` | See portal evidence above. |
| 1 | te / Luna reader V1 / artifact V2 | mast-luna-reader-baseline-v1 | submitted | `artifacts/private/mast-luna-reader-baseline-merged-v2/submission-files/te.jsonl` | `58e2b3c0e54808fa9d6ce69d204d58536b580a51a56dfacb099ac6ce4471935d` | 50 | `artifacts/private/mast-luna-reader-baseline-submissions-v2/validation/indic-te.json` | See portal evidence above. |
| 2 | bn / Indic embedding + Luna V1 | mast-indic-embedding-luna-v1 | submitted | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/submission-files/bn.jsonl` | `2db51fc53173ea66239cf9650e69329ec1a3d2a7f077847a7ef2630b387d96a7` | 50 | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/validation/bn.json` | See Indic embedding + Luna V1 portal receipts above. |
| 2 | gu / Indic embedding + Luna V1 | mast-indic-embedding-luna-v1 | submitted | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/submission-files/gu.jsonl` | `1ecbac5ec68a11f153536f52508ffaaf685f5c94afabd57db26cab0e62634a46` | 50 | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/validation/gu.json` | See Indic embedding + Luna V1 portal receipts above. |
| 2 | hi / Indic embedding + Luna V1 | mast-indic-embedding-luna-v1 | submitted | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/submission-files/hi.jsonl` | `2e12ccb40ed7ce47d6faacd961a547c39e6850e1630d0574a948e77694ffd874` | 50 | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/validation/hi.json` | See Indic embedding + Luna V1 portal receipts above. |
| 2 | kn / Indic embedding + Luna V1 | mast-indic-embedding-luna-v1 | submitted | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/submission-files/kn.jsonl` | `61138986cf52d05c8256583a8d22b55e4637dedf05017531e2995203df9d42ad` | 50 | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/validation/kn.json` | See Indic embedding + Luna V1 portal receipts above. |
| 2 | ml / Indic embedding + Luna V1 | mast-indic-embedding-luna-v1 | submitted | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/submission-files/ml.jsonl` | `63812946c77b98d9506304fb950b8c62e89ffb2c8226f6ee90f6d8aea36593cb` | 50 | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/validation/ml.json` | See Indic embedding + Luna V1 portal receipts above. |
| 2 | or / Indic embedding + Luna V1 | mast-indic-embedding-luna-v1 | submitted | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/submission-files/or.jsonl` | `2ab9ea67f4d53021b5f0e76d1a4c639c231cf2ee8041e37935719b290315939f` | 50 | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/validation/or.json` | See Indic embedding + Luna V1 portal receipts above. |
| 2 | pa / Indic embedding + Luna V1 | mast-indic-embedding-luna-v1 | submitted | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/submission-files/pa.jsonl` | `0ec2c013f09883970b7079be7d201980e4b7d560b115b5e2802256fe4460cd2f` | 50 | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/validation/pa.json` | See Indic embedding + Luna V1 portal receipts above. |
| 2 | ta / Indic embedding + Luna V1 | mast-indic-embedding-luna-v1 | submitted | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/submission-files/ta.jsonl` | `12e734042331d590567d1ea5bf6875a9a3319c0cc85c09e192b1b70a61a594e3` | 50 | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/validation/ta.json` | See Indic embedding + Luna V1 portal receipts above. |
| 2 | te / Indic embedding + Luna V1 | mast-indic-embedding-luna-v1 | submitted | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/submission-files/te.jsonl` | `77098c99ad4c1d5ac461f3dcaefcc6e3243c3871d2fd371066b4093c1624cdde` | 50 | `artifacts/private/runs/mast-indic-embedding-luna-full-merged-v1/validation/te.json` | See Indic embedding + Luna V1 portal receipts above. |

## Agentic deep-research candidates

These candidates are frozen and strict-validator clean. They were emailed to
the organizers on 2026-09-26 after the extended deadline, but have not yet
received organizer acceptance or a portal receipt. Their bytes are immutable
while issues
[#36](https://github.com/npatta01/multilingual_agentic_search_2026/issues/36)
and
[#37](https://github.com/npatta01/multilingual_agentic_search_2026/issues/37)
remain open.

| Priority | Track/config | Run ID | Status | Upload archive | SHA-256 | Rows | Validation evidence | Portal receipt |
|---:|---|---|---|---|---|---:|---|---|
| 1 | Multilingual / Luna deep research Global R1 | mast-agentic-global-r1 | validated | `submissions/mast-2026/agentic-global-r1/mast-agentic-global-r1.tar.gz` | `b752bdd09a39008c9c6e4eb55b52c35a5e452551aad0ed12f0a7721977a7f564` | 750 | `submissions/mast-2026/agentic-global-r1/validation.json`; 15 files, 0 errors, 0 warnings | Emailed 2026-09-26; organizer acceptance/portal receipt pending; issue #37. |
| 1 | Indic / Luna deep research R2 | mast-agentic-indic-r2 | validated | `submissions/mast-2026/agentic-indic-r2/mast-agentic-indic-r2.tar.gz` | `0aa4997cd98bf4aaa5f3bbe9d020beebb81458085ae0e88369884f5260e81341` | 450 | `submissions/mast-2026/agentic-indic-r2/validation/`; 9 files, 0 errors, 0 warnings | Emailed 2026-09-26; organizer acceptance/portal receipt pending; issue #36. |

Run identity, selection rules, trace coverage, cost/token metrics, and known
reproduction limits are recorded in
[`reports/experiments/mast-agentic-deep-research-full-v1/`](../../reports/experiments/mast-agentic-deep-research-full-v1/).
Full private inputs and traces are checksummed through
[`submissions/mast-2026/agentic-run-traces-20260926/`](agentic-run-traces-20260926/).

## Contract checks

- Released datasets use string IDs such as `hi-798`; the organizer website
  example shows a numeric `query_id`. Preserve the released value and obtain
  organizer confirmation before adding coercion to a future validator.
- Every JSONL record must preserve all four MAST-required components: reasoning steps,
  tool-call information, per-search-round retrieved document IDs, and the final English answer.
- Before submission, record the exact file path, SHA-256, row count, validation
  evidence, selected priority, and language/config.

## Accepted-artifact rule

Once a row is marked `accepted`, the referenced file's bytes are immutable.
Later work may link it, hash it, or evaluate a copy, but must not regenerate,
normalize, reformat, or overwrite the accepted file. Store only observed portal
receipts and timestamps; never reconstruct missing precision.
