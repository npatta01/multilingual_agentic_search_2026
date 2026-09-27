# Repository research findings: multilingual agentic search

**Inspected:** local `multilingual_agentic_search_2026` at `2026-08-14`; reference
`npatta01/trec_rag_2026` at commit
[`4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8`](https://github.com/npatta01/trec_rag_2026/tree/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8).

**MAST organizer contract rechecked:** 2026-09-26 against the current track
website and official validator.

## Local repository state

- At the initial inspection of parent commit
  `af17fdafd73365442d6a38a565d5a7bc26847510`, before the governance scaffold
  was added, the local tracked tree contained only [`README.md`](../README.md)
  and [`links.mkd`](../links.mkd); `README.md` was only the project title, so
  there was no existing experiment, research-note, or submission-ledger
  convention to preserve.
- At that initial inspection, [`links.mkd`](../links.mkd) was the only context
  index. It linked to the MAST benchmark site and three Hugging Face datasets:
  multilingual queries, the 100k corpus, and Indic queries. The links had no
  accompanying descriptions or pinned revisions.
- This file was therefore placed under a new local `research/` directory as the
  requested single findings artifact; no reference repository structures were
  copied into the project.

## MAST 2026 task and released-data contract

The local links establish a cross-lingual agentic-search task: queries are in a
participating language, the fixed evidence corpus is English, and the final
answer must be short, correct, and in English. Retrieval is scored against
human-verified relevance labels, including the number of search turns needed to
reach the answer; answer accuracy is judged against the BrowseComp-Plus answer
([MAST task and evaluation](https://mast-benchmark.github.io/#tracks)).

The released data is more precise than the website's approximate marketing
counts:

| Release | Pinned revision | Shape | Tracked fields |
|---|---|---:|---|
| [Multilingual queries](https://huggingface.co/datasets/mast-benchmark/multilingual-queries-2026/blob/a03771f51db22a0385e1ee36ff2776f11092ec53/README.md) | `a03771f` | 15 language configs × 50 rows = 750 | `qid`, encrypted `query` |
| [Indic queries](https://huggingface.co/datasets/mast-benchmark/indic-queries-2026/blob/8136627a451329a860ecde6a67029136c4233f4f/README.md) | `8136627` | 9 language configs × 50 rows = 450 | `qid`, encrypted `query` |
| [English corpus](https://huggingface.co/datasets/mast-benchmark/100k-corpus-2026/blob/8c0eab1689410716fe699083b4ea5898e7cc3673/README.md) | `8c0eab1` | 100,195 documents | `docid`, `text`, `url` |

The Multilingual configs are `ar`, `bn`, `cy`, `de`, `en`, `es`, `fi`, `fr`,
`hi`, `ru`, `sw`, `ta`, `th`, `ur`, and `zh`. The Indic configs are `bn`, `gu`,
`hi`, `kn`, `ml`, `or`, `pa`, `ta`, and `te`. Bengali, Hindi, and Tamil occur in
both tracks, so the union is 21 language codes. The query cards expose every
language as a separate Hugging Face config and encode the language again in the
`qid` prefix, for example `hi-798`; there is no separate language column.

All query text is intentionally obfuscated. The cards publish a canary-based
decryption procedure and explicitly warn against plaintext benchmark leakage.
Therefore decrypted queries, prompt traces containing them, generated answers,
retrieved document text, and debug bundles should remain ignored/private; the
repository may track only sanitized aggregate records and organizer-ready files
after a privacy review. SOPS can protect operational credentials, but it should
not be treated as permission to commit decrypted benchmark data.

The corpus card reports approximately 5,179 words per document on average. The
Hugging Face Dataset Viewer API reported 100,195 rows, three columns, about
1.76 GB of Parquet, and about 3.26 GB in memory on 2026-08-14. This is large
enough that experiment manifests should record dataset revisions and cache/index
provenance instead of assuming a full fresh load for every run.

## MAST submission and paper requirements

The organizer page requires JSONL records containing reasoning steps, tool
calls, retrieved document IDs for each search round, and the final answer. Its
example includes `query_id`, `language`, `retriever`, `llm`,
`tool_call_counts.search`, nested `retrieved_docids`, and typed `result` events
([submission format](https://mast-benchmark.github.io/#submission-format)). A
team may submit at most three output files per language. Every per-language file
must cover all 50 official query IDs with constant `language`, `llm`, and
`retriever` fields. Dataset-form IDs such as `hi-798` and bare numeric IDs are
both accepted by the official validator.

The extended run deadline was **2026-09-25, 23:59 AoE**, followed by results on
**2026-09-30**, camera-ready working notes on **2026-10-15**, and the organizer
overview paper on **2026-10-30**
([timeline](https://mast-benchmark.github.io/#timeline)).

Each participating team must submit one working note per entered track in
CEUR-WS single-column `ceurart` format, 6–10 pages including references. Titles
must be descriptive and cannot include the team or track name. Each note must
describe the retriever, LLM, agentic pipeline, experiment/training setup,
per-language and per-resource-tier results, error analysis, limitations, and
future directions. At least one author must be registered for FIRE 2026, and
author names cannot include prefixes such as Dr. or Prof. Teams without a
working note may be excluded from the final leaderboard
([working-note requirements](https://mast-benchmark.github.io/#working-notes)).

The BrowseComp-Plus repository linked by the MAST page provides useful baseline
semantics—successful records have a query ID, tool-call counts, completion
status, retrieved-document union, and final output—but MAST's own per-round
retrieval trace is the controlling organizer contract
([BrowseComp-Plus evaluation input](https://github.com/texttron/BrowseComp-Plus/blob/main/README.md#evaluation)).

## Reference experiment organization and conventions

- The reference is a completed project. Its agent contract says that all five
  organizer files were accepted, historical plans/experiment notes/unused
  configs are not an active backlog, and new runs require explicit reopening
  ([`AGENTS.md` lines 6–12](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/AGENTS.md#L6-L12)).
- The repository-level shape is deliberately separated: source-backed reports in
  `reports/`, reusable code in `code/`, checked-in configs in `configs/`, and
  design/implementation/process records in `docs/superpowers/`
  ([`AGENTS.md` lines 61–69](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/AGENTS.md#L61-L69);
  [`README.md` lines 56–66](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/README.md#L56-L66)).
- Durable experiment records live under `reports/experiments/`. Each
  `reports/experiments/<experiment_id>/` folder is the source of truth; config-backed
  runs normally track `manifest.yaml`, `config.yaml`, `metrics.json`,
  `topic_scores.csv`, and `notes.md`. Comparison runs use explicit tables such as
  `system_scores.csv` and `topic_system_scores.csv`. Stable IDs are reused for
  identity, but new variants append records rather than overwriting old results
  ([`reports/experiments/README.md` lines 1–26](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/reports/experiments/README.md#L1-L26)).
- `reports/experiments/runs.csv` is a generated run-level index and
  `topic_scores.csv` is a generated per-topic index; only merged records with a
  tracked manifest enter those indexes, branch-only/untracked work stays in the
  separately labeled section of `experiment.md`, and neither CSV is hand-edited
  ([`reports/experiments/README.md` lines 14–26](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/reports/experiments/README.md#L14-L26)).
- The human-facing [`experiment.md`](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/experiment.md#L1-L7)
  is an answer-first decision ledger over merged evidence. Its chronology records
  date, experiment ID, status, and decision evidence, while an `Active / unmerged`
  section explicitly keeps branch/worktree evidence out of the machine indexes
  ([`experiment.md` lines 28–44](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/experiment.md#L28-L44);
  [lines 74–88](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/experiment.md#L74-L88)).
- Checked-in YAMLs use an `experiment.id` as the stable run namespace, with
  top-level sections for task inputs/configuration, retrieval/ranking or
  generation, and evaluation. For example, the baseline config declares its ID,
  topic source, retrieval, evidence, generation, and projected-qrels evaluation
  ([`configs/rag25_bm25_full_query_v1.yaml` lines 1–61](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/configs/rag25_bm25_full_query_v1.yaml#L1-L61)).
  Smoke configurations are copied to ignored `configs/local/` with unique IDs and
  output directories ([`AGENTS.md` lines 175–180](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/AGENTS.md#L175-L180)).

## Submission ledger

[`submissions/trec-rag-2026/SUBMISSION_LEDGER.md`](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/submissions/trec-rag-2026/SUBMISSION_LEDGER.md)
is the control sheet for the five accepted organizer-facing files. It records
priority, run tag/ID, exact upload path, SHA-256, row/topic count, and the archived
`EVALBASE.md` response ([lines 1–28](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/submissions/trec-rag-2026/SUBMISSION_LEDGER.md#L1-L28)):

| Task | Priority | Run ID | Accepted artifact | Size recorded |
|---|---:|---|---|---:|
| Retrieval | 1 | `r26-narr-facet-v1` | `retrieval/.../combo/r_output_trec_rag_2026.tsv` | 4,246 rows |
| Retrieval | 2 | `r26-facet-breadth-v1` | `retrieval/.../breadth/r_output_trec_rag_2026.tsv` | 4,246 rows |
| Retrieval | 3 | `r26-narrative-v1` | `retrieval/.../narrative/r_output_trec_rag_2026.tsv` | 4,246 rows |
| RAG | 1 | `rag26-ms1-final` | `rag/.../multistage/rag_output_trec_rag_2026.jsonl` | 119 topics |
| RAG | 2 | `rag26-ss1` | `rag/.../singlepass/rag_output_trec_rag_2026.jsonl` | 119 topics |

The exact hashes are in the ledger rows, not inferred from filenames. The stated
priority is a recommendation for organizer selection; the two RAG rows were not
ordered using later gold/qrel/RAGDoll scores ([ledger lines 19–35](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/submissions/trec-rag-2026/SUBMISSION_LEDGER.md#L19-L35)).
The ledger's audit sequence is: hash the local upload, run the repository
validator, check the embedded run tag/ID, then consult the matching archived
Evalbase note ([ledger lines 53–62](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/submissions/trec-rag-2026/SUBMISSION_LEDGER.md#L53-L62)).
Accepted files are treated as immutable; documentation may link and verify them
but must not regenerate, reformat, or overwrite them ([`AGENTS.md` lines 55–59](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/AGENTS.md#L55-L59)).

## `.env` template and secrets workflow

- The committed template says to copy `.env.example` to `.env` and fill tokens
  locally. It defines the hosted `INDEX_URL`, `PYSERINI_API_TOKEN`, and request
  rate-limiter defaults; the token value is intentionally blank
  ([`.env.example` lines 1–16](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/.env.example#L1-L16)).
- `.env` and `.env.local` are ignored, along with `tmp/`, `outputs/`, and
  `cache/` ([`.gitignore` lines 1–17](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/.gitignore#L1-L17)).
  In a linked worktree, the documented practice is to copy the local `.env` from
  the shared/main checkout, keeping it out of Git ([`AGENTS.md` lines 90–96](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/AGENTS.md#L90-L96)).
- The runtime loader checks the shared checkout first when the current checkout
  is a linked worktree, then the repository root; at each root it reads `.env`
  and `.env.local`, while already-present process environment variables are
  protected ([`code/trec_rag/repo_env.py` lines 43–73](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/code/trec_rag/repo_env.py#L43-L73)).
- Live-run guidance requires `INDEX_URL`, `PYSERINI_API_TOKEN`, and
  `OPENROUTER_API_KEY` for retrieval, and `OPENROUTER_API_KEY` for fixed-retrieval
  generation, all loaded from ignored dotenv files ([`AGENTS.md` lines 191–201](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/AGENTS.md#L191-L201)).
  Thus the template is not a complete inventory: it documents the Pyserini token
  but does not declare an `OPENROUTER_API_KEY` placeholder.
- There is no tracked SOPS/age workflow at the inspected reference commit (no
  `.sops.yaml`, age key, encrypted secret file, or `sops`/`age` command in the
  tracked tree or repository refs). Remote dstack jobs instead receive exactly
  four platform secret references—`HF_TOKEN`, `INDEX_URL`, `PYSERINI_API_TOKEN`,
  and `OPENROUTER_API_KEY`—as `${{ secrets.<name> }}` environment bindings; the
  repository test locks that allowlist ([`.dstack/rag26-retrieval-cache-shard.yaml` lines 18–23](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/.dstack/rag26-retrieval-cache-shard.yaml#L18-L23);
  [`test_retrieval_cache_shard_workflow.py` lines 1026–1054](https://github.com/npatta01/trec_rag_2026/blob/4fd3978c8e1efaa991c3a4dccc58b15f73cf1cb8/code/tests/test_retrieval_cache_shard_workflow.py#L1026-L1054)).
  This is a dotenv-plus-platform-secret model, not SOPS encryption/decryption.

## Access status

The reference repository was cloned and inspected successfully; no access blocker
was encountered. The SOPS conclusion is an absence finding at the pinned commit
and across its available Git refs, not an assertion about untracked files in a
developer's private checkout.
