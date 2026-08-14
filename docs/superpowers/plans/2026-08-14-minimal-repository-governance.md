# Minimal Repository Governance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a minimal, auditable experiment ledger, submission ledger, and GCP KMS-backed SOPS dotenv workflow for the MAST 2026 project.

**Architecture:** Human-readable Markdown files are the project entrypoints, while each experiment directory owns its manifest and notes. Organizer-facing artifacts are tracked independently in an immutable submission ledger. Plaintext environment files remain ignored; only SOPS ciphertext encrypted by the existing `np-public-training` GCP KMS key is committed.

**Tech Stack:** Markdown, YAML, dotenv, Git, SOPS, Google Cloud KMS, POSIX shell checks

## Global Constraints

- Implement only the document-and-template scaffold; do not add an experiment-index generator, dataset downloader, submission validator, pipeline code, package configuration, or test framework.
- Use `projects/np-public-training/locations/global/keyRings/sops/cryptoKeys/sops-key` for SOPS encryption.
- Do not create or modify GCP projects, keyrings, keys, IAM policies, or Application Default Credentials.
- Do not download benchmark data, decrypt benchmark queries, invoke models, launch GPU jobs, upload submissions, deploy, or publish.
- Never print or commit decrypted credential values, plaintext benchmark queries, raw document text, provider responses, prompt/event traces, or generated answers.
- The MAST organizer limit is three submitted files per language.
- Preserve the released-query-ID ambiguity: pinned datasets use string IDs such as `hi-798`, while the website example shows a numeric `query_id`.
- Once the submission ledger marks an artifact `accepted`, its bytes are immutable.
- Keep [`links.mkd`](../../../links.mkd) unchanged; the pinned and annotated source inventory is [`research/trec-rag-2026-reference-findings.md`](../../../research/trec-rag-2026-reference-findings.md).
- The checkout is a linked, detached worktree. Commit each task locally without creating, switching, pushing, or publishing a branch.

---

### Task 1: Experiment decision records

**Files:**

- Create: `experiment.md`
- Create: `reports/experiments/README.md`
- Create: `reports/experiments/_template/manifest.yaml`
- Create: `reports/experiments/_template/notes.md`

**Interfaces:**

- Consumes: the benchmark constraints and pinned dataset revisions in `research/trec-rag-2026-reference-findings.md`.
- Produces: `experiment.md` as the human decision ledger and `reports/experiments/<experiment_id>/` as the source-record convention used by future runs and the submission ledger.

- [ ] **Step 1: Run the structure check and confirm it fails**

Run:

```bash
test -f experiment.md && \
test -f reports/experiments/README.md && \
test -f reports/experiments/_template/manifest.yaml && \
test -f reports/experiments/_template/notes.md
```

Expected: nonzero exit because the four experiment-governance files do not exist.

- [ ] **Step 2: Create the human decision ledger**

Create `experiment.md` with this structure and initial state:

```markdown
# Experiment history

This is the human decision ledger for merged MAST 2026 experiment evidence.
Per-experiment records under `reports/experiments/` remain the source of truth.
Active or unmerged work is labeled separately.

## Current retained configuration

None. No experiment evidence has been merged yet.

## Merged experiment chronology

| Date | Experiment | Status | Decision evidence |
|---|---|---|---|

## Active / unmerged

None recorded.

## Tried, learned, rejected, retained

- **Tried:** Nothing recorded yet.
- **Learned:** Nothing recorded yet.
- **Rejected:** Nothing recorded yet.
- **Retained:** Nothing recorded yet.

## Next action

Record the first bounded baseline in a copied experiment template before
running it, including pinned query/corpus revisions, selected languages,
privacy boundaries, expected cost, and the decision it is intended to inform.
```

- [ ] **Step 3: Create the experiment-record convention**

Create `reports/experiments/README.md` with these rules:

```markdown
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
```

- [ ] **Step 4: Create the manifest template**

Create `reports/experiments/_template/manifest.yaml` as valid example data:

```yaml
experiment:
  id: mast-multilingual-bm25-smoke-v1
  run_date: 2026-08-14
  status: planned
  track: multilingual
  languages: [en]
  hypothesis: A bounded lexical baseline establishes retrieval and trace-format behavior.

data:
  query_dataset: mast-benchmark/multilingual-queries-2026
  query_revision: a03771f51db22a0385e1ee36ff2776f11092ec53
  query_configs: [en]
  query_count: 50
  corpus_dataset: mast-benchmark/100k-corpus-2026
  corpus_revision: 8c0eab1689410716fe699083b4ea5898e7cc3673
  corpus_count: 100195

system:
  retriever: unselected
  model: unselected
  strategy: retrieval_only
  config_path: null

artifacts:
  output_dir: outputs/mast-multilingual-bm25-smoke-v1
  submission_candidate: null

metrics:
  retrieval_recall: null
  answer_accuracy: null
  mean_search_turns: null

cost:
  model_usd: null
  compute_usd: null

decision:
  outcome: not_run
  evidence: No result has been recorded.

privacy:
  plaintext_queries_committed: false
  raw_document_text_committed: false
  provider_responses_committed: false
  generated_answers_committed: false
```

- [ ] **Step 5: Create the notes template**

Create `reports/experiments/_template/notes.md`:

```markdown
# Experiment notes

## Summary

State the decision-facing result first.

## Method

Describe the selected languages, retrieval/generation strategy, and controls.

## Results

Report only metrics that are comparable within the same task and cutoff.

## Observations

Record qualitative behavior without including plaintext queries or raw text.

## Limitations

Separate unknowns from verified failures.

## Decision

Record whether the configuration is retained, rejected, or requires more evidence.

## Artifacts

List sanitized tracked evidence and ignored local artifact paths separately.
```

- [ ] **Step 6: Verify the experiment records**

Run:

```bash
test -f experiment.md && \
test -f reports/experiments/README.md && \
test -f reports/experiments/_template/manifest.yaml && \
test -f reports/experiments/_template/notes.md && \
rg -q '^## Current retained configuration$' experiment.md && \
rg -q '^## Active / unmerged$' experiment.md && \
rg -q '^  query_revision: a03771f51db22a0385e1ee36ff2776f11092ec53$' reports/experiments/_template/manifest.yaml && \
rg -q '^  corpus_revision: 8c0eab1689410716fe699083b4ea5898e7cc3673$' reports/experiments/_template/manifest.yaml && \
rg -q '^  plaintext_queries_committed: false$' reports/experiments/_template/manifest.yaml && \
git diff --check
```

Expected: exit 0 with no output.

- [ ] **Step 7: Commit the experiment governance files**

```bash
git add experiment.md reports/experiments/README.md \
  reports/experiments/_template/manifest.yaml \
  reports/experiments/_template/notes.md
git commit -m "docs: add minimal experiment ledger"
```

### Task 2: Submission control sheet

**Files:**

- Create: `submissions/mast-2026/SUBMISSION_LEDGER.md`

**Interfaces:**

- Consumes: experiment IDs and candidate paths from `reports/experiments/<experiment_id>/manifest.yaml`.
- Produces: the sole control sheet for candidate, validated, submitted, accepted, and rejected organizer JSONL files.

- [ ] **Step 1: Run the ledger contract check and confirm it fails**

Run:

```bash
test -f submissions/mast-2026/SUBMISSION_LEDGER.md && \
rg -q 'three files per language' submissions/mast-2026/SUBMISSION_LEDGER.md
```

Expected: nonzero exit because the ledger does not exist.

- [ ] **Step 2: Create the submission ledger**

Create `submissions/mast-2026/SUBMISSION_LEDGER.md`:

```markdown
# MAST 2026 submission ledger

This is the control sheet for organizer-facing JSONL files. MAST permits at most three files per language.
Add rows only for concrete candidate runs; do not invent hashes, counts,
organizer identifiers, or portal timestamps.

Allowed statuses are `candidate`, `validated`, `submitted`, `accepted`, and
`rejected`.

## Multilingual track

| Priority | Language/config | Run ID | Status | Upload file | SHA-256 | Rows | Validation evidence | Portal receipt |
|---:|---|---|---|---|---|---:|---|---|

No candidate runs recorded.

## Indic track

| Priority | Language/config | Run ID | Status | Upload file | SHA-256 | Rows | Validation evidence | Portal receipt |
|---:|---|---|---|---|---|---:|---|---|

No candidate runs recorded.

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
```

- [ ] **Step 3: Verify the ledger contract**

Run:

```bash
rg -q 'at most three files per language' submissions/mast-2026/SUBMISSION_LEDGER.md && \
rg -q '^## Multilingual track$' submissions/mast-2026/SUBMISSION_LEDGER.md && \
rg -q '^## Indic track$' submissions/mast-2026/SUBMISSION_LEDGER.md && \
rg -q '`candidate`, `validated`, `submitted`, `accepted`, and' submissions/mast-2026/SUBMISSION_LEDGER.md && \
rg -q 'string IDs such as `hi-798`' submissions/mast-2026/SUBMISSION_LEDGER.md && \
rg -q 'reasoning steps' submissions/mast-2026/SUBMISSION_LEDGER.md && \
rg -q 'tool-call information' submissions/mast-2026/SUBMISSION_LEDGER.md && \
rg -q 'per-search-round retrieved document IDs' submissions/mast-2026/SUBMISSION_LEDGER.md && \
rg -q 'final English answer' submissions/mast-2026/SUBMISSION_LEDGER.md && \
rg -q "referenced file's bytes are immutable" submissions/mast-2026/SUBMISSION_LEDGER.md && \
git diff --check
```

Expected: exit 0 with no output.

- [ ] **Step 4: Commit the submission ledger**

```bash
git add submissions/mast-2026/SUBMISSION_LEDGER.md
git commit -m "docs: add MAST submission ledger"
```

### Task 3: Safe environment and GCP KMS-backed SOPS workflow

**Files:**

- Create: `.gitignore`
- Create: `.env.example`
- Create: `.sops.yaml`
- Create (generated ciphertext): `config/secrets.sops.env`
- Modify: `README.md`

**Interfaces:**

- Consumes: Google Application Default Credentials with encrypt/decrypt access to `projects/np-public-training/locations/global/keyRings/sops/cryptoKeys/sops-key`.
- Produces: tracked variable inventory in `.env.example`, committed SOPS ciphertext in `config/secrets.sops.env`, and ignored local `.env` materialized by `sops decrypt`.

- [ ] **Step 1: Run the environment contract check and confirm it fails**

Run:

```bash
test -f .gitignore && \
test -f .env.example && \
test -f .sops.yaml && \
test -f config/secrets.sops.env && \
git check-ignore -q --no-index .env
```

Expected: nonzero exit because the environment and SOPS files do not exist.

- [ ] **Step 2: Create the ignore rules, plaintext template, and SOPS rule**

Create `.gitignore`:

```gitignore
.env
.env.local
config/*.env
!config/*.sops.env
.venv/
.pytest_cache/
__pycache__/
*.pyc
*.pyo
data/
cache/
outputs/
tmp/
traces/
provider-responses/
raw-documents/
decrypted-queries/
*decrypted*quer*
*quer*decrypted*
*plaintext*quer*
*quer*plaintext*
*.log
*.pid
```

Create `.env.example`:

```dotenv
# Optional Hugging Face authentication for Hub access and rate limits.
HF_TOKEN=

# Hosted model access when an OpenRouter-backed experiment is selected.
OPENROUTER_API_KEY=

# Remote compute access when a Runpod-backed experiment is selected.
RUNPOD_API_KEY=
```

Create `.sops.yaml`:

```yaml
creation_rules:
  - path_regex: ^config/secrets\.sops\.env$
    gcp_kms: projects/np-public-training/locations/global/keyRings/sops/cryptoKeys/sops-key
```

- [ ] **Step 3: Generate the committed ciphertext without creating a plaintext file**

Run from the repository root:

```bash
mkdir -p config
printf '%s\n' \
  'HF_TOKEN=replace-with-hf-token' \
  'OPENROUTER_API_KEY=replace-with-openrouter-key' \
  'RUNPOD_API_KEY=replace-with-runpod-key' | \
  sops encrypt \
    --filename-override config/secrets.sops.env \
    --input-type dotenv \
    --output-type dotenv \
    --output config/secrets.sops.env \
    /dev/stdin
```

Expected: exit 0 and `config/secrets.sops.env` contains `ENC[AES256_GCM` values plus SOPS GCP KMS metadata. The three visible replacement markers must not appear in the ciphertext.

- [ ] **Step 4: Update the repository README**

Replace the title-only `README.md` with:

```markdown
# Multilingual Agentic Search 2026

Research and submission workspace for the Multilingual Agentic Search Track
(MAST) at FIRE 2026. Systems receive multilingual queries, retrieve evidence
from the fixed English BrowseComp-Plus corpus, and produce concise English
answers.

## Start here

- [`research/trec-rag-2026-reference-findings.md`](research/trec-rag-2026-reference-findings.md)
  — pinned benchmark facts and the reference-repository comparison.
- [`experiment.md`](experiment.md) — human decision ledger.
- [`reports/experiments/README.md`](reports/experiments/README.md) —
  per-experiment record convention.
- [`submissions/mast-2026/SUBMISSION_LEDGER.md`](submissions/mast-2026/SUBMISSION_LEDGER.md)
  — exact organizer-file control sheet.
- [`links.mkd`](links.mkd) — original source links.

Important dates:

- Run submission: **2026-09-15**
- Results declaration: **2026-09-30**
- Working-note deadline: **2026-10-15**

## Private artifact boundary

Do not commit decrypted benchmark queries, prompt/event traces containing them,
raw document text, provider responses, generated answers, caches, or debug
bundles. Keep any temporarily decrypted query exports under the ignored
`decrypted-queries/` directory. Filename rules are only a secondary backstop;
they cannot identify plaintext stored under an arbitrary name. Directory names
`data/`, `cache/`, `outputs/`, `tmp/`, `traces/`, `provider-responses/`, and
`raw-documents/` are reserved for private artifacts and ignored at any depth.
Store sanitized aggregate evidence directly in an experiment record under a
descriptive name, not beneath those reserved directories. Track only sanitized
aggregate evidence and deliberately reviewed organizer files.

## Environment and shared secrets

`.env.example` lists supported variable names without credentials. Shared values
are committed only as `config/secrets.sops.env`, encrypted by the GCP KMS key in
`.sops.yaml`. Google Application Default Credentials must have access to that
key; GCP credentials do not belong in this repository or dotenv file. Plaintext
dotenv files under `config/` are ignored; only `*.sops.env` ciphertext remains
trackable there.

Materialize an ignored local environment and verify its ignore rule:

```bash
sops decrypt --output .env config/secrets.sops.env
git check-ignore .env
```

At scaffold creation, the decrypted values were visibly non-operational
replacement markers. Do not infer the current contents from that historical
fact; treat every committed ciphertext file as sensitive. Add or replace real
shared values only through SOPS:

```bash
sops config/secrets.sops.env
sops decrypt --output .env config/secrets.sops.env
```

Never print decrypted values or commit `.env`/`.env.local`.

This scaffold intentionally uses one GCP KMS recipient. Before storing real
shared credentials, confirm that its decrypt principals and key
ownership/recovery policy meet the team's needs.
```

- [ ] **Step 5: Verify ignore boundaries**

Run:

```bash
(
  set -euo pipefail

  for path in \
    .env .env.local data/sample.jsonl cache/index/file outputs/run/result.jsonl \
    tmp/work traces/events.jsonl provider-responses/raw.json \
    raw-documents/doc.json decrypted-queries/ \
    decrypted-queries.csv decrypted-queries.parquet decrypted_queries.json \
    plaintext-queries.jsonl mast-multilingual-queries-decrypted.txt \
    config/secrets.env config/decrypted.env config/local.env \
    run.log; do
    git check-ignore -q --no-index "$path"
  done

  for path in \
    submissions/mast-2026/run.jsonl \
    reports/experiments/example/manifest.yaml \
    config/secrets.sops.env config/new.sops.env; do
    if git check-ignore -q --no-index "$path"; then
      printf 'unexpectedly ignored trackable path: %s\n' "$path" >&2
      exit 1
    else
      ignore_status=$?
      test "$ignore_status" -eq 1
    fi
  done
)
```

Expected: exit 0. Private/local paths are ignored; submission, manifest, and encrypted-secret paths remain trackable.

- [ ] **Step 6: Verify SOPS ciphertext and a temporary decrypt without printing values**

Run:

```bash
(
  set -euo pipefail

  # Prove the cleanup control flow without invoking sops, KMS, or any decrypt.
  control_file=$(mktemp /tmp/mast-sops-control.XXXXXX)
  chmod 600 "$control_file"
  if (
    set -euo pipefail
    cleanup_control() {
      local exit_status=$?
      unlink -- "$control_file" || exit_status=$?
      return "$exit_status"
    }
    trap cleanup_control EXIT
    printf '%s\n' control-marker > "$control_file"
    false
  ); then
    printf 'injected early failure unexpectedly succeeded\n' >&2
    exit 1
  fi
  test ! -e "$control_file"

  secret_check=$(mktemp /tmp/mast-sops-check.XXXXXX)
  cleanup_secret() {
    local exit_status=$?
    unlink -- "$secret_check" || exit_status=$?
    return "$exit_status"
  }
  trap cleanup_secret EXIT
  chmod 600 "$secret_check"
  sops decrypt --output "$secret_check" config/secrets.sops.env

  test "$(sed -n -E 's/^([A-Za-z_][A-Za-z0-9_]*)=.*/\1/p' "$secret_check" | sort | tr '\n' ' ')" = \
    'HF_TOKEN OPENROUTER_API_KEY RUNPOD_API_KEY '
  rg -q '^HF_TOKEN=replace-with-hf-token$' "$secret_check"
  rg -q '^OPENROUTER_API_KEY=replace-with-openrouter-key$' "$secret_check"
  rg -q '^RUNPOD_API_KEY=replace-with-runpod-key$' "$secret_check"
  if rg -q 'replace-with-(hf-token|openrouter-key|runpod-key)' config/secrets.sops.env; then
    printf 'plaintext replacement marker found in ciphertext\n' >&2
    exit 1
  else
    marker_status=$?
    test "$marker_status" -eq 1
  fi
  rg -q 'projects/np-public-training/locations/global/keyRings/sops/cryptoKeys/sops-key' \
    config/secrets.sops.env
)
```

Expected: exit 0 with no decrypted values printed. The injected control test
must fail nonzero while its `EXIT` trap removes the temporary file; the real
decrypt assertions must then pass and their `EXIT` trap must remove the
temporary plaintext with `unlink`.

This is a one-time scaffold-creation check for the initial placeholder
ciphertext. After real values replace the markers, keep the variable-name,
ciphertext, KMS-metadata, and cleanup checks, but do not use placeholder-value
assertions as a current-state verifier.

- [ ] **Step 7: Run full repository verification**

Run:

```bash
(
  set -euo pipefail

  git diff --check
  test -f research/trec-rag-2026-reference-findings.md
  test -f docs/superpowers/specs/2026-08-14-minimal-repository-governance-design.md
  test -f experiment.md
  test -f reports/experiments/_template/manifest.yaml
  test -f submissions/mast-2026/SUBMISSION_LEDGER.md
  test -f config/secrets.sops.env
  rg -q '2026-09-15' README.md
  rg -q 'three files per language' submissions/mast-2026/SUBMISSION_LEDGER.md

  scan_roots=(
    README.md AGENTS.md CLAUDE.md .env.example .gitignore .sops.yaml experiment.md
    config
    research docs/superpowers/specs docs/superpowers/plans
    reports/experiments submissions/mast-2026
  )
  token_pattern='(gh[op]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{20,}|hf_[A-Za-z0-9]{20,}|Bearer[[:space:]][A-Za-z0-9._-]{20,})'
  if rg -n -I "$token_pattern" "${scan_roots[@]}"; then
    printf 'concrete bearer-token signature found in scanned text roots\n' >&2
    exit 1
  else
    token_scan_status=$?
    test "$token_scan_status" -eq 1
  fi
  private_key_pattern='-----BEGIN (RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----'
  if rg -n -I -- "$private_key_pattern" "${scan_roots[@]}"; then
    printf 'private-key signature found in scanned text roots\n' >&2
    exit 1
  else
    private_key_scan_status=$?
    test "$private_key_scan_status" -eq 1
  fi

  for private_dir in data cache outputs traces provider-responses raw-documents decrypted-queries; do
    tracked_private_paths=$(git ls-files -- "$private_dir" "$private_dir/" "$private_dir/**")
    test -z "$tracked_private_paths"
  done

  while IFS= read -r dotenv_path; do
    case "$dotenv_path" in
      *.sops.env) ;;
      *)
        printf 'tracked plaintext config dotenv: %s\n' "$dotenv_path" >&2
        exit 1
        ;;
    esac
  done < <(git ls-files 'config/*.env')
)
```

Expected: exit 0. The scan covers all changed text roots, including research,
specification, plan, config, and agent-instruction files, and rejects concrete
bearer-token or private-key signatures. No tracked `data/`, `cache/`,
`outputs/`, `traces/`, `provider-responses/`, `raw-documents/`, or
`decrypted-queries/` path may exist, and no plaintext `config/*.env` may be
tracked. No live
benchmark/model/cloud operation is required beyond SOPS encrypt/decrypt against
the existing KMS key.

- [ ] **Step 8: Commit the environment, SOPS, and orientation files**

```bash
git add .gitignore .env.example .sops.yaml config/secrets.sops.env README.md
git commit -m "chore: add GCP KMS-backed SOPS environment"
git status --short --branch
```

Expected: commit succeeds and the final status has no uncommitted task files. Because the checkout is detached, do not push or create a branch.
