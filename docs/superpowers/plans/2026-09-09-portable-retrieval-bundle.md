# Portable Retrieval Bundle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and restore a checksum-pinned, seven-shard private retrieval bundle so fresh research workers can reach retrieval without reading 1,930 cache objects serially.

**Architecture:** Add a typed bundle module beside the canonical research runner. It materializes complete embeddings from the existing cache without model inference, packages each canonical passage/embedding shard as a deterministic uncompressed tar, and restores archives through strict validation and atomic promotion. The research runner keeps consuming the same `index-inputs.json` paths, so retrieval and answer behavior do not change.

**Tech Stack:** Python 3.12, `msgspec`, NumPy, PyArrow, standard-library `tarfile`, Typer, pytest, Hugging Face CLI, dstack.

**Spec:** `docs/superpowers/specs/2026-09-09-portable-retrieval-bundle-design.md`

## Global Constraints

- Keep `EmbeddingArtifactCache` as the authoritative reusable-computation cache; the bundle is a private transport artifact only.
- Use schema `mast-retrieval-bundle-v1` and exactly seven shard archives for the real MAST corpus.
- Build uncompressed, deterministic tar archives with sorted members and fixed metadata.
- Bundle building is cache-only and must perform zero embedding-model loads and zero provider calls.
- Reject missing, partial, malformed, or identity-mismatched cache artifacts.
- Reject unsafe archive paths, links, devices, duplicates, unexpected members, and size or digest mismatches.
- Extract to same-filesystem staging directories and atomically promote only complete validated shards.
- Existing validated destinations are reusable; existing invalid destinations are not overwritten.
- Keep passages, embeddings, queries, answers, traces, credentials, and the bundle itself out of Git.
- Keep the Hugging Face Bucket private and use an immutable, initially empty remote prefix.
- Do not change dense retrieval, reranking, candidate depths, prompts, model roles, or language behavior.
- Do not add BM25, live-web retrieval, parametric knowledge, or a provider-specific volume.
- Do not launch a paid remote job until local verification passes and a fresh dstack preview records the expected cost and calls.

## File Structure

- Modify `src/mast_retrieval/full_index.py`: own the reusable typed loader for private `index-inputs.json` files.
- Modify `scripts/verify_full_index.py`: consume the package loader instead of retaining a duplicate parser.
- Create `src/mast_retrieval/research/bundle.py`: own bundle contracts, deterministic build, strict read, and atomic restore.
- Modify `src/mast_retrieval/research/__init__.py`: export only the supported bundle entry points and result type.
- Modify `src/mast_retrieval/cli.py`: expose `research bundle-build` and `research bundle-restore` as thin adapters.
- Create `tests/research/test_bundle.py`: cover bundle construction, identity, determinism, security, corruption, and restore behavior.
- Modify `tests/research/test_cli.py`: prove CLI argument forwarding and safe summaries.
- Modify `scripts/run_research_runner_dstack_smoke.sh`: replace seven serial `mast-retrieval embed` restores with one validated local bundle restore.
- Modify `configs/dstack/research-runner-english-smoke-v1.dstack.yml`: include the bundle module/tests only if required by the source-only runtime and pin the bundle URI/identity through environment.
- Modify `tests/test_research_runner_dstack_smoke.py`: lock the bulk-sync, restore, privacy, and no-model-restore contract.
- Create `reports/experiments/mast-retrieval-bundle-v1/README.md`: record hypothesis, pinned inputs, commands, timings, costs, outcome, and retain/reject decision without private data.

---

### Task 1: Reusable Private Index-Input Loader

**Files:**
- Modify: `src/mast_retrieval/full_index.py`
- Modify: `scripts/verify_full_index.py`
- Modify: `tests/test_full_index.py`
- Modify: `tests/test_verify_full_index.py`

**Interfaces:**
- Consumes: JSON object with a non-empty `shards` list and fields already used by `ShardIndexInput`.
- Produces: `load_shard_index_inputs(path: Path) -> tuple[ShardIndexInput, ...]`.
- Produces: a package-owned parser used by the bundle builder and the existing verification script.

- [ ] **Step 1: Write failing loader tests**

Add tests that serialize `_all_inputs(...)` into the existing private manifest
shape, load it through the package, and reject malformed cache identity or a
non-list shard value:

```python
def test_loads_private_shard_index_inputs(tmp_path: Path) -> None:
    inputs = _all_inputs(tmp_path / "private")
    path = tmp_path / "index-inputs.json"
    path.write_bytes(msgspec.json.encode({
        "shards": [
            {
                "shard": item.shard,
                "source_sha256": item.source_sha256,
                "passage_path": str(item.passage_path),
                "embedding_manifest_path": str(item.embedding_manifest_path),
                "cache_identity": item.cache_identity,
                "passage_uri": item.passage_uri,
                "embedding_cache_uri": item.embedding_cache_uri,
            }
            for item in inputs
        ]
    }))

    assert load_shard_index_inputs(path) == inputs


@pytest.mark.parametrize("payload", [{"shards": {}}, {"shards": [{"shard": "0000"}]}])
def test_rejects_invalid_private_shard_index_inputs(
    tmp_path: Path, payload: object
) -> None:
    path = tmp_path / "index-inputs.json"
    path.write_bytes(msgspec.json.encode(payload))

    with pytest.raises(ValueError, match="private shard input manifest is invalid"):
        load_shard_index_inputs(path)
```

- [ ] **Step 2: Run the focused tests and confirm the missing import**

Run:

```bash
uv run pytest tests/test_full_index.py tests/test_verify_full_index.py -q
```

Expected: FAIL because `load_shard_index_inputs` is not exported by
`mast_retrieval.full_index`.

- [ ] **Step 3: Move the parser into `full_index.py`**

Implement the typed parser with one stable error boundary:

```python
def load_shard_index_inputs(path: Path) -> tuple[ShardIndexInput, ...]:
    """Load private local addresses and typed cache identities."""

    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = payload["shards"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("input shard list is empty")
        return tuple(
            ShardIndexInput(
                shard=str(row["shard"]),
                source_sha256=str(row["source_sha256"]),
                passage_path=Path(row["passage_path"]),
                embedding_manifest_path=Path(row["embedding_manifest_path"]),
                cache_identity=msgspec.convert(
                    row["cache_identity"], type=EmbeddingCacheIdentity
                ),
                passage_uri=str(row["passage_uri"]),
                embedding_cache_uri=str(row["embedding_cache_uri"]),
            )
            for row in rows
        )
    except (
        OSError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
        msgspec.ValidationError,
    ) as exc:
        raise ValueError("private shard input manifest is invalid") from exc
```

Import `json`, replace `scripts/verify_full_index.py::load_shard_inputs` with
the package function, and preserve the script's public behavior.

- [ ] **Step 4: Run focused tests and static checks**

Run:

```bash
uv run pytest tests/test_full_index.py tests/test_verify_full_index.py -q
uv run ruff check src/mast_retrieval/full_index.py scripts/verify_full_index.py tests/test_full_index.py tests/test_verify_full_index.py
uv run mypy
```

Expected: all pass.

- [ ] **Step 5: Commit the loader extraction**

```bash
git add src/mast_retrieval/full_index.py scripts/verify_full_index.py tests/test_full_index.py tests/test_verify_full_index.py
git commit -m "refactor: expose private index input loader"
```

### Task 2: Deterministic Cache-Only Bundle Builder

**Files:**
- Create: `src/mast_retrieval/research/bundle.py`
- Create: `tests/research/test_bundle.py`

**Interfaces:**
- Consumes: `load_shard_index_inputs(path)`, `EmbeddingArtifactCache`, `ArtifactStoreLike`, `build_full_index_manifest`, canonical passage files, and canonical embedding directories.
- Produces: `BundleMember(path: str, size: int, sha256: str)`.
- Produces: `BundleShard(shard: str, archive: str, size: int, sha256: str, source_sha256: str, passage_manifest_sha256: str, embedding_manifest_sha256: str, cache_identity_sha256: str, members: tuple[BundleMember, ...])`.
- Produces: `RetrievalBundleManifest(schema: str, bundle_id: str, index_inputs_sha256: str, corpus_id: str, corpus_revision: str, embedding_model_id: str, embedding_model_revision: str, tokenizer_revision: str, embedding_config_sha256: str, code_revision: str, shards: tuple[BundleShard, ...])`.
- Produces: `build_retrieval_bundle(*, index_inputs_path: Path, output_dir: Path, artifact_store: ArtifactStoreLike, expected_documents_by_shard: Mapping[str, int] = MAST_DOCUMENTS_BY_SHARD) -> RetrievalBundleManifest`.
- Produces: `read_retrieval_bundle_manifest(path: Path) -> RetrievalBundleManifest`.

- [ ] **Step 1: Write failing contract, determinism, and cache-only tests**

Build a seven-one-document fixture using the helpers from
`tests/test_full_index.py`, publish embeddings into a `MemoryStore`, remove the
canonical embedding directories, then call the new builder. Assert:

```python
manifest = build_retrieval_bundle(
    index_inputs_path=index_inputs_path,
    output_dir=tmp_path / "bundle-a",
    artifact_store=store,
    expected_documents_by_shard=_expected_documents(),
)

assert manifest.schema == "mast-retrieval-bundle-v1"
assert len(manifest.shards) == 7
assert [row.archive for row in manifest.shards] == [
    f"shard-{index:04d}.tar" for index in range(7)
]
assert all((tmp_path / "bundle-a" / row.archive).is_file() for row in manifest.shards)
assert not hasattr(store, "load_model")
```

Build the same fixture in `bundle-b`, then assert identical manifest bytes and
archive digests. Also assert an invalid cache object makes the build fail and
does not leave `bundle-manifest.json`.

- [ ] **Step 2: Run the focused test and confirm the missing module**

Run:

```bash
uv run pytest tests/research/test_bundle.py -q
```

Expected: FAIL because `mast_retrieval.research.bundle` does not exist.

- [ ] **Step 3: Define strict typed contracts and manifest decoding**

Use frozen `msgspec.Struct` records and validate lowercase 64-character SHA-256
values, sorted unique shards, `shard-NNNN.tar` filenames, sorted unique member
paths, positive sizes, and schema equality. `read_retrieval_bundle_manifest`
must convert all decode/validation errors to:

```python
raise ValueError("retrieval bundle manifest is invalid") from exc
```

Compute the bundle ID as:

```python
bundle_id = "mast-full-index-" + hashlib.sha256(
    b"mast-retrieval-bundle-v1\0" + index_inputs_path.read_bytes()
).hexdigest()[:20]
```

Populate the model, tokenizer, configuration, corpus, source, passage,
embedding-manifest, and cache-identity fields from the validated
`FullIndexManifest`. Record a 40-character Git revision when available and the
all-zero revision when the source-only runtime has no Git executable. A bundle
format change that can alter bytes requires a schema-version change; the Git
revision is provenance and does not independently change bundle identity.

- [ ] **Step 4: Implement cache-only shard materialization**

For each `ShardIndexInput`, validate the passage parquet and its sibling
`passage_path.with_suffix(".manifest.json")`. If the embedding manifest is
absent, restore its parent directory using:

```python
restored = EmbeddingArtifactCache(
    artifact_store, item.cache_identity
).restore(item.embedding_manifest_path.parent)
if restored is None or not restored.complete:
    raise ValueError(f"shard {item.shard} has no complete embedding cache hit")
```

If the manifest already exists, run the same cache identity and batch
validation through the existing full-index builder. Never import or call
`load_embedding_model`, `embed_shards`, a reranker, or a provider client from
the bundle module.

- [ ] **Step 5: Implement deterministic shard archives**

For each shard, include exactly the passage parquet, passage manifest,
embedding manifest, and every batch named by the embedding manifest. Map them
to safe members under `shard-NNNN/passages/` and
`shard-NNNN/embeddings/`. Write members in lexical order with:

```python
info = tarfile.TarInfo(member_name)
info.size = source.stat().st_size
info.mtime = 0
info.uid = 0
info.gid = 0
info.uname = ""
info.gname = ""
info.mode = 0o600
```

Write each archive to a unique temporary path in `output_dir`, fsync it, and
`os.replace` it into place. Write `bundle-manifest.json` last and atomically.
Refuse a non-empty `output_dir`.

- [ ] **Step 6: Run the bundle tests and static checks**

Run:

```bash
uv run pytest tests/research/test_bundle.py -q
uv run ruff check src/mast_retrieval/research/bundle.py tests/research/test_bundle.py
uv run mypy
```

Expected: all pass and the deterministic archives have identical SHA-256
digests across two output directories.

- [ ] **Step 7: Commit the builder**

```bash
git add src/mast_retrieval/research/bundle.py tests/research/test_bundle.py
git commit -m "feat: build deterministic retrieval bundles"
```

### Task 3: Hardened Atomic Bundle Restore

**Files:**
- Modify: `src/mast_retrieval/research/bundle.py`
- Modify: `tests/research/test_bundle.py`

**Interfaces:**
- Consumes: `RetrievalBundleManifest`, downloaded archives, and the configured `ShardIndexInput` destinations.
- Produces: `restore_retrieval_bundle(*, bundle_dir: Path, index_inputs_path: Path, expected_documents_by_shard: Mapping[str, int] = MAST_DOCUMENTS_BY_SHARD) -> RetrievalBundleManifest`.
- Preserves: the original configured passage and embedding destinations.

- [ ] **Step 1: Write failing happy-path and idempotence tests**

Build a fixture bundle, remove all canonical passage and embedding files, then
restore it and prove the existing validators consume the result:

```python
restored = restore_retrieval_bundle(
    bundle_dir=bundle_dir,
    index_inputs_path=index_inputs_path,
    expected_documents_by_shard=_expected_documents(),
)
inputs = load_shard_index_inputs(index_inputs_path)
validated = build_full_index_manifest(
    inputs, expected_documents_by_shard=_expected_documents()
)

assert restored == read_retrieval_bundle_manifest(
    bundle_dir / "bundle-manifest.json"
)
assert validated.total_documents == 7
assert restore_retrieval_bundle(
    bundle_dir=bundle_dir,
    index_inputs_path=index_inputs_path,
    expected_documents_by_shard=_expected_documents(),
) == restored
```

- [ ] **Step 2: Write failing adversarial archive tests**

Parameterize malicious replacement archives containing `../escape`, an
absolute path, a symlink, a hard link, a FIFO, a duplicate member, an unexpected
member, a modified member, and a member whose declared size differs. Also test
a modified archive digest, mismatched index-input bytes, and an existing invalid
destination. Every case must raise `ValueError` and must not create or modify a
configured final destination.

- [ ] **Step 3: Run the focused tests and confirm restore is missing**

Run:

```bash
uv run pytest tests/research/test_bundle.py -q
```

Expected: builder tests pass and restore/security tests fail because
`restore_retrieval_bundle` is not implemented.

- [ ] **Step 4: Implement pre-extraction archive validation**

Before opening an archive, verify its basename, byte size, and SHA-256 against
the manifest. Inspect every `TarInfo` and require:

```python
def _safe_member(info: tarfile.TarInfo, expected: set[str]) -> bool:
    path = PurePosixPath(info.name)
    return (
        info.isfile()
        and not path.is_absolute()
        and ".." not in path.parts
        and info.name in expected
    )
```

Track names in a set and reject duplicates. Require exact equality between the
observed and declared member-name sets. Do not use `TarFile.extract` or
`extractall`; stream each regular file into an explicitly constructed staging
path.

- [ ] **Step 5: Implement verified extraction and atomic promotion**

For each streamed member, hash and count bytes while writing. Reject a size or
digest mismatch before promotion. Map standardized archive members back to the
exact `passage_path`, sibling passage-manifest path, and
`embedding_manifest_path.parent` from the matching `ShardIndexInput`.

Use fresh same-filesystem sibling staging paths. Validate all restored shards
with `build_full_index_manifest` before promoting anything. Promote complete
shard roots with `os.replace`; if promotion fails, roll back already renamed
roots from same-filesystem backups. Remove only builder-owned staging and backup
directories in `finally` blocks.

If every configured destination already exists, validate it and return without
writing. If only part exists or validation fails, raise:

```python
ValueError("existing retrieval destination is incomplete or invalid")
```

- [ ] **Step 6: Run restore tests and the full-index integration tests**

Run:

```bash
uv run pytest tests/research/test_bundle.py tests/test_full_index.py -q
uv run ruff check src/mast_retrieval/research/bundle.py tests/research/test_bundle.py
uv run mypy
```

Expected: all pass, no escape file exists, and invalid destinations retain their
original bytes.

- [ ] **Step 7: Commit restore support**

```bash
git add src/mast_retrieval/research/bundle.py tests/research/test_bundle.py
git commit -m "feat: restore retrieval bundles safely"
```

### Task 4: Supported Research CLI Commands

**Files:**
- Modify: `src/mast_retrieval/research/__init__.py`
- Modify: `src/mast_retrieval/cli.py`
- Modify: `tests/research/test_cli.py`

**Interfaces:**
- Consumes: `build_retrieval_bundle_from_cache_directory` and `restore_retrieval_bundle`.
- Produces: `mast-retrieval research bundle-build --index-inputs PATH --cache-root PATH --output-dir PATH`.
- Produces: `mast-retrieval research bundle-restore --bundle-dir PATH --index-inputs PATH`.
- Produces: safe one-line JSON summaries containing identities, counts, and archive bytes only.

- [ ] **Step 1: Write failing CLI forwarding and privacy tests**

Monkeypatch package entry points with fakes and invoke both commands through
`CliRunner`. Assert exact `Path` forwarding and summaries such as:

```python
assert json.loads(result.stdout) == {
    "archive_bytes": 123,
    "bundle_id": "mast-full-index-0123456789abcdef0123",
    "schema": "mast-retrieval-bundle-v1",
    "shard_count": 7,
    "status": "built",
}
```

Write private sentinel text into the fixture and assert it is absent from
stdout and exception messages.

- [ ] **Step 2: Run the CLI tests and confirm commands are absent**

Run:

```bash
uv run pytest tests/research/test_cli.py -q
```

Expected: FAIL because `bundle-build` and `bundle-restore` are unknown.

- [ ] **Step 3: Add thin Typer adapters**

Export `RetrievalBundleManifest`,
`build_retrieval_bundle_from_cache_directory`, and
`restore_retrieval_bundle` from `mast_retrieval.research`. The build command
requires `--cache-root` and reads the HF-CLI-synced object hierarchy through a
read-only local `ArtifactStoreLike`; it must not construct a remote
`ArtifactStore`. The restore command likewise performs no remote access and
therefore works without `HF_TOKEN` after download.

Both commands print canonical JSON containing only status, schema, bundle ID,
shard count, and total archive bytes. Do not print local paths, remote URIs,
member names, corpus text, or exception chaining that contains private values.

- [ ] **Step 4: Run CLI tests, help smoke, and static checks**

Run:

```bash
uv run pytest tests/research/test_cli.py tests/research/test_bundle.py -q
uv run mast-retrieval research --help
env -u HF_TOKEN -u OPENROUTER_API_KEY uv run mast-retrieval research bundle-restore --help
uv run ruff check src/mast_retrieval/research src/mast_retrieval/cli.py tests/research
uv run mypy
```

Expected: all pass; restore help needs no credentials and lists both required
paths.

- [ ] **Step 5: Commit the public interface**

```bash
git add src/mast_retrieval/research/__init__.py src/mast_retrieval/cli.py tests/research/test_cli.py
git commit -m "feat: expose retrieval bundle commands"
```

### Task 5: Replace Serial dstack Cache Restoration

**Files:**
- Modify: `scripts/run_research_runner_dstack_smoke.sh`
- Modify: `configs/dstack/research-runner-english-smoke-v1.dstack.yml`
- Modify: `tests/test_research_runner_dstack_smoke.py`

**Interfaces:**
- Consumes: private HF bundle prefix, `hf buckets sync`, `bundle-manifest.json`, and `research bundle-restore`.
- Produces: a source-only runtime wrapper that downloads a few large objects, restores validated canonical paths, and then invokes the unchanged `research run`.

- [ ] **Step 1: Write failing wrapper-contract tests**

Replace assertions tied to `for shard in` with assertions that require:

```python
assert 'bundle_uri="$bucket_root/artifacts/retrieval-bundles/' in script
assert 'hf buckets sync "$bundle_uri" "$bundle_dir"' in script
assert "research bundle-restore" in script
assert script.index("research preflight") < script.index("hf buckets sync \"$bundle_uri\"")
assert script.index("research bundle-restore") < script.index("research run")
assert "mast-retrieval embed" not in script
assert "for shard in" not in script
```

Require `bundle_download_started`, `bundle_download_complete`,
`bundle_restore_started`, and `bundle_restore_complete` stage markers. Assert
they contain no qid, query, answer, or document text.

- [ ] **Step 2: Run the wrapper tests and confirm the serial loop fails them**

Run:

```bash
uv run pytest tests/test_research_runner_dstack_smoke.py -q
```

Expected: FAIL because the wrapper still calls `mast-retrieval embed` in a
seven-shard loop.

- [ ] **Step 3: Change the wrapper to bulk download and restore**

Set an immutable pinned `bundle_uri` and `/tmp` `bundle_dir`. After research
preflight, emit the safe stage marker, run one `hf buckets sync`, emit completion,
then run:

```bash
mast-retrieval research bundle-restore \
  --bundle-dir "$bundle_dir" \
  --index-inputs "$input_dir/index-inputs.json"
```

Remove source-manifest download, per-shard passage sync, passage verification,
and every `mast-retrieval embed` call. Keep the existing result checksum,
private output sync, clean re-download verification, and workload status trap.

- [ ] **Step 4: Keep the dstack job portable and cost-bounded**

Preserve the digest-pinned GHCR image, source-only code mount, Runpod backend,
on-demand policy, 48-GB GPU minimum, `$1.00/hour` ceiling, and 45-minute
duration. Do not add a Runpod volume. Ensure the static preflight checks the
bundle commands exist but performs no HF read, model load, or provider call.

- [ ] **Step 5: Run wrapper tests and local static preflight**

Run:

```bash
uv run pytest tests/test_research_runner_dstack_smoke.py -q
bash scripts/run_research_runner_dstack_smoke.sh --preflight
uv run ruff check tests/test_research_runner_dstack_smoke.py
```

Expected: all pass and static preflight reports maximum provider calls of two
for the single-query smoke.

- [ ] **Step 6: Commit dstack integration**

```bash
git add scripts/run_research_runner_dstack_smoke.sh configs/dstack/research-runner-english-smoke-v1.dstack.yml tests/test_research_runner_dstack_smoke.py
git commit -m "perf: restore research index from shard bundles"
```

### Task 6: Full Verification, Private Bundle Build, and Measured Acceptance

**Files:**
- Create: `reports/experiments/mast-retrieval-bundle-v1/README.md`
- Modify only if verification finds an implementation defect: files owned by Tasks 1-5.

**Interfaces:**
- Consumes: locally verified CLI, existing private cache, private HF Bucket, dstack preview, and one English `en-58` smoke.
- Produces: a private bundle, remote SHA-verified copy, credential-free replay evidence, one bounded paid result, and a sanitized retain/reject record.

- [ ] **Step 1: Run the complete local verification gate**

Run:

```bash
uv run pytest -q
uv run ruff check .
uv run mypy
git diff --check
```

Expected: 529 or more tests pass, only the repository's documented optional
skip remains, Ruff and mypy are clean, and no whitespace errors are reported.

- [ ] **Step 2: Perform a private-artifact and secret audit**

Run:

```bash
git status --short
git diff --cached --check
git grep -nE 'OPENROUTER_API_KEY=|HF_TOKEN=|Bearer [A-Za-z0-9]+' -- . ':!*.sops.*'
```

Expected: no generated bundle, passage, embedding, query, answer, credential,
or provider response is staged or tracked; pre-existing unrelated untracked
files remain untouched.

- [ ] **Step 3: Run a cache-only real bundle build**

Use the configured ignored private staging root and the canonical real
`index-inputs.json`. First bulk-sync the seven `embedding_cache_uri` prefixes
in parallel into an ignored cache root while preserving each URI suffix below
`mast-2026-v1`; do not fetch them through `EmbeddingArtifactCache` one object at
a time. Then build from that local hierarchy:

```bash
uv run mast-retrieval research bundle-build \
  --index-inputs artifacts/private/research-input/index-inputs.json \
  --cache-root artifacts/private/bundle-build-cache \
  --output-dir artifacts/private/bundles/mast-full-index-v1
```

Record start/end time, archive sizes/digests, cache hits/misses, model loads,
and provider calls. Expected: seven archives, zero model loads, zero provider
calls, and a complete manifest. If any cache object is missing or invalid, stop
without loading a model and record the exact sanitized failure category.

- [ ] **Step 4: Verify the private remote prefix is suitable**

Use read-only Hugging Face CLI commands to confirm the bucket is private and the
derived immutable prefix is empty. Do not delete or overwrite an existing
prefix. If it is non-empty, compare the complete manifest and every archive
digest; reuse only an exact match, otherwise select the bundle-derived prefix.

- [ ] **Step 5: Upload and independently re-download the bundle**

Upload the locally validated directory with one Hugging Face CLI bulk sync.
Download it into a fresh ignored temporary directory and verify
`bundle-manifest.json`, archive sizes, and all SHA-256 digests with
`read_retrieval_bundle_manifest` and `research bundle-restore`.

Expected: the uploaded and downloaded manifest bytes are identical and all
seven archive hashes match.

- [ ] **Step 6: Prove credential-free replay**

Unset `HF_TOKEN`, `OPENROUTER_API_KEY`, and all remote artifact environment
variables, restore from the freshly downloaded local bundle into a new ignored
fixture destination, and run the existing full-index validation.

Expected: restore and index validation pass with no network, GPU model, or
provider call.

- [ ] **Step 7: Preview the paid dstack smoke**

Run the repository's dstack configuration validation and `dstack apply` in
preview mode. Record the digest-pinned image, selected GPU alternatives,
maximum duration, maximum price, expected bundle downloads, expected zero
embedding inference calls, and maximum two Sol answer calls.

Expected: uploaded source/config payload stays within the repository's
preflight bound; private corpus artifacts are referenced through HF rather than
uploaded with the job; maximum run cost remains at most `$0.75`.

- [ ] **Step 8: Stop for explicit paid-run confirmation**

Present the preview, estimated upper-bound cost, expected artifact destination,
and proof that local/remote bundle validation passed. Do not launch until the
user confirms this specific paid run.

- [ ] **Step 9: Launch one English acceptance query and wait for completion**

After confirmation, launch only `en-58`, monitor through bounded dstack status
checks, and preserve the private output even on TERM/ERR. Report current phase
only when it changes.

Expected: bundle download and restore finish inside 45 minutes, retrieval runs,
and at most two Sol calls produce or repair the final corpus-grounded answer.

- [ ] **Step 10: Record the sanitized experiment decision**

Write `reports/experiments/mast-retrieval-bundle-v1/README.md` with:

```markdown
# MAST Retrieval Bundle v1

- Hypothesis: seven immutable archives reduce fresh-worker preparation time.
- Inputs: bundle/index/model/corpus/code digests only.
- Privacy: private HF Bucket; no query, passage, answer, trace, or credential.
- Local verification: test counts and deterministic fixture hashes.
- Real build: elapsed time, bytes, object count, cache hits/misses, model/provider calls.
- Remote transfer: elapsed time and verified archive digests.
- Acceptance: dstack run ID, GPU type, stage timings, measured cost, final status.
- Decision: retain or reject against the approved success criteria.
```

Do not include raw logs, corpus text, queries, answers, citations, provider
responses, private bucket tokens, or unredacted environment output.

- [ ] **Step 11: Run the completion verification and commit the record**

Run:

```bash
uv run pytest -q
uv run ruff check .
uv run mypy
git diff --check
git status --short
```

Expected: all gates pass and only sanitized code, tests, configuration, design,
plan, and experiment evidence are tracked.

```bash
git add reports/experiments/mast-retrieval-bundle-v1/README.md
git commit -m "experiment: record retrieval bundle acceptance"
```

Do not include unrelated untracked files in this commit.
