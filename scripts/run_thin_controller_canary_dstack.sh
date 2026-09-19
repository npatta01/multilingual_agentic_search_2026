#!/usr/bin/env bash
set -euo pipefail

run_id="${MAST_RESEARCH_RUN_ID:-mast-thin-controller-canary-v8}"
input_id="${MAST_RESEARCH_INPUT_ID:-mast-luna-native-baseline-input-v1}"
bucket_id="${MAST_HF_BUCKET_ID:-}"
artifact_prefix="${MAST_ARTIFACT_PREFIX:-}"
query_hash="${MAST_QUERY_SOURCE_SHA256:-}"
index_hash="${MAST_INDEX_INPUTS_SHA256:-}"
bundle_uri="${MAST_RETRIEVAL_BUNDLE_URI:-}"
bm25_uri="${MAST_BM25_ARTIFACT_URI:-}"
bm25_artifact_id="${MAST_BM25_ARTIFACT_ID:-}"
qids_csv="${MAST_CANARY_QIDS:-ar-684}"
max_cost_usd="${MAST_CANARY_MAX_COST_USD:-6.0}"
require_cache_hit="${MAST_REQUIRE_RETRIEVAL_CACHE_HIT:-false}"

case "$run_id:$max_cost_usd" in
  mast-thin-controller-canary-v8:6.0|mast-thin-controller-warm-cache-v1:2.0) ;;
  *) printf 'unsupported run identity or budget: %s:%s\n' "$run_id" "$max_cost_usd" >&2; exit 2 ;;
esac
[[ "$require_cache_hit" == false || "$require_cache_hit" == true ]]
[[ "${MAST_TEAM_WORKER_MODE:-serial}" == serial ]]
[[ "${MAST_TEAM_PARALLEL_WORKERS:-false}" == false ]]
IFS=',' read -r -a qids <<<"$qids_csv"
[[ ${#qids[@]} -ge 1 ]]
for qid in "${qids[@]}"; do
  case "$qid" in
    ar-684|ml-798|ru-10) ;;
    *) printf 'unsupported canary qid: %s\n' "$qid" >&2; exit 2 ;;
  esac
done

repo_root="${MAST_REPO_ROOT:-$PWD}"
metadata_dir="artifacts/private/research-input/$run_id"
query_dir="decrypted-queries/$run_id"
run_dir="artifacts/private/runs/$run_id"
bundle_dir="/tmp/$run_id-retrieval-bundle"
bm25_dir="/tmp/$run_id-bm25"
verify_dir="/tmp/$run_id-verify"
retrieval_cache_root="${MAST_RETRIEVAL_CACHE_ROOT:-/tmp}"
cache_namespace="$retrieval_cache_root/mast-thin-controller-canary-v8"
bucket_root="hf://buckets/$bucket_id/$artifact_prefix"
input_uri="$bucket_root/experiments/$input_id/input"
output_uri="$bucket_root/experiments/$run_id/output"
query_path="$query_dir/queries.jsonl"
index_inputs_path="$metadata_dir/index-inputs.json"

if [[ ${1:-} == --preflight ]]; then
  [[ $# -eq 1 ]]
  export PYTHONPATH="$repo_root/src:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
  if [[ -x "$repo_root/.venv/bin/python" ]]; then
    py="$repo_root/.venv/bin/python"
  else
    py="$(command -v python3)"
  fi
  "$py" scripts/run_thin_controller_canary.py --preflight \
    --run-id "$run_id" \
    --qids "${qids[@]}"
  printf 'thin controller canary preflight passed run_id=%s qids=%s max_cost_usd=%s output=%s\n' \
    "$run_id" "$qids_csv" "$max_cost_usd" "$output_uri"
  exit 0
fi

[[ $# -eq 0 ]]
: "${bucket_id:?MAST_HF_BUCKET_ID is required}"
: "${artifact_prefix:?MAST_ARTIFACT_PREFIX is required}"
: "${query_hash:?MAST_QUERY_SOURCE_SHA256 is required}"
: "${index_hash:?MAST_INDEX_INPUTS_SHA256 is required}"
: "${bundle_uri:?MAST_RETRIEVAL_BUNDLE_URI is required}"
: "${bm25_uri:?MAST_BM25_ARTIFACT_URI is required}"
: "${bm25_artifact_id:?MAST_BM25_ARTIFACT_ID is required}"
: "${HF_TOKEN:?HF_TOKEN is required}"
: "${OPENROUTER_API_KEY:?OPENROUTER_API_KEY is required}"
[[ ${HF_CLI_MODE:-} == direct ]]
command -v hf >/dev/null
command -v sha256sum >/dev/null

[[ ! -e "$run_dir" ]]
mkdir -p "$run_dir" "$query_dir" "$metadata_dir" "$bundle_dir"
export PYTHONPATH="$repo_root/src:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
if [[ -x "$repo_root/.venv/bin/python" ]]; then
  py="$repo_root/.venv/bin/python"
else
  py="$(command -v python3)"
fi

# The immutable image must already contain a working passage-BM25 engine.
# Never repair a released image by installing packages on a paid worker.
"$py" - <<'BM25_SMOKE'
import bm25s

from mast_retrieval.lexical import BM25Index
from mast_retrieval.types import Passage

assert bm25s.__version__ == "0.3.11"
passage = Passage("smoke-p1", "smoke-d1", 0, 0, 10, "alpha beta", "0" * 64)
result = BM25Index((passage,)).search("alpha", 1)
assert len(result) == 1
assert result[0].passage.passage_id == passage.passage_id
print("thin controller BM25 runtime smoke passed")
BM25_SMOKE

hf buckets cp "$input_uri/queries.jsonl" "$query_path" --quiet
hf buckets cp "$input_uri/index-inputs.json" "$index_inputs_path" --quiet
printf '%s  %s\n' "$query_hash" "$query_path" | sha256sum -c -
printf '%s  %s\n' "$index_hash" "$index_inputs_path" | sha256sum -c -

cache_key="$(printf '%s\0%s\0%s' "$index_hash" "$bundle_uri" "$bm25_artifact_id" | sha256sum | cut -d' ' -f1)"
cache_dir="$cache_namespace/$cache_key"
cache_bundle_dir="$cache_dir/bundle"
cache_bm25_dir="$cache_dir/bm25"
cache_index_inputs="$cache_dir/index-inputs.json"
cache_ready="$cache_dir/READY"
runtime_index_inputs="$index_inputs_path"
runtime_bm25_dir="$bm25_dir"
cache_enabled=false
if mkdir -p "$cache_namespace" 2>/dev/null; then
  cache_enabled=true
fi

cache_hit=false
if [[ "$cache_enabled" == true && -f "$cache_ready" && ! -L "$cache_ready" ]]; then
  if "$py" - "$cache_dir" "$cache_index_inputs" "$cache_key" "$index_hash" "$bundle_uri" "$bm25_artifact_id" <<'CACHE_VALIDATE'
from pathlib import Path
import sys

from mast_retrieval.bm25_artifact import read_bm25_manifest
from mast_retrieval.embedding import read_embedding_manifest
from mast_retrieval.full_index import load_shard_index_inputs
from mast_retrieval.research.bundle import read_retrieval_bundle_manifest

cache_dir, index_path, cache_key, index_hash, bundle_uri, bm25_id = sys.argv[1:]
root = Path(cache_dir)
ready = (root / "READY").read_text(encoding="utf-8").splitlines()
if ready != [cache_key, index_hash, bundle_uri, bm25_id]:
    raise ValueError("cached retrieval READY identity mismatch")
bundle_root = root / "bundle"
bm25_root = root / "bm25"
manifest = read_retrieval_bundle_manifest(bundle_root / "bundle-manifest.json")
if manifest.index_inputs_sha256 != index_hash:
    raise ValueError("cached retrieval bundle identity mismatch")
for shard in manifest.shards:
    archive = bundle_root / shard.archive
    if not archive.is_file() or archive.stat().st_size != shard.size:
        raise ValueError("cached retrieval bundle archive mismatch")
restored_root = (bundle_root / "restored").resolve()
declared = {}
for shard in manifest.shards:
    for member in shard.members:
        target = restored_root / member.path
        if (
            not target.is_file()
            or target.is_symlink()
            or target.stat().st_size != member.size
        ):
            raise ValueError("cached restored bundle member mismatch")
        declared[member.path] = target
inputs = load_shard_index_inputs(Path(index_path))
for item in inputs:
    passage_key = f"shard-{item.shard}/passages/{item.passage_path.name}"
    embedding_key = (
        f"shard-{item.shard}/embeddings/{item.embedding_manifest_path.name}"
    )
    if (
        passage_key not in declared
        or item.passage_path.resolve() != declared[passage_key]
        or embedding_key not in declared
        or item.embedding_manifest_path.resolve() != declared[embedding_key]
    ):
        raise ValueError("cached retrieval index path is outside the bundle")
    required = [
        item.passage_path,
        item.passage_path.with_suffix(".manifest.json"),
        item.embedding_manifest_path,
    ]
    embedding = read_embedding_manifest(item.embedding_manifest_path)
    required.extend(
        item.embedding_manifest_path.parent / batch.path
        for batch in embedding.batches
    )
    for path in required:
        key = path.resolve().relative_to(restored_root).as_posix()
        if key not in declared or path.resolve() != declared[key]:
            raise ValueError("cached retrieval member is unavailable")
bm25 = read_bm25_manifest(bm25_root / "manifest.json")
if bm25.artifact_id != bm25_id:
    raise ValueError("cached BM25 identity mismatch")
for member in bm25.members:
    path = bm25_root / member.path
    if (
        not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != member.size
    ):
        raise ValueError("cached BM25 checksum mismatch")
print(f"thin controller retrieval cache validated key={root.name}")
CACHE_VALIDATE
  then
    cache_hit=true
    runtime_index_inputs="$cache_index_inputs"
    runtime_bm25_dir="$cache_bm25_dir"
    printf 'thin controller retrieval cache hit key=%s\n' "$cache_key"
  fi
fi

if [[ "$require_cache_hit" == true && "$cache_hit" != true ]]; then
  printf 'required retrieval cache hit was unavailable key=%s\n' "$cache_key" >&2
  exit 3
fi

if [[ "$cache_hit" != true ]]; then
  rm -rf "$bundle_dir" "$bm25_dir"
  mkdir -p "$bundle_dir" "$bm25_dir"
  hf buckets cp "$bundle_uri/bundle-manifest.json" "$bundle_dir/bundle-manifest.json" --quiet
  "$py" - "$bundle_uri" "$bundle_dir" "$index_hash" <<'BUNDLE_DOWNLOAD'
from pathlib import Path
import subprocess
import sys

from mast_retrieval.research.bundle import read_retrieval_bundle_manifest

uri, destination, expected_index_hash = sys.argv[1:]
root = Path(destination)
manifest = read_retrieval_bundle_manifest(root / "bundle-manifest.json")
if manifest.index_inputs_sha256 != expected_index_hash:
    raise ValueError("retrieval bundle index hash mismatch")
for shard in manifest.shards:
    target = root / shard.archive
    subprocess.run(["hf", "buckets", "cp", f"{uri}/{shard.archive}", str(target), "--quiet"], check=True)
    if target.stat().st_size != shard.size:
        raise ValueError("retrieval bundle archive size mismatch")
BUNDLE_DOWNLOAD
  mast-retrieval research bundle-restore --bundle-dir "$bundle_dir" --index-inputs "$index_inputs_path"
  hf buckets sync "$bm25_uri" "$bm25_dir" --quiet
  "$py" - "$bm25_dir" "$bm25_artifact_id" <<'BM25_VERIFY'
from pathlib import Path
import sys

from mast_retrieval.bm25_artifact import read_bm25_manifest

root, expected_id = sys.argv[1:]
manifest = read_bm25_manifest(Path(root) / "manifest.json")
if manifest.artifact_id != expected_id:
    raise ValueError("BM25 artifact ID mismatch")
print(
    f"BM25 artifact ready id={manifest.artifact_id} "
    f"passages={manifest.passage_count}"
)
BM25_VERIFY
  if [[ "$cache_enabled" == true ]]; then
    rm -rf "$cache_dir"
    mkdir -p "$cache_bundle_dir" "$cache_bm25_dir"
    cp "$bundle_dir/bundle-manifest.json" "$cache_bundle_dir/bundle-manifest.json"
    cp "$bundle_dir"/shard-*.tar "$cache_bundle_dir/"
    cp -a "$bm25_dir"/. "$cache_bm25_dir/"
    "$py" - "$index_inputs_path" "$cache_index_inputs" "$cache_bundle_dir/restored" <<'CACHE_PUBLISH'
import json
import shutil
import sys
from pathlib import Path

source, destination, restored_root = map(Path, sys.argv[1:])
payload = json.loads(source.read_text(encoding="utf-8"))
for row in payload["shards"]:
    shard = str(row["shard"])
    passage = Path(row["passage_path"])
    embedding = Path(row["embedding_manifest_path"])
    passage_target = restored_root / f"shard-{shard}" / "passages"
    embedding_target = restored_root / f"shard-{shard}" / "embeddings"
    shutil.copytree(passage.parent, passage_target, dirs_exist_ok=True)
    shutil.copytree(embedding.parent, embedding_target, dirs_exist_ok=True)
    row["passage_path"] = str(passage_target / passage.name)
    row["embedding_manifest_path"] = str(embedding_target / embedding.name)
destination.write_text(
    json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n",
    encoding="utf-8",
)
CACHE_PUBLISH
    if "$py" - "$cache_dir" "$cache_index_inputs" "$index_hash" "$bm25_artifact_id" <<'CACHE_READY'
from pathlib import Path
import hashlib
import sys

from mast_retrieval.bm25_artifact import read_bm25_manifest
from mast_retrieval.full_index import build_full_index_manifest, load_shard_index_inputs
from mast_retrieval.research.bundle import read_retrieval_bundle_manifest

root, index_path, index_hash, bm25_id = sys.argv[1:]
root = Path(root)

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

bundle = read_retrieval_bundle_manifest(root / "bundle/bundle-manifest.json")
if bundle.index_inputs_sha256 != index_hash:
    raise ValueError("cache bundle hash mismatch")
inputs = load_shard_index_inputs(Path(index_path))
build_full_index_manifest(inputs)
bm25 = read_bm25_manifest(root / "bm25/manifest.json")
if bm25.artifact_id != bm25_id:
    raise ValueError("cache BM25 identity mismatch")
for member in bm25.members:
    path = root / "bm25" / member.path
    if not path.is_file() or path.stat().st_size != member.size:
        raise ValueError("cache BM25 member mismatch")
    if sha256_file(path) != member.sha256:
        raise ValueError("cache BM25 checksum mismatch")
print("thin controller retrieval cache ready")
CACHE_READY
    then
      printf '%s\n%s\n%s\n%s\n' "$cache_key" "$index_hash" "$bundle_uri" "$bm25_artifact_id" > "$cache_ready"
      runtime_index_inputs="$cache_index_inputs"
      runtime_bm25_dir="$cache_bm25_dir"
      printf 'thin controller retrieval cache published key=%s\n' "$cache_key"
    else
      rm -rf "$cache_dir"
    fi
  fi
fi

bm25_dir="$runtime_bm25_dir"
"$py" scripts/run_thin_controller_canary.py \
  --run-id "$run_id" \
  --queries "$query_path" \
  --index-inputs "$runtime_index_inputs" \
  --bm25-dir "$bm25_dir" \
  --run-dir "$run_dir" \
  --qids "${qids[@]}" \
  --max-cost-usd "$max_cost_usd"

(cd "$run_dir" && sha256sum -c SHA256SUMS >/dev/null)
hf buckets sync "$run_dir" "$output_uri" --quiet
rm -rf "$verify_dir"
mkdir -p "$verify_dir"
hf buckets sync "$output_uri" "$verify_dir" --quiet
(cd "$verify_dir" && sha256sum -c SHA256SUMS >/dev/null)
printf 'MAST_THIN_CONTROLLER_CANARY artifact=%s\n' "$output_uri"
