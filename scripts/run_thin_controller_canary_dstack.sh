#!/usr/bin/env bash
set -euo pipefail

run_id="${MAST_RESEARCH_RUN_ID:-mast-thin-controller-canary-v6}"
input_id="${MAST_RESEARCH_INPUT_ID:-mast-luna-native-baseline-input-v1}"
bucket_id="${MAST_HF_BUCKET_ID:-}"
artifact_prefix="${MAST_ARTIFACT_PREFIX:-}"
query_hash="${MAST_QUERY_SOURCE_SHA256:-}"
index_hash="${MAST_INDEX_INPUTS_SHA256:-}"
bundle_uri="${MAST_RETRIEVAL_BUNDLE_URI:-}"
qids_csv="${MAST_CANARY_QIDS:-ar-684,ml-798,ru-10}"
max_cost_usd="${MAST_CANARY_MAX_COST_USD:-6.0}"

[[ "$run_id" == mast-thin-controller-canary-v6 ]]
[[ "$qids_csv" == ar-684,ml-798,ru-10 ]]
[[ "$max_cost_usd" == 6.0 ]]
[[ "${MAST_TEAM_WORKER_MODE:-serial}" == serial ]]
[[ "${MAST_TEAM_PARALLEL_WORKERS:-false}" == false ]]

repo_root="${MAST_REPO_ROOT:-$PWD}"
metadata_dir="artifacts/private/research-input/$run_id"
query_dir="decrypted-queries/$run_id"
run_dir="artifacts/private/runs/$run_id"
bundle_dir="/tmp/$run_id-retrieval-bundle"
verify_dir="/tmp/$run_id-verify"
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
    --qids ar-684 ml-798 ru-10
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

# The pinned image predates the new passage-BM25 dependency. Install the tiny,
# lock-pinned wheel without resolving or changing any other runtime package.
if ! "$py" -c 'import bm25s; assert bm25s.__version__ == "0.3.11"' 2>/dev/null; then
  "$py" -m pip install --disable-pip-version-check --no-deps 'bm25s==0.3.11'
fi
"$py" -c 'import bm25s; assert bm25s.__version__ == "0.3.11"'

hf buckets cp "$input_uri/queries.jsonl" "$query_path" --quiet
hf buckets cp "$input_uri/index-inputs.json" "$index_inputs_path" --quiet
printf '%s  %s\n' "$query_hash" "$query_path" | sha256sum -c -
printf '%s  %s\n' "$index_hash" "$index_inputs_path" | sha256sum -c -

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

"$py" scripts/run_thin_controller_canary.py \
  --queries "$query_path" \
  --index-inputs "$index_inputs_path" \
  --run-dir "$run_dir" \
  --qids ar-684 ml-798 ru-10 \
  --max-cost-usd "$max_cost_usd"

(cd "$run_dir" && sha256sum -c SHA256SUMS >/dev/null)
hf buckets sync "$run_dir" "$output_uri" --quiet
rm -rf "$verify_dir"
mkdir -p "$verify_dir"
hf buckets sync "$output_uri" "$verify_dir" --quiet
(cd "$verify_dir" && sha256sum -c SHA256SUMS >/dev/null)
printf 'MAST_THIN_CONTROLLER_CANARY artifact=%s\n' "$output_uri"
