#!/usr/bin/env bash
set -euo pipefail

run_id="${MAST_RESEARCH_RUN_ID:-mast-multilingual-team-canary-v1}"
input_id="${MAST_RESEARCH_INPUT_ID:-mast-luna-native-baseline-input-v1}"
bucket_id="${MAST_HF_BUCKET_ID:-}"
artifact_prefix="${MAST_ARTIFACT_PREFIX:-}"
query_hash="${MAST_QUERY_SOURCE_SHA256:-}"
index_hash="${MAST_INDEX_INPUTS_SHA256:-}"
bundle_uri="${MAST_RETRIEVAL_BUNDLE_URI:-}"
qids_csv="${MAST_CANARY_QIDS-de-58,hi-354}"
max_cost_usd="${MAST_CANARY_MAX_COST_USD:-1.0}"

IFS=',' read -r -a qids <<< "$qids_csv"
[[ -n $qids_csv && $qids_csv != ,* && $qids_csv != *, && $qids_csv != *,,* ]]
[[ ${#qids[@]} -ge 1 && ${#qids[@]} -le 4 ]]
declare -A seen_qids=()
for qid in "${qids[@]}"; do
  [[ $qid =~ ^(ar|bn|cy|de|es|fi|fr|gu|hi|kn|ml|or|pa|ru|sw|ta|te|th|ur|zh)-[0-9]+$ ]]
  [[ -z ${seen_qids[$qid]+x} ]]
  seen_qids["$qid"]=1
done

if [[ ! $run_id =~ ^mast-multilingual-team-canary-v[0-9]+$ ]]; then
  printf 'run ID is outside the canary namespace\n' >&2
  exit 2
fi
if [[ ${MAST_RESEARCH_ARM:-dense_first} != dense_first ]]; then
  printf 'initial canary arm must be dense_first\n' >&2
  exit 2
fi
if [[ ${MAST_TEAM_WORKER_MODE:-serial} != serial || ${MAST_TEAM_PARALLEL_WORKERS:-false} != false ]]; then
  printf 'initial canary workers must be serial\n' >&2
  exit 2
fi

metadata_dir="artifacts/private/research-input/$run_id"
query_dir="decrypted-queries/$run_id"
run_dir="artifacts/private/runs/$run_id"
bundle_dir="/tmp/$run_id-retrieval-bundle"
verify_dir="/tmp/$run_id-verify"
repo_root="${MAST_REPO_ROOT:-$PWD}"
bucket_root="hf://buckets/$bucket_id/$artifact_prefix"
input_uri="$bucket_root/experiments/$input_id/input"
output_uri="$bucket_root/experiments/$run_id/output"
query_path="$query_dir/queries.jsonl"
index_inputs_path="$metadata_dir/index-inputs.json"

runner_args=(
  --queries "$query_path"
  --index-inputs "$index_inputs_path"
  --run-dir "$run_dir"
  --qids "${qids[@]}"
  --max-cost-usd "$max_cost_usd"
)

export PYTHONPATH="$repo_root/src:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
[[ -d "$repo_root/src" ]]
[[ ":$PYTHONPATH:" == *":$repo_root/src:"* ]]
[[ ":$PYTHONPATH:" == *":$repo_root:"* ]]
if [[ -x "$repo_root/.venv/bin/python" ]]; then
  py="$repo_root/.venv/bin/python"
else
  py="$(command -v python3)"
fi
case "$py" in /*) ;; *) printf 'python3 path is not absolute\n' >&2; exit 127;; esac

if [[ ${1:-} == --preflight ]]; then
  [[ $# -eq 1 ]]
  "$py" scripts/run_multilingual_team_canary.py \
    --preflight --qids "${qids[@]}" --max-cost-usd "$max_cost_usd"
  printf 'multilingual team canary preflight passed run_id=%s qids=%s arm=dense_first workers=serial provider_cost_usd<=%s max_duration=60m\n' \
    "$run_id" "$qids_csv" "$max_cost_usd"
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

[[ ! -e "$run_dir" ]]
[[ ! -e "$query_dir" ]]
[[ ! -e "$metadata_dir" ]]
mkdir -p "$run_dir" "$query_dir" "$metadata_dir" "$bundle_dir"

set +e
(
  set -euo pipefail
  source_manifest="$run_dir/source-manifest.sha256"
  (
    cd "$repo_root"
    find src -type f -not -path '*/__pycache__/*' -not -name '*.pyc' \
      -print0 | sort -z | xargs -0 sha256sum
    sha256sum \
      scripts/__init__.py \
      scripts/run_budgeted_subresearcher_trial.py \
      scripts/run_fixed500_english_regression.py \
      scripts/run_multilingual_team_canary.py \
      scripts/run_multilingual_team_canary_dstack.sh \
      configs/models.toml \
      configs/research/luna-baseline-canary.toml \
      pyproject.toml \
      uv.lock \
      README.md
  ) >"$source_manifest"

  command -v nvidia-smi >/dev/null
  {
    printf 'schema=mast-multilingual-team-canary-runtime-v1\n'
    printf 'pythonpath=%s\n' "$PYTHONPATH"
    "$py" - <<'PY'
import json
import sys

import torch
import transformers

assert sys.version_info[:2] == (3, 12), sys.version
assert torch.__version__ == "2.10.0+cu128", torch.__version__
assert torch.version.cuda == "12.8", torch.version.cuda
assert transformers.__version__ == "5.15.1", transformers.__version__
assert torch.cuda.is_available()

device = torch.device("cuda")
probe = torch.ones((4,), device=device)
result = probe.mul(2).add(1)
torch.cuda.synchronize(device)
assert bool(torch.all(result == 3).item())

for index in range(torch.cuda.device_count()):
    properties = torch.cuda.get_device_properties(index)
    print(json.dumps({
        "index": index,
        "name": properties.name,
        "compute_capability": f"{properties.major}.{properties.minor}",
        "total_memory_bytes": properties.total_memory,
    }, sort_keys=True))
PY
    nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total \
      --format=csv,noheader
  } >"$run_dir/runtime-gpu.txt"
  hf auth whoami >/dev/null

  hf buckets cp "$input_uri/queries.jsonl" "$query_path" --quiet
  hf buckets cp "$input_uri/index-inputs.json" "$index_inputs_path" --quiet
  printf '%s  %s\n' "$query_hash" "$query_path" | sha256sum -c -
  printf '%s  %s\n' "$index_hash" "$index_inputs_path" | sha256sum -c -

  # Read the manifest explicitly: a successful empty directory sync must not
  # masquerade as a downloaded retrieval bundle.
  hf buckets cp "$bundle_uri/bundle-manifest.json" \
    "$bundle_dir/bundle-manifest.json" --quiet
  "$py" - "$bundle_uri" "$bundle_dir" "$index_hash" <<'BUNDLE_DOWNLOAD_PY'
from pathlib import Path
import subprocess
import sys

from mast_retrieval.research.bundle import read_retrieval_bundle_manifest

uri, destination, expected_index_hash = sys.argv[1:]
root = Path(destination)
manifest = read_retrieval_bundle_manifest(root / "bundle-manifest.json")
if manifest.index_inputs_sha256 != expected_index_hash:
    raise ValueError("retrieval download manifest does not match pinned index")
for shard in manifest.shards:
    path = root / shard.archive
    subprocess.run(
        ["hf", "buckets", "cp", f"{uri}/{shard.archive}", str(path), "--quiet"],
        check=True,
    )
    if path.stat().st_size != shard.size:
        raise ValueError("retrieval archive download size does not match manifest")
print(f"Downloaded {len(manifest.shards)} manifest-declared retrieval archives")
BUNDLE_DOWNLOAD_PY
  mast-retrieval research bundle-restore \
    --bundle-dir "$bundle_dir" \
    --index-inputs "$index_inputs_path"

  "$py" scripts/run_multilingual_team_canary.py "${runner_args[@]}"
) >"$run_dir/workload.log" 2>&1
workload_rc=$?
set -e

printf 'workload_rc=%s\n' "$workload_rc" >"$run_dir/status.txt"
(
  cd "$run_dir"
  find . -type f ! -name SHA256SUMS -print0 \
    | sort -z \
    | xargs -0 sha256sum > SHA256SUMS
  sha256sum -c SHA256SUMS >/dev/null
)

sync_rc=0
hf buckets sync "$run_dir" "$output_uri" --quiet || sync_rc=$?
verification_rc=0
if (( sync_rc == 0 )); then
  mkdir -p "$verify_dir"
  hf buckets sync "$output_uri" "$verify_dir" --quiet || verification_rc=$?
  if (( verification_rc == 0 )); then
    (cd "$verify_dir" && sha256sum -c SHA256SUMS >/dev/null) \
      || verification_rc=$?
  fi
fi

printf 'MAST_MULTILINGUAL_TEAM_CANARY workload_rc=%s sync_rc=%s verification_rc=%s artifact=%s\n' \
  "$workload_rc" "$sync_rc" "$verification_rc" "$output_uri"
(( workload_rc == 0 )) || exit "$workload_rc"
(( sync_rc == 0 )) || exit "$sync_rc"
(( verification_rc == 0 )) || exit "$verification_rc"
