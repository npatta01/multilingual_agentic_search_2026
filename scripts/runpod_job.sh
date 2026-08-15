#!/usr/bin/env bash
set -euo pipefail

required_environment=(PILOT_CONFIG PILOT_STAGE PILOT_RUN_ID RUN_ARTIFACT_DIR)
for variable_name in "${required_environment[@]}"; do
    if [[ -z "${!variable_name:-}" ]]; then
        printf 'missing required environment variable: %s\n' "${variable_name}" >&2
        exit 64
    fi
done

case "${PILOT_STAGE}" in
    fixture|performance_sample|shard_screen|full_dev|final_holdout) ;;
    *)
        printf 'unsupported pilot stage: %s\n' "${PILOT_STAGE}" >&2
        exit 64
        ;;
esac

if [[ ! -f "${PILOT_CONFIG}" || ! -r "${PILOT_CONFIG}" ]]; then
    printf 'pilot config is not a readable file: %s\n' "${PILOT_CONFIG}" >&2
    exit 64
fi
if [[ ! "${PILOT_RUN_ID}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ ]]; then
    printf 'pilot run ID must be a path-safe identifier\n' >&2
    exit 64
fi
if [[ "${RUN_ARTIFACT_DIR}" != /* ]]; then
    printf 'RUN_ARTIFACT_DIR must be an absolute path\n' >&2
    exit 64
fi

path_has_symlink_component() {
    local candidate="$1"
    while [[ "${candidate}" != "/" ]]; do
        if [[ -L "${candidate}" ]]; then
            return 0
        fi
        candidate="$(dirname -- "${candidate}")"
    done
    return 1
}

if path_has_symlink_component "${RUN_ARTIFACT_DIR}"; then
    printf 'RUN_ARTIFACT_DIR contains a symlink component\n' >&2
    exit 64
fi

expected_artifact_dir="$({
    uv run --no-dev --no-sync python - "${PILOT_CONFIG}" "${PILOT_RUN_ID}" <<'PY'
from pathlib import Path
import sys

from mast_retrieval.config import load_config
from mast_retrieval.data import secure_artifact_root

config_path = Path(sys.argv[1])
run_id = sys.argv[2]
loaded = load_config(config_path)
print((secure_artifact_root(loaded) / "runs" / run_id).resolve(strict=False))
PY
} || {
    printf 'could not resolve the configured private artifact directory\n' >&2
    exit 64
})"
if [[ "${RUN_ARTIFACT_DIR}" != "${expected_artifact_dir}" ]]; then
    printf 'RUN_ARTIFACT_DIR must equal the configured private root/runs/run-id\n' >&2
    exit 64
fi

if [[ -e "${RUN_ARTIFACT_DIR}" || -L "${RUN_ARTIFACT_DIR}" ]]; then
    if [[ -e "${RUN_ARTIFACT_DIR}/FAILED_OR_INTERRUPTED" ]]; then
        printf 'stale FAILED_OR_INTERRUPTED marker exists; use a fresh run ID\n' >&2
    else
        printf 'run artifact directory already exists; use a fresh run ID\n' >&2
    fi
    exit 73
fi
mkdir -p "$(dirname -- "${RUN_ARTIFACT_DIR}")"
if ! mkdir "${RUN_ARTIFACT_DIR}"; then
    printf 'could not exclusively create run artifact directory: %s\n' \
        "${RUN_ARTIFACT_DIR}" >&2
    exit 64
fi
if [[ ! -w "${RUN_ARTIFACT_DIR}" ]]; then
    printf 'run artifact directory is not writable: %s\n' "${RUN_ARTIFACT_DIR}" >&2
    exit 64
fi

# The ERR/INT/TERM trap leaves a durable marker before propagating failure.
trap 'status=$?; touch "${RUN_ARTIFACT_DIR}/FAILED_OR_INTERRUPTED"; exit "${status}"' ERR INT TERM

if [[ "${PILOT_STAGE}" == "fixture" ]]; then
    uv run mast-retrieval run-stage \
        --config "${PILOT_CONFIG}" \
        --stage "${PILOT_STAGE}" \
        --run-id "${PILOT_RUN_ID}" \
        --artifact-dir "${RUN_ARTIFACT_DIR}"
else
    for variable_name in PILOT_MODEL_REVISION PILOT_TOKENIZER_REVISION PILOT_CONTAINER_DIGEST; do
        if [[ -z "${!variable_name:-}" ]]; then
            printf '%s is required for non-fixture stages\n' "${variable_name}" >&2
            false
        fi
    done
    uv run mast-retrieval run-stage \
        --config "${PILOT_CONFIG}" \
        --stage "${PILOT_STAGE}" \
        --run-id "${PILOT_RUN_ID}" \
        --artifact-dir "${RUN_ARTIFACT_DIR}" \
        --model-revision "${PILOT_MODEL_REVISION}" \
        --tokenizer-revision "${PILOT_TOKENIZER_REVISION}" \
        --container-digest "${PILOT_CONTAINER_DIGEST}"
fi

manifest_path="${RUN_ARTIFACT_DIR}/run-manifest.json"
if [[ ! -s "${manifest_path}" ]]; then
    printf 'run-stage did not produce the expected manifest: %s\n' "${manifest_path}" >&2
    exit 1
fi
if [[ -e "${RUN_ARTIFACT_DIR}/FAILED_OR_INTERRUPTED" ]]; then
    printf 'failed/interrupted marker exists after stage; refusing success\n' >&2
    exit 1
fi
sha256sum "${RUN_ARTIFACT_DIR}/run-manifest.json" > "${RUN_ARTIFACT_DIR}/VERIFIED.sha256"
