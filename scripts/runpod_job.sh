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
mkdir -p "${RUN_ARTIFACT_DIR}"
if [[ ! -d "${RUN_ARTIFACT_DIR}" || ! -w "${RUN_ARTIFACT_DIR}" ]]; then
    printf 'run artifact directory is not writable: %s\n' "${RUN_ARTIFACT_DIR}" >&2
    exit 64
fi

# The ERR/INT/TERM trap leaves a durable marker before propagating failure.
trap 'status=$?; touch "${RUN_ARTIFACT_DIR}/FAILED_OR_INTERRUPTED"; exit "${status}"' ERR INT TERM

if [[ "${PILOT_STAGE}" == "fixture" ]]; then
    uv run mast-retrieval run-stage \
        --config "${PILOT_CONFIG}" \
        --stage "${PILOT_STAGE}" \
        --run-id "${PILOT_RUN_ID}"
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
        --model-revision "${PILOT_MODEL_REVISION}" \
        --tokenizer-revision "${PILOT_TOKENIZER_REVISION}" \
        --container-digest "${PILOT_CONTAINER_DIGEST}"
fi

manifest_path="${RUN_ARTIFACT_DIR}/run-manifest.json"
if [[ ! -s "${manifest_path}" ]]; then
    printf 'run-stage did not produce the expected manifest: %s\n' "${manifest_path}" >&2
    exit 1
fi
sha256sum "${RUN_ARTIFACT_DIR}/run-manifest.json" > "${RUN_ARTIFACT_DIR}/VERIFIED.sha256"
