#!/usr/bin/env bash
set -euo pipefail
# Never print environment values: the template contains credentials.
printf '{"event":"entrypoint_started"}\n' >&2
trap 'printf "{\"event\":\"entrypoint_failed\",\"exit_code\":%s}\n" "$?" >&2' ERR

: "${MAST_SERVING_CONFIG:?MAST_SERVING_CONFIG is required}"
: "${MAST_SERVING_RELEASE_DIR:?MAST_SERVING_RELEASE_DIR is required}"
: "${MAST_CURSOR_SECRET:?MAST_CURSOR_SECRET is required}"
: "${PORT:?PORT is required}"
: "${PORT_HEALTH:?PORT_HEALTH is required}"

if [[ "${PORT_HEALTH}" != "${PORT}" ]]; then
    echo "PORT_HEALTH must equal PORT" >&2
    exit 64
fi

if [[ "${HEALTH_CHECK_PATH:-/ping}" != "/ping" ]]; then
    echo "HEALTH_CHECK_PATH must be /ping" >&2
    exit 64
fi

printf '{"event":"http_server_starting"}\n' >&2
exec uvicorn mast_retrieval.serving.app:create_app_from_env \
    --factory \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --workers 1 \
    --no-access-log
