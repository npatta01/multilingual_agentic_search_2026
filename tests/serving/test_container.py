"""Static contract checks for the RunPod load-balanced worker image."""

from __future__ import annotations

import re
from pathlib import Path

from mast_retrieval.serving.config import load_serving_config

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "serverless" / "browsecomp-plus.toml"
DOCKERFILE = ROOT / "containers" / "Dockerfile.serverless"
ENTRYPOINT = ROOT / "scripts" / "runpod_serverless.sh"
RUNBOOK = ROOT / "docs" / "runbooks" / "runpod-serverless-retrieval.md"


def _read(path: Path) -> str:
    assert path.is_file(), f"required serverless asset is missing: {path}"
    return path.read_text(encoding="utf-8")


def test_browsecomp_serverless_defaults_are_pinned() -> None:
    config = load_serving_config(CONFIG)

    assert config.corpus_id == "mast-benchmark/100k-corpus-2026"
    assert config.release_dir == Path(
        "/runpod-volume/releases/browsecomp-plus-v1"
    )
    assert config.retrievers["semantic_primary"].kind == "semantic"
    assert config.retrievers["lexical_primary"].kind == "lexical"

    interactive = config.profiles["interactive"]
    assert interactive.candidate_documents == {
        "semantic_primary": 64,
        "lexical_primary": 64,
    }
    assert interactive.passages_per_candidate_document == 2
    assert interactive.candidate_passages_for_ranking == 32
    assert interactive.result_documents == 8
    assert interactive.result_passages_per_document == 1
    assert interactive.fusion == "rrf"

    baseline = config.profiles["dense_baseline"]
    assert baseline.candidate_documents == {"semantic_primary": 500}
    assert baseline.passages_per_candidate_document == 8
    assert baseline.candidate_passages_for_ranking == 500
    assert baseline.result_documents == 8
    assert baseline.result_passages_per_document == 1
    assert baseline.fusion == "none"

    assert config.limits.default_read_tokens == 4096
    assert config.limits.max_read_tokens == 8192
    assert config.limits.max_request_bytes == 16384
    assert config.limits.max_reranker_tokens == 1_200_000
    assert config.deployment.workers_min == 0
    assert config.deployment.workers_max == 8
    assert config.deployment.max_http_concurrency == 2
    assert config.deployment.gpu_execution_slots == 1
    assert config.deployment.scaler == "request_count"
    assert config.deployment.scaler_target == 1
    assert config.deployment.idle_timeout_seconds == 180
    assert config.deployment.flashboot is True


def test_serverless_image_uses_pinned_runpod_base_without_build_cache() -> None:
    dockerfile = _read(DOCKERFILE)
    from_line = next(
        line for line in dockerfile.splitlines() if line.startswith("FROM ")
    )

    assert re.search(r"@sha256:[0-9a-f]{64}", from_line)
    assert "docker.io/runpod/pytorch@sha256:" in from_line
    assert "COPY pyproject.toml uv.lock" in dockerfile
    assert dockerfile.index("COPY pyproject.toml uv.lock") < dockerfile.index(
        "COPY src"
    )
    assert "--system-site-packages" in dockerfile
    assert dockerfile.count("uv sync --frozen --no-dev") == 1
    assert "rm -rf /tmp/uv-cache" in dockerfile
    assert "import fastapi, torch, transformers, uvicorn" in dockerfile
    assert "COPY configs/serverless ./configs/serverless" in dockerfile
    assert "COPY configs/models.toml ./configs/models.toml" in dockerfile
    assert re.search(r"^USER\s+(?!root\b)\S+", dockerfile, re.MULTILINE)
    assert (
        'ENTRYPOINT ["/opt/mast-retrieval/scripts/runpod_serverless.sh"]'
        in dockerfile
    )


def test_entrypoint_runs_one_uvicorn_worker_on_runpod_port() -> None:
    entrypoint = _read(ENTRYPOINT)

    for name in (
        "MAST_SERVING_CONFIG",
        "MAST_SERVING_RELEASE_DIR",
        "MAST_CURSOR_SECRET",
        "PORT",
        "PORT_HEALTH",
    ):
        assert f"${{{name}" in entrypoint
    assert '"${PORT_HEALTH}" != "${PORT}"' in entrypoint
    assert entrypoint.count("exec uvicorn ") == 1
    assert "mast_retrieval.serving.app:create_app_from_env" in entrypoint
    assert "--factory" in entrypoint
    assert "--host 0.0.0.0" in entrypoint
    assert '--port "${PORT}"' in entrypoint
    assert "--workers 1" in entrypoint
    assert "--no-access-log" in entrypoint


def test_serverless_assets_are_in_the_build_context() -> None:
    dockerignore = _read(ROOT / ".dockerignore")

    assert "!containers/Dockerfile.serverless" in dockerignore
    assert "!configs/serverless/" in dockerignore
    assert "!configs/serverless/**" in dockerignore
    assert "!scripts/runpod_serverless.sh" in dockerignore


def test_runbook_keeps_future_remote_actions_behind_authorization_gate() -> None:
    runbook = _read(RUNBOOK)

    for required in (
        "workers_min = 0",
        "workers_max = 8",
        "idle_timeout_seconds = 180",
        "HEALTH_CHECK_PATH=/ping",
        "/runpod-volume",
        "Authorization: Bearer",
        "POST /search",
        "POST /read",
        "one deployment per corpus",
    ):
        assert required in runbook
    assert "explicit user" in runbook
    assert "image push" in runbook
    assert "volume upload" in runbook
    assert "endpoint creation" in runbook
    assert "## Live canary" in runbook
    assert "0qwhxnc618yehd" in runbook
