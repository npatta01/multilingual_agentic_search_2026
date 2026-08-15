"""Static and executable checks for the reproducible GPU batch contract."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "containers" / "Dockerfile.gpu"
JOB = ROOT / "scripts" / "runpod_job.sh"


def _read(path: Path) -> str:
    assert path.is_file(), f"required container asset is missing: {path}"
    return path.read_text(encoding="utf-8")


def test_gpu_image_is_pinned_non_root_and_lockfile_first() -> None:
    dockerfile = _read(DOCKERFILE)
    from_line = next(
        line for line in dockerfile.splitlines() if line.startswith("FROM ")
    )
    assert re.search(r"@sha256:[0-9a-f]{64}", from_line)
    assert re.search(r"^USER\s+(?!root\b)\S+", dockerfile, re.MULTILINE)
    assert "uv sync --frozen --no-dev" in dockerfile
    assert "COPY pyproject.toml uv.lock" in dockerfile
    assert dockerfile.index("COPY pyproject.toml uv.lock") < dockerfile.index(
        "COPY src"
    )
    assert "EXPOSE " not in dockerfile


def test_batch_job_requires_explicit_inputs_and_verifies_manifest() -> None:
    job = _read(JOB)
    assert "set -euo pipefail" in job
    assert 'FAILED_OR_INTERRUPTED' in job
    assert re.search(r"trap .+ ERR INT TERM", job)
    for name in ("PILOT_CONFIG", "PILOT_STAGE", "PILOT_RUN_ID", "RUN_ARTIFACT_DIR"):
        assert f'${{{name}}}' in job
    assert "--config \"${PILOT_CONFIG}\"" in job
    assert "--stage \"${PILOT_STAGE}\"" in job
    assert "--run-id \"${PILOT_RUN_ID}\"" in job
    assert "sha256sum \"${RUN_ARTIFACT_DIR}/run-manifest.json\"" in job
    assert "VERIFIED.sha256" in job
    assert "nc " not in job
    assert "socat " not in job
    assert "uvicorn" not in job


def test_batch_job_does_not_start_a_listener() -> None:
    dockerfile = _read(DOCKERFILE).lower()
    job = _read(JOB).lower()
    for content in (dockerfile, job):
        assert "--listen" not in content
        assert "--host 0.0.0.0" not in content
        assert "http.server" not in content


def test_batch_job_marks_a_failed_non_fixture_launch(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "run"
    environment = os.environ.copy()
    environment.update(
        {
            "PILOT_CONFIG": str(ROOT / "configs" / "pilot.toml"),
            "PILOT_STAGE": "performance_sample",
            "PILOT_RUN_ID": "contract-failure",
            "RUN_ARTIFACT_DIR": str(artifact_dir),
        }
    )
    result = subprocess.run(
        [str(JOB)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert (artifact_dir / "FAILED_OR_INTERRUPTED").is_file()
