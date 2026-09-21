"""Static and executable checks for the reproducible GPU batch contract."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "containers" / "Dockerfile.gpu"
JOB = ROOT / "scripts" / "runpod_job.sh"
RUNBOOK = ROOT / "docs" / "runbooks" / "runpod-retrieval.md"
REPORT = (
    ROOT
    / ".superpowers"
    / "sdd"
    / "2026-08-15-mast-retrieval-pilot"
    / "task-10-report.md"
)
PORTABLE_CANARIES = (
    (
        ROOT / "configs" / "dstack" / "mast-portable-ghcr-hf-runpod-v1.dstack.yml",
        "runpod",
    ),
    (
        ROOT / "configs" / "dstack" / "mast-portable-ghcr-hf-vastai-v1.dstack.yml",
        "vastai",
    ),
)


def test_dstack_artifact_stores_declare_complete_cache_identity() -> None:
    """Catch paid launchers whose cache settings silently drift or default."""

    required = {
        "MAST_HF_BUCKET_ID",
        "MAST_HF_BUCKET_VISIBILITY",
        "MAST_ARTIFACT_PREFIX",
        "MAST_CACHE_NAMESPACE",
    }
    for config_path in sorted((ROOT / "configs" / "dstack").glob("*.yml")):
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        environment = config.get("env") or {}
        if "MAST_HF_BUCKET_ID" not in environment:
            continue
        missing = required - set(environment)
        assert not missing, f"{config_path}: missing {sorted(missing)}"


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


def test_gpu_image_contains_the_agentic_experiment_runner() -> None:
    dockerfile = _read(DOCKERFILE)
    dockerignore = _read(ROOT / ".dockerignore")

    assert "COPY scripts ./scripts" in dockerfile
    assert "!scripts/**" in dockerignore


def test_gpu_image_keeps_torch_visible_to_the_project_interpreter() -> None:
    """Catch a managed venv hiding accelerator Torch from the application."""

    dockerfile = _read(DOCKERFILE)
    project = _read(ROOT / "pyproject.toml")

    assert "uv python install" not in dockerfile
    assert "--system-site-packages" in dockerfile
    assert "--no-managed-python" in dockerfile
    assert "--no-python-downloads" in dockerfile
    assert '"transformers==5.15.1"' in project
    assert "import sys, torch, transformers" in dockerfile


def test_gpu_image_builds_and_queries_bm25_from_the_locked_dependency() -> None:
    dockerfile = _read(DOCKERFILE)
    project = _read(ROOT / "pyproject.toml")
    lockfile = _read(ROOT / "uv.lock")

    assert '"bm25s==0.3.11"' in project
    assert 'name = "bm25s"' in lockfile
    assert "import bm25s" in dockerfile
    assert 'bm25s.__version__ == "0.3.11"' in dockerfile
    assert "BM25Index((passage,)).search" in dockerfile
    assert '"bm25_smoke":"passed"' in dockerfile


def test_portable_canaries_use_one_pinned_image_and_private_hf_storage() -> None:
    image_references: set[str] = set()

    for config_path, backend in PORTABLE_CANARIES:
        config = _read(config_path)
        image_reference = next(
            line.removeprefix("image: ")
            for line in config.splitlines()
            if line.startswith("image: ")
        )
        image_references.add(image_reference)

        assert re.fullmatch(
            r"ghcr\.io/npatta01/mast-retrieval-gpu@sha256:[0-9a-f]{64}",
            image_reference,
        )
        assert "password: ${{ secrets.ghcr_read_token }}" in config
        assert "HF_TOKEN: ${{ secrets.hf_token }}" in config
        assert "hf://buckets/Npatta01/mast-2026-artifacts/" in config
        assert "hf buckets sync \"$result_dir\"" in config
        assert "hf buckets sync \"$artifact_uri\" \"$download_dir\"" in config
        assert "sha256sum -c SHA256SUMS" in config
        assert "python -m pip install" not in config
        assert "files:" not in config
        assert "repos:" not in config
        assert f"backends: [{backend}]" in config

    assert len(image_references) == 1


def test_batch_job_requires_explicit_inputs_and_verifies_manifest() -> None:
    job = _read(JOB)
    assert "set -euo pipefail" in job
    assert "FAILED_OR_INTERRUPTED" in job
    assert re.search(r"trap .+ ERR INT TERM", job)
    for name in ("PILOT_CONFIG", "PILOT_STAGE", "PILOT_RUN_ID", "RUN_ARTIFACT_DIR"):
        assert f"${{{name}}}" in job
    assert '--config "${PILOT_CONFIG}"' in job
    assert '--stage "${PILOT_STAGE}"' in job
    assert '--run-id "${PILOT_RUN_ID}"' in job
    assert 'sha256sum "${RUN_ARTIFACT_DIR}/run-manifest.json"' in job
    assert "VERIFIED.sha256" in job
    assert not re.search(r"(?:^|[;&|])\s*nc\s", job, re.MULTILINE)
    assert not re.search(r"(?:^|[;&|])\s*socat\s", job, re.MULTILINE)
    assert "uvicorn" not in job


def test_batch_job_does_not_start_a_listener() -> None:
    dockerfile = _read(DOCKERFILE).lower()
    job = _read(JOB).lower()
    for content in (dockerfile, job):
        assert "--listen" not in content
        assert "--host 0.0.0.0" not in content
        assert "http.server" not in content


def test_runpod_smoke_command_declares_ssh_port_and_termination_at_create() -> None:
    runbook = _read(RUNBOOK)
    smoke_start = runbook.index("## Verified public-image acceptance smoke")
    private_start = runbook.index("## Planned private-image path")
    smoke = runbook[smoke_start:private_start]

    create_start = smoke.index("runpodctl pod create")
    create_end = smoke.index("```", create_start)
    create_command = smoke[create_start:create_end]
    assert "--ports '22/tcp'" in create_command
    assert "--terminate-after" in create_command
    assert "--wait --wait-timeout 180s" in create_command
    assert "runpodctl pod update" not in smoke


def test_runpod_evidence_labels_public_smoke_and_unexecuted_project_image() -> None:
    runbook = _read(RUNBOOK)
    report = _read(REPORT)

    assert "## Planned private-image path — UNVERIFIED / NOT EXECUTED" in runbook
    assert "local project OCI image was not executed remotely" in runbook
    assert "public smoke image is tag-based and unpinned" in runbook
    assert "stockStatus: Medium" in runbook
    assert "public-base probe did not verify the project OCI image" in report
    assert "exact project image remote run: NOT EXECUTED" in report


def test_batch_job_marks_a_failed_non_fixture_launch(tmp_path: Path) -> None:
    with _private_fixture_config(tmp_path) as (config_path, private_root):
        artifact_dir = private_root / "runs" / "contract-failure"
        environment = os.environ.copy()
        environment.update(
            {
                "PILOT_CONFIG": str(config_path),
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


@contextmanager
def _private_fixture_config(tmp_path: Path) -> Iterator[tuple[Path, Path]]:
    private_root = (
        ROOT
        / "artifacts"
        / "private"
        / (f"task10-contract-{os.getpid()}-{tmp_path.name}")
    )
    private_root.mkdir(parents=True, exist_ok=False)
    source = (ROOT / "configs" / "pilot.toml").read_text(encoding="utf-8")
    config_path = tmp_path / "pilot.toml"
    config_path.write_text(
        source.replace(
            'artifact_root = "artifacts/private"',
            f'artifact_root = "{private_root}"',
        ),
        encoding="utf-8",
    )
    try:
        yield config_path, private_root
    finally:
        shutil.rmtree(private_root, ignore_errors=True)


def _run_fixture(
    config_path: Path, artifact_dir: Path, run_id: str
) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment.update(
        {
            "PILOT_CONFIG": str(config_path),
            "PILOT_STAGE": "fixture",
            "PILOT_RUN_ID": run_id,
            "RUN_ARTIFACT_DIR": str(artifact_dir),
        }
    )
    return subprocess.run(
        [str(JOB)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_batch_job_success_writes_exact_manifest_checksum(tmp_path: Path) -> None:
    with _private_fixture_config(tmp_path) as (config_path, private_root):
        run_id = "success-run"
        artifact_dir = private_root / "runs" / run_id
        result = _run_fixture(config_path, artifact_dir, run_id)

        assert result.returncode == 0, result.stderr
        manifest = artifact_dir / "run-manifest.json"
        checksum = artifact_dir / "VERIFIED.sha256"
        assert manifest.is_file()
        assert checksum.is_file()
        assert not (artifact_dir / "FAILED_OR_INTERRUPTED").exists()
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        assert payload["stage"] == "fixture"
        assert payload["extra"]["requested_run_id"] == run_id
        recorded = checksum.read_text(encoding="utf-8").split()[0]
        actual = __import__("hashlib").sha256(manifest.read_bytes()).hexdigest()
        assert recorded == actual


def test_batch_job_rejects_artifact_directory_mismatch(tmp_path: Path) -> None:
    with _private_fixture_config(tmp_path) as (config_path, private_root):
        run_id = "mismatch-run"
        expected = private_root / "runs" / run_id
        supplied = private_root / "runs" / "different"
        result = _run_fixture(config_path, supplied, run_id)

        assert result.returncode != 0
        assert "RUN_ARTIFACT_DIR" in result.stderr
        assert not expected.exists()
        assert not supplied.exists()


def test_batch_job_rejects_symlinked_artifact_component(tmp_path: Path) -> None:
    with _private_fixture_config(tmp_path) as (config_path, private_root):
        real_root = private_root / "real"
        real_root.mkdir()
        link = private_root / "link"
        link.symlink_to(real_root, target_is_directory=True)
        run_id = "symlink-run"
        supplied = link / "runs" / run_id
        result = _run_fixture(config_path, supplied, run_id)

        assert result.returncode != 0
        assert "symlink" in result.stderr.casefold()
        assert not (real_root / "runs" / run_id).exists()


def test_batch_job_rejects_path_escape(tmp_path: Path) -> None:
    with _private_fixture_config(tmp_path) as (config_path, private_root):
        run_id = "escape-run"
        supplied = private_root / "runs" / ".." / "outside" / run_id
        result = _run_fixture(config_path, supplied, run_id)

        assert result.returncode != 0
        assert "RUN_ARTIFACT_DIR" in result.stderr
        assert not (private_root / "outside" / run_id).exists()


def test_batch_job_rejects_stale_marker_and_preserves_clean_failure_state(
    tmp_path: Path,
) -> None:
    with _private_fixture_config(tmp_path) as (config_path, private_root):
        run_id = "stale-run"
        artifact_dir = private_root / "runs" / run_id
        artifact_dir.mkdir(parents=True)
        marker = artifact_dir / "FAILED_OR_INTERRUPTED"
        marker.touch()
        result = _run_fixture(config_path, artifact_dir, run_id)

        assert result.returncode != 0
        assert "stale" in result.stderr.casefold()
        assert marker.is_file()
        assert not (artifact_dir / "VERIFIED.sha256").exists()


def test_successful_retry_never_leaves_marker_with_verified_checksum(
    tmp_path: Path,
) -> None:
    with _private_fixture_config(tmp_path) as (config_path, private_root):
        run_id = "retry-run"
        artifact_dir = private_root / "runs" / run_id
        first = _run_fixture(config_path, artifact_dir, run_id)
        second = _run_fixture(config_path, artifact_dir, run_id)

        assert first.returncode == 0, first.stderr
        assert second.returncode != 0
        assert (artifact_dir / "VERIFIED.sha256").is_file()
        assert not (artifact_dir / "FAILED_OR_INTERRUPTED").exists()
