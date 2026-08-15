"""Command-line entry point for the retrieval pilot."""

import hashlib
import json
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Annotated, Any

import typer

from mast_retrieval.chunking import (
    ChunkSpec,
    chunk_document,
    write_passage_manifest,
    write_passage_parquet,
)
from mast_retrieval.config import load_config
from mast_retrieval.data import (
    SourceFile,
    SourceManifest,
    iter_documents,
    prepare_sources,
    secure_artifact_root,
)
from mast_retrieval.embedding import embed_shards
from mast_retrieval.experiment import (
    acquire_holdout_lock,
    assert_stage_ready,
    claim_holdout_result,
    finalize_holdout_result,
    read_holdout_lock_record,
    read_selection_artifact,
    read_stage_record,
    validate_final_holdout,
    write_stage_record,
)
from mast_retrieval.lexical import BM25Index, bm25_documents
from mast_retrieval.manifest import RunManifest, canonical_json, write_manifest
from mast_retrieval.models.hf_embedding import (
    load_embedding_model,
    load_model_registry,
    resolve_hub_revision,
)
from mast_retrieval.models.qwen_reranker import QwenReranker
from mast_retrieval.performance import run_performance_sample
from mast_retrieval.queries import QueryPartition, build_query_catalog, qid_partition
from mast_retrieval.reporting import (
    aggregate_rows,
    render_markdown,
    write_aggregate_artifacts,
    write_markdown_artifact,
)
from mast_retrieval.reranking import rerank_documents
from mast_retrieval.translation import (
    DEFAULT_TRANSLATION_NAME,
    NLLBTranslator,
    iter_mt_queries,
    load_translation_registry,
    read_translation_manifest,
    translate_catalog,
)
from mast_retrieval.types import (
    Document,
    Passage,
    QueryRecord,
    RankedDocument,
    ScoredPassage,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_CONFIG_OPTION = typer.Option(..., "--config", exists=True, readable=True)
_CANARY_OPTION = typer.Option(
    ...,
    "--canary",
    envvar="MAST_QUERY_CANARY",
    help="Benchmark query canary; never printed or written to artifacts.",
)


@app.callback()
def main() -> None:
    """Run staged retrieval-pilot commands."""


@app.command("validate-config")
def validate_config(
    config: Annotated[Path, _CONFIG_OPTION],
) -> None:
    """Validate a pilot configuration and print its stage."""

    loaded = load_config(config)
    typer.echo(
        f"valid configuration: stage={loaded.stage} "
        f"retrieved_unique_docs={loaded.retrieved_unique_docs} "
        f"rerank_unique_docs={loaded.rerank_unique_docs}"
    )


def _git_metadata() -> tuple[str, bool]:
    """Collect revision metadata without exposing repository contents."""

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit = "0" * 40
        dirty = True
    if len(commit) != 40:
        commit = "0" * 40
    return commit, dirty


def _validate_run_id(run_id: str) -> str:
    """Validate the path-safe run identifier shared by batch entrypoints."""

    if not isinstance(run_id, str) or not _RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError("run-id must be a non-empty path-safe identifier")
    return run_id


def _reject_symlink_components(path: Path) -> None:
    """Reject symlink components before creating a private run directory."""

    current = path
    while True:
        if current.is_symlink():
            raise ValueError(f"run artifact path contains a symlink: {current}")
        parent = current.parent
        if parent == current:
            return
        current = parent


def _validated_run_artifact_dir(root: Path, run_id: str, artifact_dir: Path) -> Path:
    """Require one exact, symlink-free private run directory."""

    _validate_run_id(run_id)
    if not artifact_dir.is_absolute():
        raise ValueError("RUN_ARTIFACT_DIR must be an absolute path")
    _reject_symlink_components(artifact_dir)
    expected = (root / "runs" / run_id).resolve(strict=False)
    resolved = artifact_dir.resolve(strict=False)
    if resolved != expected:
        raise ValueError(
            "RUN_ARTIFACT_DIR must equal the configured private root/runs/run-id"
        )
    return expected


def _private_stage_status(config: Any) -> Path:
    return secure_artifact_root(config) / "runs" / "stage-status.json"


def _read_stage_status(path: Path) -> list[dict[str, Any]]:
    if path.exists():
        raise ValueError(
            "mutable stage status artifact is stale; immutable records required"
        )
    root = path.parent
    records: list[dict[str, Any]] = []
    for candidate in sorted(root.glob("*/stage-record.json")):
        records.append(read_stage_record(candidate))
    return records


def _file_sha256(path: Path, *, required: bool = False) -> str:
    if not path.is_file():
        if required:
            raise ValueError(f"required provenance artifact is missing: {path.name}")
        return "not-applicable"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_split_provenance(
    root: Path, *, required: bool
) -> tuple[list[str], list[str], str]:
    path = root / "qid-partition.json"
    if not path.is_file():
        if required:
            raise ValueError("qid partition artifact is required for this stage")
        return [], [], "not-applicable"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("qid partition artifact is malformed") from exc
    if not isinstance(payload, dict):
        raise ValueError("qid partition artifact is malformed")
    development = payload.get("development")
    holdout = payload.get("holdout")
    if (
        not isinstance(development, list)
        or not isinstance(holdout, list)
        or any(not isinstance(qid, int) for qid in development + holdout)
        or set(development) & set(holdout)
    ):
        raise ValueError("qid partition lists are malformed")
    return (
        [str(qid) for qid in sorted(development)],
        [str(qid) for qid in sorted(holdout)],
        _file_sha256(path, required=True),
    )


def _require_runtime_provenance(
    stage: str,
    model_revision: str | None,
    tokenizer_revision: str | None,
    container_digest: str | None,
) -> tuple[dict[str, str], dict[str, str]]:
    if stage == "fixture":
        return (
            {"model": "not-applicable", "tokenizer": "not-applicable"},
            {"image_digest": "not-applicable", "runtime": "fixture"},
        )
    if model_revision is None or tokenizer_revision is None or container_digest is None:
        raise ValueError(
            "resolved model, tokenizer, and container provenance are required"
        )
    revision_pattern = r"^[0-9a-f]{40}$"
    if not re.fullmatch(revision_pattern, model_revision) or not re.fullmatch(
        revision_pattern, tokenizer_revision
    ):
        raise ValueError("model and tokenizer revisions must be resolved commits")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", container_digest):
        raise ValueError("container digest must be an immutable sha256 digest")
    return (
        {"model": model_revision, "tokenizer": tokenizer_revision},
        {"image_digest": container_digest, "runtime": "container"},
    )


def _load_completed_workload(
    root: Path, stage: str
) -> tuple[dict[str, Any], Path]:
    """Require an immutable, measured workload before recording a stage."""

    if stage == "final_holdout":
        raise ValueError(
            "final_holdout workload must acquire its lock immediately before access"
        )
    path = root / "runs" / "workloads" / stage / "workload-result.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"completed {stage} workload artifact is required before run-stage"
        ) from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != "mast-stage-workload-v1"
    ):
        raise ValueError("stage workload artifact schema is invalid")
    if payload.get("stage") != stage or payload.get("status") != "completed":
        raise ValueError("stage workload artifact is not completed for this stage")
    metrics_value = payload.get("metrics_artifact")
    metrics_sha256 = payload.get("metrics_sha256")
    if not isinstance(metrics_value, str) or not isinstance(metrics_sha256, str):
        raise ValueError("stage workload metrics artifact is missing")
    metrics = Path(metrics_value)
    try:
        metrics.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(
            "stage workload metrics must be under the private root"
        ) from exc
    if not metrics.is_file() or _file_sha256(metrics) != metrics_sha256:
        raise ValueError("stage workload metrics checksum is invalid")
    work_seconds = payload.get("work_seconds")
    gpu_hours = payload.get("gpu_hours")
    cost_usd = payload.get("cost_usd")
    if (
        isinstance(work_seconds, bool)
        or not isinstance(work_seconds, (int, float))
        or float(work_seconds) <= 0
        or isinstance(gpu_hours, bool)
        or not isinstance(gpu_hours, (int, float))
        or float(gpu_hours) <= 0
        or isinstance(cost_usd, bool)
        or not isinstance(cost_usd, (int, float))
        or float(cost_usd) <= 0
    ):
        raise ValueError(
            "stage workload must report positive work, GPU hours, and cost"
        )
    payload["metrics_artifact"] = str(metrics)
    payload["metrics_sha256"] = metrics_sha256
    return payload, path


@app.command("run-stage")
def run_stage_command(
    config: Annotated[Path, _CONFIG_OPTION],
    stage: Annotated[
        str,
        typer.Option(..., "--stage", help="Stage to execute and record."),
    ],
    run_id: Annotated[
        str | None,
        typer.Option(
            "--run-id",
            help="Path-safe execution label used for the private run directory.",
        ),
    ] = None,
    artifact_dir: Annotated[
        Path | None,
        typer.Option(
            "--artifact-dir",
            help="Exact private run directory for the batch wrapper.",
        ),
    ] = None,
    selection_artifact: Annotated[
        Path | None,
        typer.Option(
            "--selection-artifact",
            readable=True,
            help="Content-addressed full-development selection for holdout.",
        ),
    ] = None,
    model_revision: Annotated[
        str | None,
        typer.Option("--model-revision", help="Resolved model commit."),
    ] = None,
    tokenizer_revision: Annotated[
        str | None,
        typer.Option("--tokenizer-revision", help="Resolved tokenizer commit."),
    ] = None,
    container_digest: Annotated[
        str | None,
        typer.Option("--container-digest", help="Immutable container digest."),
    ] = None,
) -> None:
    """Run orchestration gates and record a measured stage workload."""

    loaded = load_config(config)
    root = secure_artifact_root(loaded)
    run_root_override: Path | None = None
    if run_id is not None:
        _validate_run_id(run_id)
        if artifact_dir is not None:
            run_root_override = _validated_run_artifact_dir(root, run_id, artifact_dir)
    elif artifact_dir is not None:
        raise ValueError("--artifact-dir requires --run-id")
    config_hash = hashlib.sha256(Path(config).read_bytes()).hexdigest()
    statuses_path = _private_stage_status(loaded)
    completed = _read_stage_status(statuses_path)
    assert_stage_ready(stage, completed, config_sha256=config_hash)
    workload: dict[str, Any] | None = None
    workload_path: Path | None = None
    if stage != "fixture":
        workload, workload_path = _load_completed_workload(root, stage)
    development_qids, holdout_qids, split_hash = _load_split_provenance(
        root, required=stage != "fixture"
    )
    selection: dict[str, Any] | None = None
    if stage == "final_holdout":
        if not getattr(loaded, "allow_holdout", False):
            raise ValueError("holdout is locked outside final_holdout stage")
        if selection_artifact is None:
            raise ValueError(
                "final holdout requires a content-addressed full_dev selection artifact"
            )
        try:
            selection_artifact.resolve().relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError(
                "selection artifact must be under the approved private root"
            ) from exc
        selection = read_selection_artifact(
            selection_artifact,
            config_sha256=config_hash,
            stage_records=completed,
        )
        selected = selection.get("selected", [])
        validate_final_holdout(
            stage,
            selected,
            config_sha256=config_hash,
            stage_records=completed,
        )

    model_revisions, container = _require_runtime_provenance(
        stage, model_revision, tokenizer_revision, container_digest
    )

    started = time.monotonic()
    git_commit, git_dirty = _git_metadata()
    lock_path = Path("uv.lock")
    lock_hash = _file_sha256(lock_path, required=True)
    source_manifest_hash = _file_sha256(
        root / "sources" / "source-manifest.json", required=stage != "fixture"
    )
    upstream_ids = tuple(
        str(record["run_id"])
        for record in completed
        if str(record.get("stage", ""))
        in {"fixture", "performance_sample", "shard_screen", "full_dev"}
    )
    extra: dict[str, Any] = {
        "upstream_manifest_ids": list(upstream_ids),
        "source_manifest_sha256": source_manifest_hash,
        "qid_partition_sha256": split_hash,
        "index_sha256": _file_sha256(root / "index" / "index.manifest.json"),
        "candidate_sha256": _file_sha256(root / "candidates" / "candidates.json"),
        "report_sha256": _file_sha256(root / "reports" / stage / "aggregate.json"),
    }
    if workload is not None and workload_path is not None:
        extra.update(
            {
                "workload_sha256": _file_sha256(workload_path, required=True),
                "metrics_sha256": workload["metrics_sha256"],
            }
        )
    if selection is not None:
        extra.update(
            {
                "selection_id": selection.get("selection_id"),
                "selected_run_id": selection["selected_run_id"],
                "selected_config_id": selection["selected_config_id"],
            }
        )
    if run_id is not None:
        extra["requested_run_id"] = run_id
    manifest = RunManifest.create(
        stage=stage,
        command=f"mast-retrieval run-stage --stage {stage}",
        git_commit=git_commit,
        git_dirty=git_dirty,
        config_sha256=config_hash,
        dependency_lock_sha256=lock_hash,
        source_revisions=dict(loaded.source_revisions),
        model_revisions=model_revisions,
        seeds={"split": loaded.split_seed},
        timings={
            "elapsed_seconds": float(
                workload["work_seconds"]
                if workload is not None
                else time.monotonic() - started
            )
        },
        gpu_hours=float(workload["gpu_hours"] if workload is not None else 0.0),
        cost_usd=float(workload["cost_usd"] if workload is not None else 0.0),
        hardware={"host": platform.node(), "platform": platform.platform()},
        container=container,
        upstream_hashes={
            "config": config_hash,
            "dependency_lock": lock_hash,
            "source_manifest": source_manifest_hash,
            "qid_partition": split_hash,
            "index": extra["index_sha256"],
            "candidates": extra["candidate_sha256"],
            "report": extra["report_sha256"],
        },
        extra=extra,
    )
    # The manifest remains content-addressed by ``manifest.run_id``.  The
    # explicit execution label only chooses the stable private directory used
    # by terminal jobs and does not replace the integrity identifier.
    run_root = run_root_override or root / "runs" / (run_id or manifest.run_id)
    manifest_path = write_manifest(run_root / "run-manifest.json", manifest)
    if stage == "final_holdout":
        assert selection is not None
        acquire_holdout_lock(
            root / "holdout.lock",
            manifest.run_id,
            selected_config_id=str(selection["selected_config_id"]),
            result_path=root / "reports" / "final_holdout",
            selection_id=str(selection["selection_id"]),
            selected_full_dev_run_id=str(selection["selected_run_id"]),
        )
    write_stage_record(
        run_root / "stage-record.json",
        stage=stage,
        status="passed",
        config_sha256=config_hash,
        run_id=manifest.run_id,
        development_qids=development_qids,
        holdout_qids=holdout_qids,
        upstream_manifest_ids=upstream_ids,
    )
    typer.echo(
        f"stage complete: stage={stage} run_id={manifest.run_id} "
        f"manifest={manifest_path}"
    )


@app.command("report")
def report_command(
    config: Annotated[Path, _CONFIG_OPTION],
    stage: Annotated[
        str,
        typer.Option(..., "--stage", help="Stage represented by the report."),
    ],
    rows: Annotated[
        Path | None,
        typer.Option("--rows", readable=True, help="Private JSON rows artifact."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Private report artifact directory."),
    ] = None,
    selection_artifact: Annotated[
        Path | None,
        typer.Option("--selection-artifact", readable=True),
    ] = None,
) -> None:
    """Aggregate private metric rows into immutable sanitized artifacts."""

    loaded = load_config(config)
    config_hash = hashlib.sha256(Path(config).read_bytes()).hexdigest()
    root = secure_artifact_root(loaded)
    if stage == "final_holdout" and not getattr(loaded, "allow_holdout", False):
        raise ValueError("holdout is locked outside final_holdout stage")
    selection: dict[str, Any] | None = None
    locked_run_id: str | None = None
    lock_record: dict[str, Any] | None = None
    completed = _read_stage_status(_private_stage_status(loaded))
    if stage == "final_holdout":
        lock_record = read_holdout_lock_record(root / "holdout.lock")
        locked_run_id = str(lock_record["selected_final_run_id"])
        if selection_artifact is None:
            raise ValueError("final holdout report requires its selection artifact")
        try:
            selection_artifact.resolve().relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError(
                "selection artifact must be under the approved private root"
            ) from exc
        selection = read_selection_artifact(
            selection_artifact,
            config_sha256=config_hash,
            stage_records=completed,
        )
        validate_final_holdout(
            stage,
            selection.get("selected", []),
            config_sha256=config_hash,
            stage_records=completed,
        )
        canonical_destination = (root / "reports" / "final_holdout").resolve()
        if lock_record.get("result_path") != str(canonical_destination):
            raise ValueError("holdout lock does not bind the canonical result path")
        if lock_record.get("selection_id") != selection.get("selection_id"):
            raise ValueError("selection artifact does not match holdout lock")
        if lock_record.get("selected_full_dev_run_id") != selection.get(
            "selected_run_id"
        ):
            raise ValueError("selected full-dev run does not match holdout lock")
        if lock_record.get("selected_config_id") != selection.get("selected_config_id"):
            raise ValueError("selected config does not match holdout lock")
    input_path = rows or (root / "runs" / stage / "rows.json")
    try:
        input_path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(
            "report input must be under the approved private root"
        ) from exc
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("private metric rows artifact is required") from exc
    if isinstance(payload, dict):
        payload = payload.get("rows")
    if not isinstance(payload, list):
        raise ValueError("private metric rows artifact is malformed")
    report = aggregate_rows(payload, stage=stage)
    destination = output_dir or (root / "reports" / stage)
    if stage == "final_holdout":
        canonical_destination = root / "reports" / "final_holdout"
        if destination.resolve() != canonical_destination.resolve():
            raise ValueError("final holdout report must use the canonical result path")
        destination = canonical_destination
    try:
        destination.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(
            "report output must be under the approved private root"
        ) from exc
    claim: Path | None = None
    if stage == "final_holdout":
        assert selection is not None and locked_run_id is not None
        claim = claim_holdout_result(
            root / "holdout.lock",
            destination,
            selected_run_id=locked_run_id,
            selected_config_id=str(selection["selected_config_id"]),
            selection_id=str(selection["selection_id"]),
            selected_full_dev_run_id=str(selection["selected_run_id"]),
        )
    finalized = False
    try:
        paths = write_aggregate_artifacts(report, destination, approved_root=root)
        markdown_path = write_markdown_artifact(
            destination / "report.md", render_markdown(report), approved_root=root
        )
        if stage == "final_holdout":
            assert claim is not None
            finalize_holdout_result(
                claim,
                {
                    "json": paths["json"],
                    "parquet": paths["parquet"],
                    "markdown": markdown_path,
                },
            )
            finalized = True
    except BaseException:
        if stage == "final_holdout" and not finalized:
            for artifact in (
                destination / "aggregate.json",
                destination / "aggregate.parquet",
                destination / "report.md",
                destination / ".holdout-result.claim",
            ):
                try:
                    artifact.unlink()
                except FileNotFoundError:
                    pass
        raise
    typer.echo(
        f"report complete: stage={stage} json={paths['json']} "
        f"parquet={paths['parquet']} markdown={markdown_path}"
    )


@app.command("prepare-sources")
def prepare_sources_command(
    config: Annotated[Path, _CONFIG_OPTION],
    metadata_only: Annotated[
        bool,
        typer.Option(
            "--metadata-only",
            help="Resolve pinned revisions without downloading benchmark contents.",
        ),
    ] = False,
) -> None:
    """Resolve, download, and validate the revision-pinned benchmark sources."""

    loaded = load_config(config)
    manifest = prepare_sources(loaded, metadata_only=metadata_only)
    statuses = "metadata-only" if metadata_only else "validated"
    typer.echo(
        f"source validation: status={statuses} "
        f"query_id_count={len(manifest.query_ids)} "
        f"document_id_count={len(manifest.document_ids)} "
        f"artifact_root={manifest.root}"
    )
    for name in sorted(manifest.revisions):
        typer.echo(f"source revision: {name}={manifest.revisions[name]}")


def _load_query_source_manifest(config: object) -> SourceManifest:
    """Load an existing validated source manifest without downloading data."""

    root = secure_artifact_root(config) / "sources"
    manifest_path = root / "source-manifest.json"
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            "validated source manifest is required; run prepare-sources first"
        ) from exc
    if payload.get("validation") != "validated":
        raise ValueError("query preparation requires a validated source manifest")
    configured_revisions = getattr(config, "source_revisions", None)
    manifest_revisions = payload.get("revisions", {})
    if (
        configured_revisions is not None
        and dict(configured_revisions) != manifest_revisions
    ):
        raise ValueError("source manifest revisions do not match the loaded config")
    files: dict[str, tuple[SourceFile, ...]] = {}
    for kind, values in payload.get("files", {}).items():
        if not isinstance(values, list):
            raise ValueError("source manifest files are malformed")
        parsed: list[SourceFile] = []
        for value in values:
            if not isinstance(value, dict):
                raise ValueError("source manifest file metadata is malformed")
            parsed.append(
                SourceFile(
                    path=Path(value["path"]),
                    revision=str(value.get("revision", "")),
                    sha256=str(value.get("sha256", "")),
                    byte_count=value.get("byte_count"),
                    row_count=value.get("row_count"),
                    columns=tuple(value.get("columns", ())),
                )
            )
        files[kind] = tuple(parsed)
    if not files.get("multilingual_queries") and not files.get("indic_queries"):
        raise ValueError("source manifest has no query files")
    return SourceManifest(
        root=root,
        revisions={str(key): str(value) for key, value in manifest_revisions.items()},
        files=files,
        validation_mode="validated",
    )


def _load_document_source_manifest(config: object) -> SourceManifest:
    """Load the validated private source manifest for corpus chunking."""

    root = secure_artifact_root(config) / "sources"
    manifest_path = root / "source-manifest.json"
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            "validated source manifest is required; run prepare-sources first"
        ) from exc
    if payload.get("validation") != "validated":
        raise ValueError("chunking requires a validated source manifest")
    configured_revisions = getattr(config, "source_revisions", None)
    manifest_revisions = payload.get("revisions", {})
    if (
        configured_revisions is not None
        and dict(configured_revisions) != manifest_revisions
    ):
        raise ValueError("source manifest revisions do not match the loaded config")
    values = payload.get("files", {}).get("mast_corpus", ())
    if not isinstance(values, list) or not values:
        raise ValueError("source manifest has no corpus files")
    sources: list[SourceFile] = []
    for value in values:
        if not isinstance(value, dict):
            raise ValueError("source manifest file metadata is malformed")
        sources.append(
            SourceFile(
                path=Path(value["path"]),
                revision=str(value.get("revision", "")),
                sha256=str(value.get("sha256", "")),
                byte_count=value.get("byte_count"),
                row_count=value.get("row_count"),
                columns=tuple(value.get("columns", ())),
            )
        )
    return SourceManifest(
        root=root,
        revisions={str(key): str(value) for key, value in manifest_revisions.items()},
        files={"mast_corpus": tuple(sources)},
        validation_mode="validated",
    )


def _load_qwen_tokenizer() -> object:
    """Load the canonical Qwen3 tokenizer with truncation-free behavior."""

    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - optional chunk CLI dependency.
        raise RuntimeError(
            "transformers is required for chunking; install the pinned model runtime"
        ) from exc
    spec = load_model_registry()["qwen3_8b"]
    revision = resolve_hub_revision(
        spec.model_id, spec.tokenizer_revision or spec.revision
    )
    return AutoTokenizer.from_pretrained(
        spec.model_id,
        revision=revision,
        trust_remote_code=True,
    )


@app.command("model-smoke")
def model_smoke_command(
    config: Annotated[Path, _CONFIG_OPTION],
    model: Annotated[str, typer.Option(..., "--model")],
) -> None:
    """Resolve and load one embedding model, then run a tiny private smoke."""

    # Loading resolves immutable model and tokenizer commits before either
    # AutoTokenizer or AutoModel is allowed to download files.
    load_config(config)
    adapter = load_embedding_model(model)
    query = adapter.embed_queries(["smoke query"])
    passage = adapter.embed_passages(["smoke passage"])
    if query.shape != (1, adapter.dimension) or passage.shape != (1, adapter.dimension):
        raise ValueError("model smoke returned an unexpected embedding shape")
    typer.echo(
        f"model smoke: model={adapter.model_id} dimension={adapter.dimension} "
        f"model_revision={adapter.model_revision} "
        f"tokenizer_revision={adapter.tokenizer_revision}"
    )


def _load_performance_input(
    root: Path, path: Path
) -> tuple[tuple[Document, ...], dict[str, str]]:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(
            "performance sample input must be under the private root"
        ) from exc
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("performance sample input is unreadable") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != "mast-performance-input-v1"
    ):
        raise ValueError("performance sample input schema is invalid")
    values = payload.get("documents")
    if not isinstance(values, list) or not 100 <= len(values) <= 500:
        raise ValueError("performance sample must contain 100 to 500 documents")
    documents: list[Document] = []
    labels: dict[str, str] = {}
    for value in values:
        if not isinstance(value, dict):
            raise ValueError("performance sample document is malformed")
        docid = value.get("docid")
        text_value = value.get("text")
        label = value.get("relevance")
        if (
            not isinstance(docid, str)
            or not docid
            or not isinstance(text_value, str)
            or not text_value
            or label not in {"positive", "distractor"}
            or docid in labels
        ):
            raise ValueError("performance sample document fields are invalid")
        documents.append(
            Document(docid=docid, text=text_value, url=str(value.get("url", "")))
        )
        labels[docid] = str(label)
    return tuple(documents), labels


@app.command("performance")
def performance_sample_command(
    config: Annotated[Path, _CONFIG_OPTION],
    sample_manifest: Annotated[
        Path,
        typer.Option("--sample-manifest", exists=True, readable=True),
    ],
    model: Annotated[str, typer.Option(..., "--model")],
    reranker: Annotated[str, typer.Option(..., "--reranker")],
    container_digest: Annotated[
        str,
        typer.Option("--container-digest", help="Immutable runtime image digest."),
    ],
    gpu_rate_usd: Annotated[float, typer.Option("--gpu-rate-usd")] = 0.44,
    cost_cap_usd: Annotated[float, typer.Option("--cost-cap-usd")] = 11.87,
    batch_size: Annotated[int, typer.Option("--batch-size", min=1)] = 8,
) -> None:
    """Run and persist the measured performance_sample workload."""

    loaded = load_config(config)
    root = secure_artifact_root(loaded)
    config_hash = hashlib.sha256(Path(config).read_bytes()).hexdigest()
    completed = _read_stage_status(_private_stage_status(loaded))
    assert_stage_ready("performance_sample", completed, config_sha256=config_hash)
    _load_split_provenance(root, required=True)
    if gpu_rate_usd <= 0 or cost_cap_usd <= 0:
        raise ValueError("GPU rate and cost cap must be positive")
    documents, labels = _load_performance_input(root, sample_manifest)
    started = time.monotonic()
    tokenizer = _load_qwen_tokenizer()
    adapter = load_embedding_model(model)
    reranker_adapter = QwenReranker.from_registry(reranker)
    _require_runtime_provenance(
        "performance_sample",
        model_revision=str(adapter.model_revision),
        tokenizer_revision=str(adapter.tokenizer_revision),
        container_digest=container_digest,
    )
    result = run_performance_sample(
        documents,
        tokenizer,
        adapter,
        reranker_adapter,
        relevance_labels=labels,
        embedding_batch_size=batch_size,
        target_gpu_rate_usd=gpu_rate_usd,
    )
    work_seconds = time.monotonic() - started
    gpu_hours = work_seconds / 3600.0
    cost_usd = gpu_hours * gpu_rate_usd
    if cost_usd > cost_cap_usd:
        raise ValueError(
            f"performance sample exceeds cost cap: {cost_usd:.6f} > "
            f"{cost_cap_usd:.6f} USD"
        )
    workload_root = root / "runs" / "workloads" / "performance_sample"
    workload_root.mkdir(parents=True, exist_ok=True)
    metrics_path = workload_root / "metrics.json"
    metrics_bytes = canonical_json(result) + b"\n"
    metrics_path.write_bytes(metrics_bytes)
    workload = {
        "schema": "mast-stage-workload-v1",
        "stage": "performance_sample",
        "status": "completed",
        "metrics_artifact": str(metrics_path),
        "metrics_sha256": hashlib.sha256(metrics_bytes).hexdigest(),
        "sample_manifest_sha256": _file_sha256(sample_manifest, required=True),
        "work_seconds": work_seconds,
        "gpu_hours": gpu_hours,
        "cost_usd": cost_usd,
        "model_revision": str(adapter.model_revision),
        "tokenizer_revision": str(adapter.tokenizer_revision),
        "reranker_revision": str(reranker_adapter.model_revision),
        "container_digest": container_digest,
    }
    workload_path = workload_root / "workload-result.json"
    workload_path.write_bytes(canonical_json(workload) + b"\n")
    typer.echo(
        f"performance workload complete: documents={len(documents)} "
        f"gpu_hours={gpu_hours:.8f} cost_usd={cost_usd:.6f} "
        f"workload={workload_path}"
    )


@app.command("embed")
def embed_command(
    config: Annotated[Path, _CONFIG_OPTION],
    model: Annotated[str, typer.Option(..., "--model")],
    tokens: Annotated[
        int,
        typer.Option(..., "--tokens", help="Canonical passage token target."),
    ],
    shard: Annotated[
        str,
        typer.Option(..., "--shard", help="Four-digit corpus shard, for example 0000."),
    ],
    batch_size: int = typer.Option(32, "--batch-size", min=1),
) -> None:
    """Embed one private canonical passage shard with resumable batches."""

    loaded = load_config(config)
    try:
        shard_number = int(shard)
    except ValueError as exc:
        raise ValueError("shard must be an integer") from exc
    if shard_number < 0 or shard_number > 6 or f"{shard_number:04d}" != shard:
        raise ValueError("shard must be a four-digit value from 0000 through 0006")
    if tokens not in {size for size, _overlap in loaded.chunks}:
        raise ValueError("tokens must match an approved chunk size")
    passage_root = secure_artifact_root(loaded) / "passages" / f"shard-{shard}"
    passage_path = passage_root / f"tokens-{tokens}.parquet"
    metadata_path = passage_root / f"tokens-{tokens}.manifest.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("passage manifest is required; run chunk first") from exc
    passage_hash = metadata.get("manifest_sha256")
    if not isinstance(passage_hash, str) or not passage_hash:
        raise ValueError("passage manifest has no manifest hash")
    adapter = load_embedding_model(model)
    output = (
        secure_artifact_root(loaded)
        / "embeddings"
        / model.replace("/", "_")
        / f"shard-{shard}"
        / f"tokens-{tokens}"
    )
    manifest = embed_shards(
        adapter,
        passage_path,
        output,
        batch_size=batch_size,
        passage_manifest_hash=passage_hash,
    )
    typer.echo(
        f"embedded shard={shard} tokens={tokens} rows={manifest.total_rows} "
        f"batches={len(manifest.batches)} manifest={manifest.path}"
    )


@app.command("chunk")
def chunk_command(
    config: Annotated[Path, _CONFIG_OPTION],
    shard: Annotated[
        str,
        typer.Option(..., "--shard", help="Five-digit corpus shard, for example 0000."),
    ],
    tokens: Annotated[
        int,
        typer.Option(..., "--tokens", help="Approved canonical passage token target."),
    ],
) -> None:
    """Build canonical passages for one private corpus shard."""

    loaded = load_config(config)
    try:
        shard_number = int(shard)
    except ValueError as exc:
        raise ValueError("shard must be an integer") from exc
    if shard_number < 0 or shard_number > 6 or f"{shard_number:04d}" != shard:
        raise ValueError("shard must be a four-digit value from 0000 through 0006")
    matching = [size for size, _overlap in loaded.chunks if size == tokens]
    if not matching:
        raise ValueError("tokens must match an approved chunk size")
    spec = ChunkSpec(tokens=tokens, overlap=tokens // 8)
    source_manifest = _load_document_source_manifest(loaded)
    expected_name = f"train-{shard_number:05d}-of-00007.parquet"
    sources = tuple(
        source
        for source in source_manifest.files.get("mast_corpus", ())
        if Path(source.path if isinstance(source, SourceFile) else source).name
        == expected_name
    )
    if not sources:
        raise ValueError(f"source manifest has no corpus shard {shard}")
    selected_manifest = SourceManifest(
        root=source_manifest.root,
        revisions=source_manifest.revisions,
        files={"mast_corpus": sources},
        validation_mode="validated",
    )
    tokenizer = _load_qwen_tokenizer()
    passages = tuple(
        passage
        for document in iter_documents(selected_manifest)
        for passage in chunk_document(document, tokenizer, spec)
    )
    artifact_root = secure_artifact_root(loaded) / "passages" / f"shard-{shard}"
    parquet_path = artifact_root / f"tokens-{tokens}.parquet"
    manifest_path = artifact_root / f"tokens-{tokens}.manifest.json"
    write_passage_parquet(parquet_path, passages)
    write_passage_manifest(manifest_path, passages)
    typer.echo(
        f"chunked shard={shard} tokens={tokens} passage_count={len(passages)} "
        f"parquet={parquet_path} manifest={manifest_path}"
    )


@app.command("prepare-queries")
def prepare_queries_command(
    config: Annotated[Path, _CONFIG_OPTION],
    canary: Annotated[str, _CANARY_OPTION] = "",
    metadata_only: Annotated[
        bool,
        typer.Option(
            "--metadata-only",
            help="Freeze qid/language metadata without decrypting query text.",
        ),
    ] = False,
) -> None:
    """Build query metadata and persist the locked qid split."""

    loaded = load_config(config)
    # Query preparation consumes the already validated private source files;
    # unlike source acquisition it must never trigger another corpus download.
    source_manifest = _load_query_source_manifest(loaded)
    catalog = build_query_catalog(
        source_manifest,
        canary=canary if canary else "metadata-only",
    )
    partition = qid_partition(catalog.qids, loaded.split_seed)
    language_qids: dict[str, set[int]] = {
        language: set() for language in catalog.languages
    }
    for qid in catalog.qids:
        for metadata in catalog.rows_for(qid):
            language_qids[metadata.language].add(metadata.source_qid)
    source_qids = {int(item) for item in catalog.qids}
    if any(values != source_qids for values in language_qids.values()):
        raise ValueError("every language must contain the same source qid set")
    if not metadata_only:
        # Populate hashes through the same lazy model-input path used by later
        # stages, while retaining no plaintext beyond the yielded record lifetime.
        for _record in catalog.iter_condition("native", partition):
            pass
        if "en" in catalog.languages:
            for _record in catalog.iter_condition("oracle_en", partition):
                pass
    catalog.write_manifest(source_manifest.root / "query-manifest.json", partition)
    catalog.write_partition(
        source_manifest.root / "qid-partition.json",
        partition,
        seed=loaded.split_seed,
    )
    typer.echo(
        f"query preparation: record_count={catalog.record_count} "
        f"qid_count={len(catalog.qids)} "
        f"development_qids={len(partition.development)} "
        f"holdout_qids={len(partition.holdout)} "
        f"artifact_root={source_manifest.root}"
    )


def _select_partition(catalog: Any, config: Any, name: str) -> QueryPartition:
    """Load the frozen qid split and select one side without exposing qids."""

    if name not in {"development", "holdout"}:
        raise ValueError("partition must be development or holdout")
    partition = qid_partition(catalog.qids, config.split_seed)
    if name == "holdout" and not getattr(config, "allow_holdout", False):
        raise ValueError("holdout is locked outside final_holdout stage")
    return QueryPartition(
        partition.development if name == "development" else partition.holdout,
        frozenset(),
    )


@app.command("translate")
def translate_command(
    config: Annotated[Path, _CONFIG_OPTION],
    partition: Annotated[
        str,
        typer.Option("--partition"),
    ] = "development",
    canary: Annotated[str, _CANARY_OPTION] = "",
    model_revision: Annotated[
        str,
        typer.Option(
            ...,
            "--model-revision",
            envvar="MAST_NLLB_MODEL_REVISION",
            help="Immutable NLLB model commit hash; never printed with query text.",
        ),
    ] = "",
    tokenizer_revision: Annotated[
        str | None,
        typer.Option("--tokenizer-revision", envvar="MAST_NLLB_TOKENIZER_REVISION"),
    ] = None,
) -> None:
    """Create the frozen MT-English cache for one qid partition."""

    loaded = load_config(config)
    source_manifest = _load_query_source_manifest(loaded)
    catalog = build_query_catalog(source_manifest, canary=canary)
    selected = _select_partition(catalog, loaded, partition)
    spec = load_translation_registry(name=DEFAULT_TRANSLATION_NAME)
    resolved_model_revision = model_revision or spec.revision
    resolved_tokenizer_revision = tokenizer_revision or spec.tokenizer_revision
    translator = NLLBTranslator(
        model_revision=resolved_model_revision,
        model_id=spec.model_id,
        tokenizer_revision=resolved_tokenizer_revision,
    )
    output = secure_artifact_root(loaded) / "translations" / partition
    manifest = translate_catalog(
        catalog,
        translator,
        output,
        canary=canary,
        partition=selected,
    )
    typer.echo(
        f"translation: condition=mt_en partition={partition} "
        f"records={len(manifest.records)} manifest={manifest.path}"
    )


def _load_private_passages(path: Path) -> tuple[Passage, ...]:
    """Read canonical passage rows without ever printing passage text."""

    from mast_retrieval.data import _read_rows

    rows: list[Passage] = []
    for row in _read_rows(path):
        required = {
            "passage_id",
            "docid",
            "ordinal",
            "start_char",
            "end_char",
            "text",
            "text_sha256",
        }
        if set(row) != required:
            raise ValueError("canonical passage schema is malformed")
        if not all(
            isinstance(row[key], str)
            for key in ("passage_id", "docid", "text", "text_sha256")
        ):
            raise ValueError("canonical passage identifiers and text must be strings")
        rows.append(
            Passage(
                passage_id=row["passage_id"],
                docid=row["docid"],
                ordinal=int(row["ordinal"]),
                start_char=int(row["start_char"]),
                end_char=int(row["end_char"]),
                text=row["text"],
                text_sha256=row["text_sha256"],
            )
        )
    if not rows:
        raise ValueError("canonical passage file is empty")
    return tuple(rows)


def _load_rerank_run(
    config: Any, run_id: str
) -> tuple[tuple[str, str | QueryRecord, tuple[RankedDocument, ...]], ...]:
    """Read private top-candidate records from a retrieval run artifact."""

    _validate_run_id(run_id)
    root = secure_artifact_root(config)
    candidates = (
        root / "runs" / run_id / "candidates.json",
        root / "retrieval" / run_id / "candidates.json",
        root / run_id / "candidates.json",
        root / "runs" / run_id / "retrieval.json",
    )
    path = next((value for value in candidates if value.is_file()), None)
    if path is None:
        raise ValueError(
            "retrieval candidate artifact is required; run retrieval first"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("retrieval candidate artifact is malformed") from exc
    rows = payload.get("queries") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise ValueError("retrieval candidate artifact has no query rows")
    parsed: list[tuple[str, str | QueryRecord, tuple[RankedDocument, ...]]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("retrieval query rows are malformed")
        query_value = row.get("query")
        query: str | QueryRecord
        if isinstance(query_value, dict):
            query = _query_record_from_dict(query_value)
            qid = query.qid
        elif isinstance(query_value, str) and query_value.strip():
            query = query_value
            qid = str(row.get("qid", ""))
        else:
            raise ValueError("retrieval query row is missing query condition")
        documents = row.get("documents")
        if not isinstance(documents, list):
            raise ValueError("retrieval query row is missing candidate documents")
        parsed.append(
            (
                qid,
                query,
                tuple(_ranked_document_from_dict(value) for value in documents),
            )
        )
    return tuple(parsed)


def _query_record_from_dict(value: dict[str, Any]) -> QueryRecord:
    required = {"qid", "source_qid", "language", "condition", "text", "text_sha256"}
    if set(value) != required:
        raise ValueError("retrieval query condition schema is malformed")
    if value["condition"] not in {"native", "mt_en", "oracle_en"}:
        raise ValueError("retrieval query condition is unknown")
    return QueryRecord(
        qid=str(value["qid"]),
        source_qid=str(value["source_qid"]),
        language=str(value["language"]),
        condition=value["condition"],
        text=str(value["text"]),
        text_sha256=str(value["text_sha256"]),
    )


def _ranked_document_from_dict(value: Any) -> RankedDocument:
    if not isinstance(value, dict):
        raise ValueError("retrieval candidate document is malformed")
    passages = value.get("passages")
    if not isinstance(passages, list):
        raise ValueError("retrieval candidate document has no passages")
    parsed_passages: list[ScoredPassage] = []
    for scored in passages:
        if not isinstance(scored, dict):
            raise ValueError("retrieval scored passage is malformed")
        passage_value = scored.get("passage", scored)
        if not isinstance(passage_value, dict):
            raise ValueError("retrieval passage is malformed")
        required = {
            "passage_id",
            "docid",
            "ordinal",
            "start_char",
            "end_char",
            "text",
            "text_sha256",
        }
        if set(passage_value) != required or "score" not in scored:
            raise ValueError("retrieval passage schema is malformed")
        parsed_passages.append(
            ScoredPassage(
                passage=Passage(
                    passage_id=str(passage_value["passage_id"]),
                    docid=str(passage_value["docid"]),
                    ordinal=int(passage_value["ordinal"]),
                    start_char=int(passage_value["start_char"]),
                    end_char=int(passage_value["end_char"]),
                    text=str(passage_value["text"]),
                    text_sha256=str(passage_value["text_sha256"]),
                ),
                score=float(scored["score"]),
            )
        )
    return RankedDocument(
        docid=str(value["docid"]),
        score=float(value["score"]),
        passages=tuple(parsed_passages),
    )


def _write_rerank_output(
    config: Any,
    run_id: str,
    model_name: str,
    rows: tuple[tuple[str, str | QueryRecord, tuple[RankedDocument, ...]], ...],
    stats: tuple[dict[str, Any], ...],
) -> Path:
    """Persist doc IDs, scores, and condition metadata without private text."""

    output = (
        secure_artifact_root(config)
        / "reranking"
        / run_id
        / model_name.replace("/", "_")
        / "rankings.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if len(stats) != len(rows):
        raise ValueError("reranking stats must match query rows")
    payload = {
        "schema": "mast-reranking-v1",
        "run_id": run_id,
        "model": model_name,
        "records": [
            {
                "qid": qid,
                "condition": query.condition
                if isinstance(query, QueryRecord)
                else None,
                "stats": row_stats,
                "documents": [
                    {"docid": document.docid, "score": document.score}
                    for document in reranked
                ],
            }
            for (qid, query, reranked), row_stats in zip(rows, stats, strict=True)
        ],
    }
    output.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return output


@app.command("rerank")
def rerank_command(
    config: Annotated[Path, _CONFIG_OPTION],
    run_id: Annotated[str, typer.Option(..., "--run-id")],
    model: Annotated[str, typer.Option(..., "--model")],
) -> None:
    """Rerank exactly the fixed candidate set from one private retrieval run."""

    loaded = load_config(config)
    candidates = _load_rerank_run(loaded, run_id)
    reranker = QwenReranker.from_registry(model)
    reranked_rows: list[tuple[str, str | QueryRecord, tuple[RankedDocument, ...]]] = []
    stats: list[dict[str, Any]] = []
    for qid, query, documents in candidates:
        if len(documents) != loaded.rerank_unique_docs:
            raise ValueError(
                "retrieval candidate count does not match reranking budget "
                f"({len(documents)} != {loaded.rerank_unique_docs})"
            )
        reranked_rows.append((qid, query, rerank_documents(documents, reranker, query)))
        latest_stats = getattr(reranker, "last_stats", None)
        as_dict = getattr(latest_stats, "as_dict", None)
        stats.append(as_dict() if callable(as_dict) else {})
    output = _write_rerank_output(
        loaded,
        run_id,
        model,
        tuple(reranked_rows),
        tuple(stats),
    )
    typer.echo(
        f"rerank: model={model} run_id={run_id} queries={len(reranked_rows)} "
        f"candidate_documents={sum(len(row[2]) for row in reranked_rows)} "
        f"output={output}"
    )


@app.command("bm25")
def bm25_command(
    config: Annotated[Path, _CONFIG_OPTION],
    condition: Annotated[
        str,
        typer.Option(..., "--condition"),
    ],
    partition: Annotated[
        str,
        typer.Option("--partition"),
    ] = "development",
    shard: Annotated[str, typer.Option("--shard")] = "0000",
    tokens: Annotated[int, typer.Option("--tokens")] = 1024,
    canary: Annotated[str, _CANARY_OPTION] = "",
) -> None:
    """Run a deterministic lexical control over canonical private passages."""

    if condition not in {"native", "mt_en", "oracle_en"}:
        raise ValueError("condition must be native, mt_en, or oracle_en")
    loaded = load_config(config)
    source_manifest = _load_query_source_manifest(loaded)
    catalog = build_query_catalog(source_manifest, canary=canary)
    selected = _select_partition(catalog, loaded, partition)
    if condition == "native":
        queries = tuple(catalog.iter_condition("native", selected))
    elif condition == "oracle_en":
        queries = tuple(catalog.iter_condition("oracle_en", selected))
    else:
        manifest_path = (
            secure_artifact_root(loaded)
            / "translations"
            / partition
            / "translation-manifest.json"
        )
        manifest = read_translation_manifest(manifest_path)
        queries = tuple(iter_mt_queries(manifest, canary=canary, partition=selected))
    passage_path = (
        secure_artifact_root(loaded)
        / "passages"
        / f"shard-{shard}"
        / f"tokens-{tokens}.parquet"
    )
    passages = _load_private_passages(passage_path)
    index = BM25Index(passages)
    document_count = sum(
        len(
            bm25_documents(
                index,
                query,
                unique_documents=loaded.retrieved_unique_docs,
                max_passages=loaded.passages_per_document,
            )
        )
        for query in queries
    )
    label = index.condition_label(queries[0]) if queries else condition
    typer.echo(
        f"bm25: condition={label} partition={partition} "
        f"queries={len(queries)} document_rankings={document_count}"
    )


if __name__ == "__main__":
    app()
