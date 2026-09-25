"""Command-line entry point for the retrieval pilot."""

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shlex
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any

import typer

from mast_retrieval.artifact_store import ArtifactStore
from mast_retrieval.bm25_artifact import (
    BM25ArtifactManifest,
    build_bm25_artifact,
    load_canonical_passages,
)
from mast_retrieval.chunking import (
    ChunkSpec,
    PassageChunker,
    passage_manifest_hash,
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
from mast_retrieval.embedding import embed_shards, load_validated_passages
from mast_retrieval.embedding_cache import (
    EmbeddingArtifactCache,
    EmbeddingCacheIdentity,
)
from mast_retrieval.experiment import (
    assert_stage_ready,
    claim_holdout_result,
    finalize_holdout_result,
    read_holdout_lock_record,
    read_selection_artifact,
    read_stage_record,
    validate_final_holdout,
    write_stage_record,
)
from mast_retrieval.full_index import (
    MAST_DOCUMENTS_BY_SHARD,
    load_shard_index_inputs,
)
from mast_retrieval.manifest import RunManifest, canonical_json, write_manifest
from mast_retrieval.models.hf_embedding import (
    load_embedding_model,
    load_model_registry,
    resolve_embedding_model_spec,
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
from mast_retrieval.research import (
    ResearchRunner,
    RetrievalBundleManifest,
    build_retrieval_bundle_from_cache_directory,
    restore_retrieval_bundle,
)
from mast_retrieval.serving.config import load_serving_config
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
from mast_retrieval.workloads import (
    abort_final_holdout_execution,
    bind_final_holdout_execution,
    execute_final_holdout,
    read_final_holdout_binding,
    validate_workload_provenance,
    validate_workload_result,
    write_measured_workload,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)
research_app = typer.Typer(add_completion=False, no_args_is_help=True)
serve_app = typer.Typer(add_completion=False, no_args_is_help=True)
app.add_typer(research_app, name="research")
app.add_typer(serve_app, name="serve")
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


@serve_app.command("build-release")
def serve_build_release_command(
    experiment_config: Annotated[
        Path,
        typer.Option("--experiment-config", exists=True, readable=True),
    ],
    serving_config: Annotated[
        Path,
        typer.Option("--serving-config", exists=True, readable=True),
    ],
    index_inputs: Annotated[
        Path,
        typer.Option("--index-inputs", exists=True, readable=True),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir")],
) -> None:
    """Build one validated serving release without printing private content."""

    from mast_retrieval.serving.release import build_serving_release

    experiment = load_config(experiment_config)
    source_manifest = _load_document_source_manifest(experiment)
    documents = tuple(iter_documents(source_manifest))
    manifest = build_serving_release(
        config=load_serving_config(serving_config),
        index_inputs=load_shard_index_inputs(index_inputs),
        documents=documents,
        output_dir=output_dir,
        expected_documents_by_shard=MAST_DOCUMENTS_BY_SHARD,
    )
    typer.echo(
        json.dumps(
            {
                "release_sha256": manifest.release_sha256,
                "total_bytes": sum(item.size for item in manifest.files),
                "total_documents": manifest.total_documents,
                "total_passages": manifest.total_passages,
                "vector_dimension": manifest.vector_dimension,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )


@research_app.command("preflight")
def research_preflight_command(
    config: Annotated[
        Path,
        typer.Option("--config", exists=True, readable=True),
    ],
    queries: Annotated[
        Path,
        typer.Option("--queries", exists=True, readable=True),
    ],
    run_dir: Annotated[Path, typer.Option("--run-dir")],
) -> None:
    """Freeze one research run without loading models or calling providers."""

    result = ResearchRunner.from_config(config).preflight(
        query_source=queries,
        run_dir=run_dir,
    )
    payload = {
        "schema": result.schema,
        "status": "preflight_passed",
        "run_id": result.run_id,
        "frozen_manifest_sha256": result.frozen_manifest_sha256,
        "config_sha256": result.config_sha256,
        "query_source_sha256": result.query_source_sha256,
        "selected_query_sha256": list(result.selected_query_sha256),
        "query_count": result.query_count,
        "maximum_reserved_cost_usd": result.maximum_reserved_cost_usd,
    }
    typer.echo(json.dumps(payload, sort_keys=True, separators=(",", ":")))


@research_app.command("run")
def research_run_command(
    config: Annotated[
        Path,
        typer.Option("--config", exists=True, readable=True),
    ],
    queries: Annotated[
        Path,
        typer.Option("--queries", exists=True, readable=True),
    ],
    run_dir: Annotated[Path, typer.Option("--run-dir")],
) -> None:
    """Execute or resume a matching preflighted research run."""

    result = ResearchRunner.from_config(config).run(
        query_source=queries,
        run_dir=run_dir,
    )
    payload = {
        "schema": result.schema,
        "status": "complete",
        "run_id": result.run_id,
        "frozen_manifest_sha256": result.frozen_manifest_sha256,
        "case_count": len(result.cases),
        "usage": {
            "provider_calls": result.usage.provider_calls,
            "cache_hits": result.usage.cache_hits,
            "prompt_tokens": result.usage.prompt_tokens,
            "completion_tokens": result.usage.completion_tokens,
            "latency_ms": result.usage.latency_ms,
            "cost_usd": result.usage.cost_usd,
            "searches": result.usage.searches,
            "documents": result.usage.documents,
        },
    }
    typer.echo(json.dumps(payload, sort_keys=True, separators=(",", ":")))


@research_app.command("summary")
def research_summary_command(
    run_dir: Annotated[
        Path,
        typer.Option("--run-dir", exists=True, file_okay=False, readable=True),
    ],
) -> None:
    """Print a completed or preflight summary without constructing runtimes."""

    completed = run_dir / "summary.json"
    source = completed if completed.is_file() else run_dir / "preflight-summary.json"
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("research summary is unavailable or invalid") from exc
    if not isinstance(payload, dict):
        raise ValueError("research summary must be a JSON object")
    typer.echo(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _bundle_summary(
    manifest: RetrievalBundleManifest, *, status: str
) -> dict[str, object]:
    return {
        "schema": manifest.schema,
        "status": status,
        "bundle_id": manifest.bundle_id,
        "shard_count": len(manifest.shards),
        "archive_bytes": sum(shard.size for shard in manifest.shards),
    }


def _bm25_summary(
    manifest: BM25ArtifactManifest, *, status: str
) -> dict[str, object]:
    return {
        "schema": manifest.schema,
        "status": status,
        "artifact_id": manifest.artifact_id,
        "passage_count": manifest.passage_count,
        "artifact_bytes": sum(member.size for member in manifest.members),
        "passage_order_sha256": manifest.passage_order_sha256,
    }


@research_app.command("bm25-build")
def research_bm25_build_command(
    index_inputs: Annotated[
        Path,
        typer.Option("--index-inputs", exists=True, readable=True),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir")],
) -> None:
    """Build a deterministic, validated BM25 artifact for every passage."""

    manifest = build_bm25_artifact(
        load_canonical_passages(index_inputs), output_dir
    )
    typer.echo(
        json.dumps(
            _bm25_summary(manifest, status="built"),
            sort_keys=True,
            separators=(",", ":"),
        )
    )


@research_app.command("bundle-build")
def research_bundle_build_command(
    index_inputs: Annotated[
        Path,
        typer.Option("--index-inputs", exists=True, readable=True),
    ],
    cache_root: Annotated[
        Path,
        typer.Option(
            "--cache-root",
            exists=True,
            file_okay=False,
            readable=True,
        ),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir")],
) -> None:
    """Build a deterministic private bundle from complete embedding caches."""

    manifest = build_retrieval_bundle_from_cache_directory(
        index_inputs_path=index_inputs,
        cache_root=cache_root,
        cache_namespace=os.getenv("MAST_CACHE_NAMESPACE", "mast-2026-v1"),
        output_dir=output_dir,
    )
    typer.echo(
        json.dumps(
            _bundle_summary(manifest, status="built"),
            sort_keys=True,
            separators=(",", ":"),
        )
    )


@research_app.command("bundle-restore")
def research_bundle_restore_command(
    bundle_dir: Annotated[
        Path,
        typer.Option(
            "--bundle-dir",
            exists=True,
            file_okay=False,
            readable=True,
        ),
    ],
    index_inputs: Annotated[
        Path,
        typer.Option("--index-inputs", exists=True, readable=True),
    ],
) -> None:
    """Restore a downloaded private bundle without remote or model access."""

    manifest = restore_retrieval_bundle(
        bundle_dir=bundle_dir,
        index_inputs_path=index_inputs,
    )
    typer.echo(
        json.dumps(
            _bundle_summary(manifest, status="restored"),
            sort_keys=True,
            separators=(",", ":"),
        )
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
    root: Path, *, required: bool, catalog_qids: set[int] | None = None
) -> tuple[list[str], list[str], str]:
    path = root / "qid-partition.json"
    if not path.is_file():
        path = root / "sources" / "qid-partition.json"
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
    if (
        payload.get("schema") != "mast-qid-partition-v1"
        or payload.get("seed") != "mast-2026-pilot-v1"
    ):
        raise ValueError("qid partition schema or seed is invalid")
    development = payload.get("development")
    holdout = payload.get("holdout")
    if (
        not isinstance(development, list)
        or not isinstance(holdout, list)
        or any(not isinstance(qid, int) for qid in development + holdout)
        or set(development) & set(holdout)
    ):
        raise ValueError("qid partition lists are malformed")
    if (
        len(development) != 30
        or len(holdout) != 20
        or len(set(development + holdout)) != 50
    ):
        raise ValueError(
            "qid partition must contain 30 development and 20 holdout qids"
        )
    if catalog_qids is None and required:
        catalog_qids = _load_validated_catalog_qids(root)
    if catalog_qids is not None and set(development + holdout) != catalog_qids:
        raise ValueError(
            "qid partition membership does not match the validated query catalog"
        )
    return (
        [str(qid) for qid in sorted(development)],
        [str(qid) for qid in sorted(holdout)],
        _file_sha256(path, required=True),
    )


def _load_validated_catalog_qids(root: Path) -> set[int]:
    """Load only validated query-catalog metadata, never query plaintext."""

    path = root / "sources" / "query-manifest.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            "validated query catalog metadata is required before stage execution"
        ) from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != "mast-query-manifest-v1"
    ):
        raise ValueError("validated query catalog metadata is malformed")
    raw_qids = payload.get("qids")
    raw_languages = payload.get("languages")
    rows = payload.get("rows")
    if (
        not isinstance(raw_qids, list)
        or not raw_qids
        or any(isinstance(qid, bool) or not isinstance(qid, int) for qid in raw_qids)
        or len(set(raw_qids)) != len(raw_qids)
        or not isinstance(raw_languages, list)
        or any(
            not isinstance(language, str) or not language for language in raw_languages
        )
        or not isinstance(rows, list)
    ):
        raise ValueError("validated query catalog metadata is malformed")
    qids = {int(qid) for qid in raw_qids}
    language_qids: dict[str, set[int]] = {language: set() for language in raw_languages}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("validated query catalog rows are malformed")
        language = row.get("language")
        qid = row.get("source_qid")
        if (
            not isinstance(language, str)
            or language not in language_qids
            or isinstance(qid, bool)
            or not isinstance(qid, int)
        ):
            raise ValueError("validated query catalog rows are malformed")
        language_qids[language].add(qid)
    if (
        len(qids) != 50
        or len(language_qids) != 21
        or any(values != qids for values in language_qids.values())
    ):
        raise ValueError(
            "validated query catalog must contain 21 languages sharing 50 qids"
        )
    return qids


def _expected_stage_population(
    root: Path,
    stage: str,
    development_qids: Sequence[str],
    holdout_qids: Sequence[str],
) -> tuple[dict[str, int], frozenset[tuple[str, str, str]]]:
    """Derive the exact completed evaluation rows from bound catalog metadata."""

    if stage not in {"full_dev", "final_holdout"}:
        raise ValueError("exact evaluation population applies only to completed stages")
    path = root / "sources" / "query-manifest.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("validated query catalog metadata is required") from exc
    _load_validated_catalog_qids(root)
    languages = payload.get("languages")
    if (
        not isinstance(languages, list)
        or languages.count("en") != 1
        or len(languages) != 21
    ):
        raise ValueError("completed stages require 20 native languages plus English")
    native_languages = tuple(
        sorted(language for language in languages if language != "en")
    )
    selected_qids = development_qids if stage == "full_dev" else holdout_qids
    expected = {
        (str(qid), language, condition)
        for qid in selected_qids
        for language in native_languages
        for condition in ("native", "mt_en")
    }
    expected.update((str(qid), "en", "oracle_en") for qid in selected_qids)
    qid_count = len(selected_qids)
    condition_rows = {
        "native": qid_count * len(native_languages),
        "mt_en": qid_count * len(native_languages),
        "oracle_en": qid_count,
    }
    return condition_rows, frozenset(expected)


def _reconcile_final_holdout_rows(
    rows: Sequence[Any],
    *,
    producer_metrics: Mapping[str, Any],
    expected_condition_rows: Mapping[str, int],
    expected_rows: frozenset[tuple[str, str, str]],
) -> None:
    """Bind producer population and numeric metric summaries to report rows."""

    actual_rows: list[tuple[str, str, str]] = []
    row_metrics: dict[str, list[float]] = {
        key: []
        for key in ("recall_at_10", "recall_at_50", "recall_at_100", "ndcg_at_10")
    }
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("final holdout producer row is malformed")
        qid = row.get("source_qid", row.get("qid"))
        if isinstance(qid, bool) or not str(qid).isdecimal():
            raise ValueError("final holdout producer qid is malformed")
        key = (str(int(str(qid))), str(row.get("language")), str(row.get("condition")))
        actual_rows.append(key)
        for metric_name in row_metrics:
            value = row.get(metric_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0
            ):
                raise ValueError(f"final holdout producer row {metric_name} is invalid")
            row_metrics[metric_name].append(float(value))
    if (
        len(actual_rows) != len(set(actual_rows))
        or frozenset(actual_rows) != expected_rows
    ):
        raise ValueError("final holdout report population does not match bound split")
    actual_condition_rows = {
        condition: sum(row[2] == condition for row in actual_rows)
        for condition in ("native", "mt_en", "oracle_en")
    }
    if actual_condition_rows != dict(expected_condition_rows):
        raise ValueError("final holdout report condition population is incomplete")
    coverage = producer_metrics.get("coverage")
    if not isinstance(coverage, Mapping) or coverage != {
        "query_rows": len(actual_rows),
        "finite_metric_rows": len(actual_rows),
        "fraction": 1.0,
    }:
        raise ValueError("final holdout producer coverage differs from report rows")
    if producer_metrics.get("condition_rows") != actual_condition_rows:
        raise ValueError(
            "final holdout producer condition counts differ from report rows"
        )
    for metric_name, values in row_metrics.items():
        summary = producer_metrics.get(metric_name)
        mean = sum(values) / len(values)
        if (
            isinstance(summary, bool)
            or not isinstance(summary, (int, float))
            or not math.isclose(float(summary), mean, rel_tol=0.0, abs_tol=1e-12)
        ):
            raise ValueError(
                f"final holdout producer {metric_name} differs from report rows"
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


def _ensure_finite_json(value: Any, path: str = "metrics") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _ensure_finite_json(item, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _ensure_finite_json(item, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} must contain only finite numbers")


def _workload_schema(stage: str) -> str:
    return f"mast-{stage}-metrics-v1"


def _load_completed_workload(
    root: Path,
    stage: str,
    *,
    workload_id: str | None = None,
    expected_provenance: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Require one immutable, measured, provenance-bound workload."""

    workload_root = root / "runs" / "workloads" / stage
    if workload_id is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", workload_id):
            raise ValueError("workload-id must be a 64-character content hash")
        candidates = [workload_root / workload_id]
    else:
        candidates = (
            sorted(
                path
                for path in workload_root.iterdir()
                if path.is_dir() and re.fullmatch(r"[0-9a-f]{64}", path.name)
            )
            if workload_root.is_dir()
            else []
        )
    candidates = [
        path for path in candidates if (path / "workload-result.json").is_file()
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"{stage} workload producer must create exactly one "
            "content-addressed result"
        )
    path = candidates[0] / "workload-result.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"completed {stage} workload artifact is required before run-stage"
        ) from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != "mast-stage-workload-v2"
    ):
        raise ValueError("stage workload artifact must use the v2 immutable schema")
    if payload.get("stage") != stage or payload.get("status") != "completed":
        raise ValueError("stage workload artifact is not completed for this stage")
    if payload.get("workload_id") != path.parent.name:
        raise ValueError("stage workload content hash does not match its directory")
    workload_body = dict(payload)
    workload_body.pop("workload_id", None)
    if hashlib.sha256(canonical_json(workload_body)).hexdigest() != path.parent.name:
        raise ValueError("stage workload content hash is invalid")
    metrics_value = payload.get("metrics_artifact", "metrics.json")
    metrics_sha256 = payload.get("metrics_sha256")
    if not isinstance(metrics_value, str) or not isinstance(metrics_sha256, str):
        raise ValueError("stage workload metrics artifact is missing")
    metrics = (path.parent / metrics_value).resolve()
    if Path(metrics_value).name != metrics_value:
        raise ValueError("stage workload metrics path must be a local artifact name")
    try:
        metrics.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(
            "stage workload metrics must be under the private root"
        ) from exc
    if not metrics.is_file() or _file_sha256(metrics) != metrics_sha256:
        raise ValueError("stage workload metrics checksum is invalid")
    try:
        metric_payload = json.loads(metrics.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("stage workload metrics are unreadable") from exc
    if (
        not isinstance(metric_payload, dict)
        or metric_payload.get("schema") != _workload_schema(stage)
        or not isinstance(metric_payload.get("provenance"), dict)
    ):
        raise ValueError("stage workload metrics schema or provenance is invalid")
    metric_body_key = "metrics" if stage == "final_holdout" else "result"
    _ensure_finite_json(payload, "workload")
    if not isinstance(metric_payload.get(metric_body_key), dict):
        raise ValueError(
            f"stage workload metrics must contain a {metric_body_key} object"
        )
    _ensure_finite_json(metric_payload)
    validate_workload_result(stage, metric_payload[metric_body_key])
    workload_provenance = payload.get("provenance")
    if not isinstance(workload_provenance, dict):
        raise ValueError("stage workload provenance is missing")
    validate_workload_provenance(stage, workload_provenance)
    if workload_provenance != metric_payload["provenance"]:
        raise ValueError("stage workload and metrics provenance differ")
    required_provenance = {
        "config_sha256",
        "source_manifest_sha256",
        "qid_partition_sha256",
        "model_revision",
        "tokenizer_revision",
        "container_digest",
        "upstream_manifest_ids",
        "index_sha256",
        "candidate_sha256",
    }
    if not required_provenance.issubset(workload_provenance):
        raise ValueError("stage workload provenance is incomplete")
    if expected_provenance is not None:
        for key, expected in expected_provenance.items():
            actual = workload_provenance.get(key)
            equivalent_sequence = (
                isinstance(actual, (list, tuple))
                and isinstance(expected, (list, tuple))
                and tuple(actual) == tuple(expected)
            )
            if actual != expected and not equivalent_sequence:
                raise ValueError(f"stage workload provenance mismatch: {key}")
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
        or not math.isfinite(float(work_seconds))
        or not math.isfinite(float(gpu_hours))
        or not math.isfinite(float(cost_usd))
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
    reranker_revision: Annotated[
        str | None,
        typer.Option(
            "--reranker-revision",
            help="Resolved reranker commit, or omit only for pre-reranking shard work.",
        ),
    ] = None,
    container_digest: Annotated[
        str | None,
        typer.Option("--container-digest", help="Immutable container digest."),
    ] = None,
    workload_id: Annotated[
        str | None,
        typer.Option("--workload-id", help="Content-addressed measured workload."),
    ] = None,
    holdout_command: Annotated[
        str | None,
        typer.Option(
            "--holdout-command",
            help="Private producer command for the one-shot holdout workload.",
        ),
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
    development_qids, holdout_qids, split_hash = _load_split_provenance(
        root, required=stage != "fixture"
    )
    expected_condition_rows: dict[str, int] | None = None
    if stage in {"full_dev", "final_holdout"}:
        expected_condition_rows, _expected_rows = _expected_stage_population(
            root, stage, development_qids, holdout_qids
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
    if stage in {"performance_sample", "full_dev", "final_holdout"}:
        if reranker_revision is None or not re.fullmatch(
            r"[0-9a-f]{40}", reranker_revision
        ):
            raise ValueError("resolved reranker provenance is required for this stage")
    elif stage == "shard_screen" and reranker_revision is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", reranker_revision):
            raise ValueError("reranker revision must be a resolved commit")
    if reranker_revision is not None:
        model_revisions["reranker"] = reranker_revision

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
    workload: dict[str, Any] | None = None
    workload_path: Path | None = None
    final_holdout_execution: dict[str, Any] | None = None
    chunk_grid = [list(pair) for pair in loaded.chunks]
    expected_index_hash = _file_sha256(
        root / "index" / "index.manifest.json",
        required=stage in {"shard_screen", "full_dev", "final_holdout"},
    )
    expected_candidate_hash = _file_sha256(
        root / "candidates" / "candidates.json",
        required=stage in {"shard_screen", "full_dev", "final_holdout"},
    )
    if stage == "final_holdout":
        if not holdout_command:
            raise ValueError(
                "final_holdout requires --holdout-command; no hand-authored "
                "workload is accepted"
            )
        assert selection is not None
        expected_provenance = {
            "config_sha256": config_hash,
            "source_manifest_sha256": source_manifest_hash,
            "qid_partition_sha256": split_hash,
            "model_revision": model_revision,
            "tokenizer_revision": tokenizer_revision,
            "container_digest": container_digest,
            "upstream_manifest_ids": list(upstream_ids),
            "index_sha256": expected_index_hash,
            "candidate_sha256": expected_candidate_hash,
            "reranker_revision": reranker_revision,
            "chunk_grid": chunk_grid,
            "selected_config_id": str(selection["selected_config_id"]),
            "selection_id": str(selection["selection_id"]),
            "selected_full_dev_run_id": str(selection["selected_run_id"]),
        }

        def run_holdout_command() -> Mapping[str, Any]:
            environment = os.environ.copy()
            environment.update(
                {
                    "MAST_HOLDOUT_LOCK": str(root / "holdout.lock"),
                    "MAST_HOLDOUT_ROOT": str(root),
                    "MAST_HOLDOUT_SELECTION_ID": str(selection["selection_id"]),
                    "MAST_HOLDOUT_ROWS": str(
                        root / "runs" / "final_holdout" / "rows.json"
                    ),
                }
            )
            completed_process = subprocess.run(
                shlex.split(holdout_command),
                cwd=root,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
            if completed_process.returncode != 0:
                raise RuntimeError("final holdout producer failed")
            try:
                result = json.loads(completed_process.stdout)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "final holdout producer must emit one JSON result"
                ) from exc
            if not isinstance(result, Mapping):
                raise ValueError("final holdout producer result must be an object")
            return result

        final_holdout_execution = execute_final_holdout(
            root=root,
            config_sha256=config_hash,
            source_manifest_sha256=source_manifest_hash,
            qid_partition_sha256=split_hash,
            selected_config_id=str(selection["selected_config_id"]),
            selection_id=str(selection["selection_id"]),
            selected_full_dev_run_id=str(selection["selected_run_id"]),
            model_revision=str(model_revision),
            tokenizer_revision=str(tokenizer_revision),
            container_digest=str(container_digest),
            upstream_manifest_ids=upstream_ids,
            index_sha256=expected_index_hash,
            candidate_sha256=expected_candidate_hash,
            reranker_revision=reranker_revision,
            chunk_grid=chunk_grid,
            producer_rows_path=root / "runs" / "final_holdout" / "rows.json",
            expected_condition_rows=expected_condition_rows,
            read_and_execute=run_holdout_command,
        )
        workload, workload_path = _load_completed_workload(
            root,
            stage,
            workload_id=str(final_holdout_execution["workload_id"]),
            expected_provenance=expected_provenance,
        )
    elif stage not in {"fixture"}:
        expected_provenance = {
            "config_sha256": config_hash,
            "source_manifest_sha256": source_manifest_hash,
            "qid_partition_sha256": split_hash,
            "model_revision": model_revision,
            "tokenizer_revision": tokenizer_revision,
            "container_digest": container_digest,
            "upstream_manifest_ids": list(upstream_ids),
            "index_sha256": expected_index_hash,
            "candidate_sha256": expected_candidate_hash,
            "reranker_revision": (
                reranker_revision if reranker_revision is not None else "not-applicable"
            ),
            "chunk_grid": chunk_grid,
        }
        if stage == "performance_sample":
            expected_provenance["sample_manifest_sha256"] = _file_sha256(
                root / "sources" / "performance-sample-input.json",
                required=True,
            )
        workload, workload_path = _load_completed_workload(
            root,
            stage,
            workload_id=workload_id,
            expected_provenance=expected_provenance,
        )
        if stage == "full_dev":
            assert expected_condition_rows is not None
            metrics_path = Path(str(workload["metrics_artifact"]))
            metric_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            result = metric_payload["result"]
            expected_total = sum(expected_condition_rows.values())
            if result.get("condition_rows") != expected_condition_rows:
                raise ValueError("full_dev population does not match bound split")
            if result.get("coverage", {}).get("query_rows") != expected_total:
                raise ValueError("full_dev coverage does not match bound split")
    extra: dict[str, Any] = {
        "upstream_manifest_ids": list(upstream_ids),
        "source_manifest_sha256": source_manifest_hash,
        "qid_partition_sha256": split_hash,
        "index_sha256": expected_index_hash,
        "candidate_sha256": expected_candidate_hash,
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
    manifest_path: Path | None = None
    stage_record_path = run_root / "stage-record.json"
    try:
        manifest_path = write_manifest(run_root / "run-manifest.json", manifest)
        write_stage_record(
            stage_record_path,
            stage=stage,
            status="passed",
            config_sha256=config_hash,
            run_id=manifest.run_id,
            development_qids=development_qids,
            holdout_qids=holdout_qids,
            upstream_manifest_ids=upstream_ids,
        )
        if final_holdout_execution is not None:
            bind_final_holdout_execution(
                root=root,
                execution=final_holdout_execution,
                run_manifest_path=manifest_path,
                stage_record_path=stage_record_path,
                outer_run_id=manifest.run_id,
            )
    except BaseException:
        if final_holdout_execution is not None:
            abort_final_holdout_execution(root, final_holdout_execution)
        for artifact in (manifest_path, stage_record_path):
            if artifact is not None:
                try:
                    artifact.unlink()
                except FileNotFoundError:
                    pass
        raise
    assert manifest_path is not None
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
    final_binding: dict[str, Any] | None = None
    locked_run_id: str | None = None
    lock_record: dict[str, Any] | None = None
    completed = _read_stage_status(_private_stage_status(loaded))
    expected_condition_rows: dict[str, int] | None = None
    expected_rows: frozenset[tuple[str, str, str]] | None = None
    if stage == "final_holdout":
        development_qids, holdout_qids, _split_hash = _load_split_provenance(
            root, required=True
        )
        expected_condition_rows, expected_rows = _expected_stage_population(
            root, stage, development_qids, holdout_qids
        )
        canonical_destination = (root / "reports" / "final_holdout").resolve()
        if (canonical_destination / "holdout-result.json").exists():
            raise FileExistsError("final holdout already finalized")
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
        final_binding = read_final_holdout_binding(root)
    if stage == "final_holdout":
        assert final_binding is not None
        bound_rows_path = Path(final_binding["producer_rows_path"])
        if rows is not None and rows.resolve() != bound_rows_path.resolve():
            raise ValueError(
                "final holdout report must use the bound producer rows artifact"
            )
        input_path = bound_rows_path
    else:
        input_path = rows or (root / "runs" / stage / "rows.json")
    try:
        input_path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(
            "report input must be under the approved private root"
        ) from exc
    try:
        input_bytes = input_path.read_bytes()
        if stage == "final_holdout":
            assert final_binding is not None
            if hashlib.sha256(input_bytes).hexdigest() != str(
                final_binding["producer_rows_sha256"]
            ):
                raise ValueError("final holdout producer rows checksum mismatch")
        payload = json.loads(input_bytes)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("private metric rows artifact is required") from exc
    if isinstance(payload, dict):
        payload = payload.get("rows")
    if not isinstance(payload, list):
        raise ValueError("private metric rows artifact is malformed")
    if stage == "final_holdout":
        assert final_binding is not None
        assert expected_condition_rows is not None and expected_rows is not None
        _reconcile_final_holdout_rows(
            payload,
            producer_metrics=final_binding["workload_metrics"],
            expected_condition_rows=expected_condition_rows,
            expected_rows=expected_rows,
        )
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
            assert final_binding is not None
            if hashlib.sha256(input_path.read_bytes()).hexdigest() != str(
                final_binding["producer_rows_sha256"]
            ):
                raise ValueError("final holdout producer rows changed during reporting")
            finalize_holdout_result(
                claim,
                {
                    "json": paths["json"],
                    "parquet": paths["parquet"],
                    "markdown": markdown_path,
                    "run_manifest": final_binding["run_manifest_path"],
                    "stage_record": final_binding["stage_record_path"],
                    "holdout_stage_binding": final_binding["binding_path"],
                    "producer_rows": final_binding["producer_rows_path"],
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
        from transformers import AutoTokenizer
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
    root: Path,
    path: Path,
    *,
    corpus_text_hashes: Mapping[str, str],
    development_qrels: Mapping[str, set[str]],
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
        text_sha256 = value.get("text_sha256")
        label = value.get("relevance")
        if (
            not isinstance(docid, str)
            or not docid
            or not isinstance(text_value, str)
            or not text_value
            or not isinstance(text_sha256, str)
            or label not in {"positive", "distractor"}
            or docid in labels
        ):
            raise ValueError("performance sample document fields are invalid")
        if docid not in corpus_text_hashes:
            raise ValueError("performance sample docid is absent from the corpus")
        if text_sha256 != corpus_text_hashes[docid]:
            raise ValueError("performance sample text hash does not match corpus")
        expected_ids = development_qrels.get(str(label), set())
        if docid not in expected_ids:
            raise ValueError(
                "performance sample relevance label is not in development qrels"
            )
        documents.append(
            Document(docid=docid, text=text_value, url=str(value.get("url", "")))
        )
        labels[docid] = str(label)
    return tuple(documents), labels


def _load_performance_validation(
    config: object, development_qids: set[int]
) -> tuple[dict[str, str], dict[str, set[str]]]:
    """Build corpus hashes and positive/distractor qrel sets from private data."""

    source_manifest = _load_document_source_manifest(config)
    corpus_text_hashes = {
        document.docid: hashlib.sha256(document.text.encode("utf-8")).hexdigest()
        for document in iter_documents(source_manifest)
    }
    qrel_manifest = _load_query_source_manifest(config)
    qrel_files = qrel_manifest.files.get("qrels", ())
    positive: set[str] = set()
    for source in qrel_files:
        source_path = source.path if isinstance(source, SourceFile) else source
        if source_path.name not in {"qrel_evidence.txt", "qrel_golds.txt"}:
            continue
        for line in source_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) < 4 or int(fields[0]) not in development_qids:
                continue
            if int(fields[3]) > 0:
                positive.add(fields[2])
    return corpus_text_hashes, {
        "positive": positive,
        "distractor": set(corpus_text_hashes) - positive,
    }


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
    development_qids, _holdout_qids, _split_hash = _load_split_provenance(
        root, required=True
    )
    if gpu_rate_usd <= 0 or cost_cap_usd <= 0:
        raise ValueError("GPU rate and cost cap must be positive")
    corpus_text_hashes, development_qrels = _load_performance_validation(
        loaded, {int(qid) for qid in development_qids}
    )
    documents, labels = _load_performance_input(
        root,
        sample_manifest,
        corpus_text_hashes=corpus_text_hashes,
        development_qrels=development_qrels,
    )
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
    completed = _read_stage_status(_private_stage_status(loaded))
    upstream_ids = tuple(
        str(record["run_id"])
        for record in completed
        if str(record.get("stage", ""))
        in {"fixture", "performance_sample", "shard_screen", "full_dev"}
    )
    source_manifest_sha256 = _file_sha256(
        root / "sources" / "source-manifest.json", required=True
    )
    _development_qids, _holdout_qids, qid_partition_sha256 = _load_split_provenance(
        root, required=True
    )
    provenance = {
        "config_sha256": config_hash,
        "source_manifest_sha256": source_manifest_sha256,
        "qid_partition_sha256": qid_partition_sha256,
        "model_revision": str(adapter.model_revision),
        "tokenizer_revision": str(adapter.tokenizer_revision),
        "reranker_revision": str(reranker_adapter.model_revision),
        "container_digest": container_digest,
        "upstream_manifest_ids": list(upstream_ids),
        "index_sha256": "not-applicable",
        "candidate_sha256": "not-applicable",
        "sample_manifest_sha256": _file_sha256(sample_manifest, required=True),
        "chunk_grid": [list(pair) for pair in loaded.chunks],
    }
    metrics = {
        "schema": "mast-performance_sample-metrics-v1",
        "provenance": provenance,
        "result": result,
    }
    workload = write_measured_workload(
        root=root,
        stage="performance_sample",
        provenance=provenance,
        metrics=metrics,
        work_seconds=work_seconds,
        gpu_hours=gpu_hours,
        cost_usd=cost_usd,
    )
    workload_path = Path(workload["workload_path"])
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
    device: str = typer.Option(
        "cpu", "--device", help="Inference device: cpu or cuda."
    ),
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
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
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
    passages = load_validated_passages(passage_path)
    if passage_manifest_hash(passages) != passage_hash:
        raise ValueError("passage manifest hash mismatch")
    model_registry = load_model_registry()
    try:
        spec = resolve_embedding_model_spec(model, model_registry)
    except KeyError as exc:
        raise ValueError(f"unknown embedding model: {model}") from exc
    if spec.dimension is None or spec.max_input_tokens is None:
        raise ValueError("embedding cache requires declared model dimensions")
    source_manifest = _load_document_source_manifest(loaded)
    source_name = f"train-{shard_number:05d}-of-00007.parquet"
    sources = tuple(
        source
        for source in source_manifest.files.get("mast_corpus", ())
        if isinstance(source, SourceFile) and source.path.name == source_name
    )
    if len(sources) != 1 or not sources[0].sha256:
        raise ValueError("embedding cache requires one validated corpus shard")
    overlap = dict(loaded.chunks)[tokens]
    identity = EmbeddingCacheIdentity(
        corpus_id="mast-benchmark/100k-corpus-2026",
        corpus_revision=str(source_manifest.revisions["mast_corpus"]),
        shard=f"data/{source_name}",
        source_sha256=sources[0].sha256,
        passage_manifest_hash=passage_hash,
        chunker="semantic-text-splitter",
        chunker_version=importlib.metadata.version("semantic-text-splitter"),
        chunk_tokens=tokens,
        chunk_overlap=overlap,
        model_id=spec.model_id,
        model_revision=spec.revision,
        tokenizer_revision=spec.tokenizer_revision or spec.revision,
        query_instruction=spec.query_instruction,
        query_template=spec.query_template,
        document_prefix=spec.document_prefix,
        pooling=spec.pooling,
        normalize=spec.normalize,
        max_input_tokens=spec.max_input_tokens,
        inference_dtype=spec.inference_dtype,
        output_dtype="float32",
        dimension=spec.dimension,
        model_batch_size=spec.batch_size,
        artifact_batch_size=batch_size,
    )
    output = (
        secure_artifact_root(loaded)
        / "embeddings"
        / model.replace("/", "_")
        / f"shard-{shard}"
        / f"tokens-{tokens}"
    )
    cache = EmbeddingArtifactCache(ArtifactStore.from_env(), identity)
    had_local_manifest = (output / "embedding-manifest.json").is_file()
    restored = cache.restore(output)
    if had_local_manifest and restored is None:
        raise ValueError("local embedding output failed cache provenance validation")
    if restored is not None and restored.complete:
        cache_status = "hit"
        if had_local_manifest:
            cache.publish(restored)
            cache_status = "local"
        typer.echo(
            f"embedded shard={shard} tokens={tokens} rows={restored.total_rows} "
            f"batches={len(restored.batches)} cache={cache_status} "
            f"manifest={restored.path}"
        )
        return
    adapter = load_embedding_model(model, device=device)
    manifest = embed_shards(
        adapter,
        passages,
        output,
        batch_size=batch_size,
        passage_manifest_hash=passage_hash,
        inference_dtype=spec.inference_dtype,
        model_batch_size=spec.batch_size,
        on_checkpoint=cache.publish,
    )
    published = cache.publish(manifest)
    typer.echo(
        f"embedded shard={shard} tokens={tokens} rows={manifest.total_rows} "
        f"batches={len(manifest.batches)} cache="
        f"{'resume' if restored is not None else 'miss'} "
        f"published={str(published).lower()} identity={identity.fingerprint()} "
        f"manifest={manifest.path}"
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
    chunker = PassageChunker(tokenizer, spec)
    passages = tuple(
        passage
        for document in iter_documents(selected_manifest)
        for passage in chunker.chunk(document)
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
    device: Annotated[
        str,
        typer.Option(
            "--device",
            help="Inference device: auto, cpu, cuda (NVIDIA/ROCm), or mps.",
        ),
    ] = "auto",
    batch_size: Annotated[
        int | None,
        typer.Option(
            "--batch-size",
            min=1,
            help="Override the portable runtime default batch size.",
        ),
    ] = None,
) -> None:
    """Rerank exactly the fixed candidate set from one private retrieval run."""

    loaded = load_config(config)
    candidates = _load_rerank_run(loaded, run_id)
    runtime_options: dict[str, Any] = {
        "device": device,
        "length_bucketed": True,
    }
    if batch_size is not None:
        runtime_options["batch_size"] = batch_size
    reranker = QwenReranker.from_registry(model, **runtime_options)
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

    from mast_retrieval.lexical import BM25Index, bm25_documents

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
