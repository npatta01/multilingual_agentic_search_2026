"""Content-addressed measured stage workloads and one-shot holdout execution."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mast_retrieval.experiment import acquire_holdout_lock
from mast_retrieval.manifest import canonical_json

_FINAL_METRICS_SCHEMA = "mast-final_holdout-metrics-v1"
_WORKLOAD_SCHEMA = "mast-stage-workload-v2"
_PENDING_SCHEMA = "mast-final-holdout-pending-v1"
_BINDING_SCHEMA = "mast-final-holdout-binding-v1"
_DIGEST_KEYS = (
    "config_sha256",
    "source_manifest_sha256",
    "qid_partition_sha256",
)


def _digest(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a 64-character hexadecimal digest")
    if any(char not in "0123456789abcdef" for char in value.casefold()):
        raise ValueError(f"{name} must be a 64-character hexadecimal digest")
    return value


def _revision(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 40:
        raise ValueError(f"{name} must be an immutable model revision")
    if any(char not in "0123456789abcdef" for char in value.casefold()):
        raise ValueError(f"{name} must be an immutable model revision")
    return value


def _finite_positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return result


def _finite_numbers(value: Any, path: str = "metrics") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _finite_numbers(item, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _finite_numbers(item, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} must contain only finite numbers")


def _validate_provenance(
    provenance: Mapping[str, Any], *, stage: str | None = None
) -> dict[str, Any]:
    result = dict(provenance)
    for key in _DIGEST_KEYS:
        result[key] = _digest(result.get(key), key)
    for key in ("index_sha256", "candidate_sha256"):
        value = result.get(key, "not-applicable")
        if value != "not-applicable":
            result[key] = _digest(value, key)
        else:
            result[key] = value
    if "sample_manifest_sha256" in result:
        result["sample_manifest_sha256"] = _digest(
            result["sample_manifest_sha256"], "sample_manifest_sha256"
        )
    if stage == "performance_sample" and "sample_manifest_sha256" not in result:
        raise ValueError(
            "performance_sample provenance requires sample_manifest_sha256"
        )
    if stage in {"shard_screen", "full_dev"}:
        for key in ("index_sha256", "candidate_sha256"):
            if result.get(key) == "not-applicable":
                raise ValueError(f"{stage} provenance requires {key}")
    result["model_revision"] = _revision(result.get("model_revision"), "model_revision")
    result["tokenizer_revision"] = _revision(
        result.get("tokenizer_revision"), "tokenizer_revision"
    )
    if "reranker_revision" in result:
        result["reranker_revision"] = _revision(
            result["reranker_revision"], "reranker_revision"
        )
    container = result.get("container_digest")
    if not isinstance(container, str) or not container.startswith("sha256:"):
        raise ValueError("container_digest must be an immutable sha256 digest")
    _digest(container.removeprefix("sha256:"), "container_digest")
    upstream = result.get("upstream_manifest_ids")
    if not isinstance(upstream, (tuple, list)) or any(
        not isinstance(item, str) or not item for item in upstream
    ):
        raise ValueError("upstream_manifest_ids must be a non-empty ID list")
    result["upstream_manifest_ids"] = tuple(upstream)
    return result


def validate_workload_provenance(
    stage: str, provenance: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate and normalize the provenance contract for a measured stage."""

    checked = _validate_provenance(provenance, stage=stage)
    if canonical_json(checked) != canonical_json(provenance):
        raise ValueError(f"{stage} workload provenance is not normalized")
    return checked


def _finite_nonnegative(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return result


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{name} must be a non-empty object")
    return value


def validate_workload_result(stage: str, result: Any) -> None:
    """Validate the semantic result contract for one measured stage."""

    body = _require_mapping(result, f"{stage} result")
    expected_schema = (
        "mast-performance-sample-v2"
        if stage == "performance_sample"
        else f"mast-{stage}-result-v1"
    )
    if body.get("schema") != expected_schema:
        raise ValueError(f"{stage} result schema is invalid")
    if stage == "performance_sample":
        _positive_int(body.get("sample_size"), "performance_sample sample_size")
        for key in (
            "strata",
            "token_count",
            "embedding",
            "reranking",
            "peak_memory_bytes",
        ):
            _require_mapping(body.get(key), f"performance_sample {key}")
        token_count = _require_mapping(
            body["token_count"], "performance_sample token_count"
        )
        for key in ("total", "p50", "p95", "maximum"):
            _finite_nonnegative(
                token_count.get(key), f"performance_sample token_count.{key}"
            )
        chunks = body.get("chunk_configs")
        if not isinstance(chunks, list) or not chunks:
            raise ValueError("performance_sample chunk_configs must be non-empty")
        for chunk in chunks:
            chunk_map = _require_mapping(chunk, "performance_sample chunk config")
            _positive_int(chunk_map.get("tokens"), "performance_sample chunk tokens")
            _positive_int(chunk_map.get("overlap"), "performance_sample chunk overlap")
            _positive_int(
                chunk_map.get("passage_count"), "performance_sample passage_count"
            )
            _finite_nonnegative(
                chunk_map.get("elapsed_seconds"),
                "performance_sample chunk elapsed_seconds",
            )
        for name, values in (
            ("embedding", body["embedding"]),
            ("reranking", body["reranking"]),
        ):
            values_map = _require_mapping(values, f"performance_sample {name}")
            for key in values_map:
                if key.endswith("seconds") or key.endswith("per_second"):
                    _finite_nonnegative(
                        values_map[key], f"performance_sample {name}.{key}"
                    )
        for key in ("rss", "cuda_allocated"):
            _finite_nonnegative(
                _require_mapping(
                    body["peak_memory_bytes"], "performance_sample peak_memory_bytes"
                ).get(key),
                f"performance_sample peak_memory_bytes.{key}",
            )
    elif stage == "shard_screen":
        if body.get("corpus_scope") != "shard":
            raise ValueError("shard_screen result corpus_scope must be shard")
        if not isinstance(body.get("shard_id"), str) or not body["shard_id"]:
            raise ValueError("shard_screen result shard_id is required")
        _positive_int(
            body.get("candidate_documents"), "shard_screen candidate_documents"
        )
        _positive_int(body.get("passage_rows"), "shard_screen passage_rows")
        _require_mapping(body.get("coverage"), "shard_screen coverage")
        _require_mapping(body.get("metrics"), "shard_screen metrics")
    elif stage == "full_dev":
        if body.get("corpus_scope") != "full_corpus":
            raise ValueError("full_dev result corpus_scope must be full_corpus")
        _positive_int(body.get("candidate_documents"), "full_dev candidate_documents")
        _positive_int(body.get("passage_rows"), "full_dev passage_rows")
        conditions = body.get("query_conditions")
        if not isinstance(conditions, list) or not conditions:
            raise ValueError("full_dev result query_conditions must be non-empty")
        if any(not isinstance(condition, str) for condition in conditions):
            raise ValueError("full_dev result query_conditions are malformed")
        _require_mapping(body.get("coverage"), "full_dev coverage")
        _require_mapping(body.get("metrics"), "full_dev metrics")
    elif stage == "final_holdout":
        metrics = body
        _require_mapping(metrics.get("coverage"), "final_holdout coverage")
        for key in ("recall_at_10", "recall_at_50", "ndcg_at_10"):
            _finite_nonnegative(metrics.get(key), f"final_holdout metrics.{key}")
    else:
        raise ValueError(f"unsupported semantic workload stage: {stage}")


def _exclusive_write(path: Path, payload: Any) -> None:
    data = canonical_json(payload) + b"\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def write_measured_workload(
    *,
    root: Path,
    stage: str,
    provenance: Mapping[str, Any],
    metrics: Mapping[str, Any],
    work_seconds: float,
    gpu_hours: float,
    cost_usd: float,
) -> dict[str, Any]:
    """Write one immutable workload directory and its checksummed metrics."""

    checked_provenance = _validate_provenance(provenance, stage=stage)
    if (
        not isinstance(metrics, Mapping)
        or metrics.get("schema") != f"mast-{stage}-metrics-v1"
    ):
        raise ValueError("workload metrics schema does not match its stage")
    if canonical_json(metrics.get("provenance")) != canonical_json(checked_provenance):
        raise ValueError("workload metrics provenance does not match workload")
    _finite_numbers(metrics)
    result_key = "metrics" if stage == "final_holdout" else "result"
    validate_workload_result(stage, metrics.get(result_key))
    checked_work_seconds = _finite_positive(work_seconds, "work_seconds")
    checked_gpu_hours = _finite_positive(gpu_hours, "gpu_hours")
    checked_cost_usd = _finite_positive(cost_usd, "cost_usd")
    metrics_bytes = canonical_json(metrics) + b"\n"
    metrics_sha256 = hashlib.sha256(metrics_bytes).hexdigest()
    workload_body = {
        "schema": _WORKLOAD_SCHEMA,
        "stage": stage,
        "status": "completed",
        "provenance": checked_provenance,
        "metrics_artifact": "metrics.json",
        "metrics_sha256": metrics_sha256,
        "work_seconds": checked_work_seconds,
        "gpu_hours": checked_gpu_hours,
        "cost_usd": checked_cost_usd,
    }
    workload_id = hashlib.sha256(canonical_json(workload_body)).hexdigest()
    workload_dir = root / "runs" / "workloads" / stage / workload_id
    workload_dir.mkdir(parents=True, exist_ok=False)
    try:
        _exclusive_write(workload_dir / "metrics.json", metrics)
        _exclusive_write(
            workload_dir / "workload-result.json",
            {**workload_body, "workload_id": workload_id},
        )
    except BaseException:
        shutil.rmtree(workload_dir, ignore_errors=True)
        raise
    return {
        "workload_id": workload_id,
        "workload_dir": workload_dir,
        "workload_path": workload_dir / "workload-result.json",
        "metrics_path": workload_dir / "metrics.json",
        "metrics_sha256": metrics_sha256,
        "work_seconds": checked_work_seconds,
        "gpu_hours": checked_gpu_hours,
        "cost_usd": checked_cost_usd,
    }


def execute_final_holdout(
    *,
    root: Path,
    config_sha256: str,
    source_manifest_sha256: str,
    qid_partition_sha256: str,
    selected_config_id: str,
    selection_id: str,
    selected_full_dev_run_id: str,
    model_revision: str,
    tokenizer_revision: str,
    container_digest: str,
    upstream_manifest_ids: Sequence[str],
    read_and_execute: Callable[[], Mapping[str, Any]],
    index_sha256: str = "not-applicable",
    candidate_sha256: str = "not-applicable",
) -> dict[str, Any]:
    """Lock, execute, and atomically finalize exactly one holdout workload.

    ``read_and_execute`` is called only after the exclusive lock exists.  It is
    the only callback allowed to read holdout data.  A failed callback removes
    the unconsumed lock and partial workload directory so a retry can acquire
    a fresh lock; a finalized result prevents any second invocation.
    """

    provenance = _validate_provenance(
        {
            "config_sha256": config_sha256,
            "source_manifest_sha256": source_manifest_sha256,
            "qid_partition_sha256": qid_partition_sha256,
            "selected_config_id": selected_config_id,
            "selection_id": selection_id,
            "selected_full_dev_run_id": selected_full_dev_run_id,
            "model_revision": model_revision,
            "tokenizer_revision": tokenizer_revision,
            "container_digest": container_digest,
            "upstream_manifest_ids": tuple(upstream_manifest_ids),
            "index_sha256": index_sha256,
            "candidate_sha256": candidate_sha256,
        },
        stage="final_holdout",
    )
    planned_run_id = hashlib.sha256(canonical_json(provenance)).hexdigest()
    result_root = root / "reports" / "final_holdout"
    lock_path = root / "holdout.lock"
    acquire_holdout_lock(
        lock_path,
        planned_run_id,
        selected_config_id=selected_config_id,
        result_path=result_root,
        selection_id=selection_id,
        selected_full_dev_run_id=selected_full_dev_run_id,
    )
    workload_dir: Path | None = None
    pending_path: Path | None = None
    try:
        raw = read_and_execute()
        if not isinstance(raw, Mapping) or raw.get("schema") != _FINAL_METRICS_SCHEMA:
            raise ValueError("final holdout producer returned the wrong metrics schema")
        returned_provenance = raw.get("provenance")
        if not isinstance(returned_provenance, Mapping):
            raise ValueError("final holdout metrics must include provenance")
        if canonical_json(returned_provenance) != canonical_json(provenance):
            raise ValueError(
                "final holdout metrics provenance does not match selection"
            )
        if not isinstance(raw.get("metrics"), Mapping) or not raw["metrics"]:
            raise ValueError(
                "final holdout metrics must contain a non-empty metrics object"
            )
        _finite_numbers(raw)
        work_seconds = _finite_positive(raw.get("work_seconds"), "work_seconds")
        gpu_hours = _finite_positive(raw.get("gpu_hours"), "gpu_hours")
        cost_usd = _finite_positive(raw.get("cost_usd"), "cost_usd")
        written = write_measured_workload(
            root=root,
            stage="final_holdout",
            provenance=provenance,
            metrics=raw,
            work_seconds=work_seconds,
            gpu_hours=gpu_hours,
            cost_usd=cost_usd,
        )
        workload_id = str(written["workload_id"])
        workload_dir = Path(written["workload_dir"])
        metrics_sha256 = str(written["metrics_sha256"])
        result_payload = {
            "schema": _PENDING_SCHEMA,
            "status": "workload_completed",
            "workload_id": workload_id,
            "metrics_sha256": metrics_sha256,
            "provenance": provenance,
        }
        result_root.mkdir(parents=True, exist_ok=True)
        pending_path = result_root / "holdout-pending.json"
        _exclusive_write(pending_path, result_payload)
        return {
            "workload_id": workload_id,
            "workload_dir": workload_dir,
            "pending_path": pending_path,
            "metrics_sha256": metrics_sha256,
        }
    except BaseException:
        if pending_path is not None:
            try:
                pending_path.unlink()
            except FileNotFoundError:
                pass
        if workload_dir is not None:
            shutil.rmtree(workload_dir, ignore_errors=True)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass
        raise


def bind_final_holdout_execution(
    *,
    root: Path,
    execution: Mapping[str, Any],
    run_manifest_path: Path,
    stage_record_path: Path,
    outer_run_id: str,
) -> dict[str, Any]:
    """Bind completed holdout work to the passed outer run transaction."""

    pending = Path(str(execution["pending_path"]))
    result_root = root / "reports" / "final_holdout"
    if not pending.is_file():
        raise ValueError("final holdout pending workload is missing")
    for artifact in (run_manifest_path, stage_record_path):
        try:
            Path(artifact).resolve().relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError("outer final holdout artifacts must be private") from exc
        if not Path(artifact).is_file():
            raise ValueError("outer final holdout artifact is missing")
    stage_payload = json.loads(Path(stage_record_path).read_text(encoding="utf-8"))
    if (
        not isinstance(stage_payload, Mapping)
        or stage_payload.get("stage") != "final_holdout"
        or stage_payload.get("status") != "passed"
        or stage_payload.get("run_id") != outer_run_id
    ):
        raise ValueError("final holdout stage record is not passed and bound")
    binding = {
        "schema": _BINDING_SCHEMA,
        "status": "ready_for_report",
        "pending_sha256": hashlib.sha256(pending.read_bytes()).hexdigest(),
        "workload_id": str(execution["workload_id"]),
        "outer_run_id": outer_run_id,
        "run_manifest": str(
            Path(run_manifest_path).resolve().relative_to(root.resolve())
        ),
        "run_manifest_sha256": hashlib.sha256(
            Path(run_manifest_path).read_bytes()
        ).hexdigest(),
        "stage_record": str(
            Path(stage_record_path).resolve().relative_to(root.resolve())
        ),
        "stage_record_sha256": hashlib.sha256(
            Path(stage_record_path).read_bytes()
        ).hexdigest(),
    }
    path = result_root / "holdout-stage-binding.json"
    _exclusive_write(path, binding)
    return {"binding_path": path, **binding}


def read_final_holdout_binding(root: Path) -> dict[str, Any]:
    """Validate the pending workload and passed outer run before reporting."""

    result_root = root / "reports" / "final_holdout"
    binding_path = result_root / "holdout-stage-binding.json"
    pending_path = result_root / "holdout-pending.json"
    try:
        binding = json.loads(binding_path.read_text(encoding="utf-8"))
        pending = json.loads(pending_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("final holdout run-stage binding is required") from exc
    if not isinstance(binding, Mapping) or binding.get("schema") != _BINDING_SCHEMA:
        raise ValueError("final holdout run-stage binding is malformed")
    if not isinstance(pending, Mapping) or pending.get("schema") != _PENDING_SCHEMA:
        raise ValueError("final holdout pending workload is malformed")
    if binding.get("pending_sha256") != hashlib.sha256(
        pending_path.read_bytes()
    ).hexdigest():
        raise ValueError("final holdout pending workload checksum mismatch")
    if binding.get("workload_id") != pending.get("workload_id"):
        raise ValueError("final holdout pending workload identity mismatch")
    workload_id = binding.get("workload_id")
    if not isinstance(workload_id, str) or len(workload_id) != 64:
        raise ValueError("final holdout workload identity is malformed")
    workload_dir = root / "runs" / "workloads" / "final_holdout" / workload_id
    workload_path = workload_dir / "workload-result.json"
    metrics_path = workload_dir / "metrics.json"
    if not workload_path.is_file() or not metrics_path.is_file():
        raise ValueError("final holdout immutable workload is missing")
    workload = json.loads(workload_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(workload, Mapping) or not isinstance(metrics, Mapping):
        raise ValueError("final holdout immutable workload is malformed")
    workload_body = dict(workload)
    workload_body.pop("workload_id", None)
    if (
        workload.get("schema") != _WORKLOAD_SCHEMA
        or workload.get("stage") != "final_holdout"
        or workload.get("status") != "completed"
        or hashlib.sha256(canonical_json(workload_body)).hexdigest() != workload_id
        or workload.get("metrics_sha256")
        != hashlib.sha256(metrics_path.read_bytes()).hexdigest()
        or pending.get("metrics_sha256") != workload.get("metrics_sha256")
    ):
        raise ValueError("final holdout immutable workload checksum mismatch")
    if (
        metrics.get("schema") != "mast-final_holdout-metrics-v1"
        or metrics.get("provenance") != pending.get("provenance")
    ):
        raise ValueError("final holdout immutable metrics provenance mismatch")
    validate_workload_result("final_holdout", metrics.get("metrics"))
    result: dict[str, Any] = dict(binding)
    for key in ("run_manifest", "stage_record"):
        path = (root / str(binding[key])).resolve()
        try:
            path.relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError(
                "final holdout outer artifact is outside private root"
            ) from exc
        digest_key = f"{key}_sha256"
        if not path.is_file() or hashlib.sha256(
            path.read_bytes()
        ).hexdigest() != binding[digest_key]:
            raise ValueError(f"final holdout {key} checksum mismatch")
        result[f"{key}_path"] = path
    stage_payload = json.loads(
        Path(result["stage_record_path"]).read_text(encoding="utf-8")
    )
    if (
        stage_payload.get("status") != "passed"
        or stage_payload.get("run_id") != binding.get("outer_run_id")
    ):
        raise ValueError("final holdout outer stage record is not passed")
    manifest_payload = json.loads(
        Path(result["run_manifest_path"]).read_text(encoding="utf-8")
    )
    if (
        manifest_payload.get("schema") != "mast-run-manifest-v1"
        or manifest_payload.get("run_id") != binding.get("outer_run_id")
    ):
        raise ValueError("final holdout outer run manifest is not bound")
    result["pending_path"] = pending_path
    return result


def abort_final_holdout_execution(root: Path, execution: Mapping[str, Any]) -> None:
    """Remove only an unbound holdout transaction so run-stage can retry."""

    for key in ("pending_path",):
        path = Path(str(execution[key]))
        try:
            path.unlink()
        except FileNotFoundError:
            pass
    shutil.rmtree(Path(str(execution["workload_dir"])), ignore_errors=True)
    try:
        (root / "holdout.lock").unlink()
    except FileNotFoundError:
        pass


__all__ = [
    "abort_final_holdout_execution",
    "bind_final_holdout_execution",
    "execute_final_holdout",
    "read_final_holdout_binding",
    "validate_workload_provenance",
    "validate_workload_result",
    "write_measured_workload",
]
