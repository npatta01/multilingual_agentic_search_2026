"""Content-addressed measured stage workloads and one-shot holdout execution."""

from __future__ import annotations

import hashlib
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
_RESULT_SCHEMA = "mast-final-holdout-result-v1"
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


def _validate_provenance(provenance: Mapping[str, Any]) -> dict[str, Any]:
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

    checked_provenance = _validate_provenance(provenance)
    if (
        not isinstance(metrics, Mapping)
        or metrics.get("schema") != f"mast-{stage}-metrics-v1"
    ):
        raise ValueError("workload metrics schema does not match its stage")
    if canonical_json(metrics.get("provenance")) != canonical_json(checked_provenance):
        raise ValueError("workload metrics provenance does not match workload")
    _finite_numbers(metrics)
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
        }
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
            "schema": _RESULT_SCHEMA,
            "status": "completed",
            "workload_id": workload_id,
            "metrics_sha256": metrics_sha256,
            "provenance": provenance,
        }
        result_root.mkdir(parents=True, exist_ok=True)
        _exclusive_write(result_root / "holdout-result.json", result_payload)
        return {
            "workload_id": workload_id,
            "workload_dir": workload_dir,
            "result_path": result_root / "holdout-result.json",
            "metrics_sha256": metrics_sha256,
        }
    except BaseException:
        if workload_dir is not None:
            shutil.rmtree(workload_dir, ignore_errors=True)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass
        raise


__all__ = ["execute_final_holdout", "write_measured_workload"]
