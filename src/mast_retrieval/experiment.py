"""Stage gates, configuration selection, and one-shot holdout protection."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mast_retrieval.manifest import canonical_json

_STAGES = (
    "fixture",
    "performance_sample",
    "shard_screen",
    "full_dev",
    "final_holdout",
)
_SUCCESS = frozenset(
    {"passed", "success", "succeeded", "complete", "completed", "ok"}
)
_SELECTION_SCHEMA = "mast-selection-v1"
_STAGE_RECORD_SCHEMA = "mast-stage-record-v1"


def _value(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def _successful(
    records: Iterable[Any], stage: str, config_sha256: str | None = None
) -> bool:
    return any(
        str(_value(record, "stage", "")) == stage
        and (
            config_sha256 is None
            or str(_value(record, "config_sha256", "")) == config_sha256
        )
        and (
            str(_value(record, "status", "")) in _SUCCESS
            or bool(_value(record, "success", False))
            or str(_value(record, "result", "")) in _SUCCESS
        )
        for record in records
    )


def assert_stage_ready(
    stage: str,
    completed_runs: Iterable[Any],
    *,
    config_sha256: str | None = None,
) -> None:
    """Reject a stage until all prerequisite evidence is successful."""

    if stage not in _STAGES:
        raise ValueError(f"unknown experiment stage: {stage}")
    if isinstance(completed_runs, Mapping):
        records = tuple(
            {"stage": stage_name, **value}
            if isinstance(value, Mapping)
            else {"stage": stage_name, "status": value}
            for stage_name, value in completed_runs.items()
        )
    else:
        records = tuple(completed_runs)
    prerequisites = {
        "fixture": (),
        "performance_sample": ("fixture",),
        "shard_screen": ("fixture", "performance_sample"),
        "full_dev": ("fixture", "performance_sample", "shard_screen"),
        "final_holdout": (
            "fixture",
            "performance_sample",
            "shard_screen",
            "full_dev",
        ),
    }[stage]
    if config_sha256 is not None:
        stale = [
            required
            for required in prerequisites
            if any(
                str(_value(record, "stage", "")) == required
                and str(_value(record, "config_sha256", "")) != config_sha256
                for record in records
            )
        ]
        if stale:
            raise ValueError(
                f"stage record config hash mismatch for {', '.join(stale)}"
            )
        successful_by_stage: dict[str, Any] = {}
        for required in prerequisites:
            successful_by_stage[required] = next(
                (
                    record
                    for record in records
                    if str(_value(record, "stage", "")) == required
                    and str(_value(record, "config_sha256", "")) == config_sha256
                    and (
                        str(_value(record, "status", "")) in _SUCCESS
                        or bool(_value(record, "success", False))
                    )
                ),
                None,
            )
        for index, required in enumerate(prerequisites):
            current = successful_by_stage.get(required)
            if current is None or index == 0:
                continue
            upstream = _value(current, "upstream_manifest_ids")
            if upstream is None:
                continue
            previous_ids = {
                str(_value(successful_by_stage[item], "run_id", ""))
                for item in prerequisites[:index]
                if successful_by_stage.get(item) is not None
            }
            if not previous_ids.issubset({str(item) for item in upstream}):
                raise ValueError(f"stage record upstream chain mismatch for {required}")
    missing = [
        required
        for required in prerequisites
        if not _successful(records, required, config_sha256)
    ]
    if missing:
        raise ValueError(
            f"stage {stage} is gated; successful {', '.join(missing)} run(s) required"
        )


def stage_ready(stage: str, completed_runs: Iterable[Any]) -> bool:
    try:
        assert_stage_ready(stage, completed_runs)
    except ValueError:
        return False
    return True


def assert_holdout_allowed(stage: str) -> None:
    if stage != "final_holdout":
        raise ValueError("holdout is locked outside final_holdout stage")


def validate_final_holdout(stage: str, selected_configurations: Sequence[Any]) -> None:
    """Require exactly one selected full-corpus configuration for holdout."""

    assert_holdout_allowed(stage)
    if len(selected_configurations) != 1:
        raise ValueError("final holdout requires exactly one selected configuration")


def acquire_holdout_lock(
    path: Path,
    selected_run_id: str,
    *,
    selected_config_id: str | None = None,
    result_path: Path | None = None,
) -> Path:
    """Atomically reserve the holdout and record the selected final run ID.

    ``O_EXCL`` makes simultaneous workers fail closed.  A result path can be
    supplied by callers that use a separate result artifact; an existing
    result is treated as evidence that the one-shot evaluation already ran.
    """

    if not selected_run_id or not isinstance(selected_run_id, str):
        raise ValueError("selected final run ID is required")
    lock = Path(path)
    if result_path is not None and Path(result_path).exists():
        raise FileExistsError("holdout result already exists; refusing a second run")
    lock.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "mast-holdout-lock-v1",
        "selected_final_run_id": selected_run_id,
        "selected_run_id": selected_run_id,
        "selected_config_id": selected_config_id,
    }
    data = canonical_json(payload)
    try:
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            lock.unlink()
        except OSError:
            pass
        raise
    return lock


def read_holdout_lock(path: Path) -> str:
    return str(read_holdout_lock_record(path)["selected_final_run_id"])


def read_holdout_lock_record(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("holdout lock is unreadable") from exc
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema") != "mast-holdout-lock-v1"
    ):
        raise ValueError("invalid holdout lock")
    run_id = payload.get("selected_final_run_id", payload.get("selected_run_id"))
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("holdout lock has no selected final run ID")
    result = dict(payload)
    result["selected_final_run_id"] = run_id
    return result


def require_holdout_lock(path: Path) -> str:
    """Fail closed when a caller tries to read holdout results too early."""

    if not Path(path).is_file():
        raise PermissionError("holdout lock is required before reading holdout results")
    return read_holdout_lock(path)


def claim_holdout_result(
    lock_path: Path,
    result_dir: Path,
    *,
    selected_run_id: str,
    selected_config_id: str,
) -> Path:
    """Exclusively reserve final-result creation for the locked selection."""

    lock = read_holdout_lock_record(lock_path)
    if lock["selected_final_run_id"] != selected_run_id:
        raise ValueError("selected run does not match holdout lock")
    locked_config = lock.get("selected_config_id")
    if locked_config != selected_config_id:
        raise ValueError("selected config does not match holdout lock")
    result_root = Path(result_dir)
    result_root.mkdir(parents=True, exist_ok=True)
    claim = result_root / ".holdout-result.claim"
    payload = {
        "schema": "mast-holdout-result-claim-v1",
        "selected_final_run_id": selected_run_id,
        "selected_config_id": selected_config_id,
    }
    return _exclusive_json(claim, payload, already_message="already claimed")


def _exclusive_json(
    path: Path, payload: Mapping[str, Any], *, already_message: str
) -> Path:
    data = canonical_json(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise FileExistsError(f"holdout result {already_message}") from exc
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
    return path


def finalize_holdout_result(claim_path: Path, artifacts: Mapping[str, Path]) -> Path:
    """Atomically publish one immutable result marker after artifact writes."""

    claim = Path(claim_path)
    if not claim.is_file():
        raise ValueError("holdout result claim is required")
    checksums: dict[str, str] = {}
    for name, artifact in sorted(artifacts.items()):
        value = Path(artifact)
        if not value.is_file():
            raise ValueError(f"holdout artifact is missing: {name}")
        checksums[str(name)] = hashlib.sha256(value.read_bytes()).hexdigest()
    marker = claim.parent / "holdout-result.json"
    payload = {
        "schema": "mast-holdout-result-v1",
        "claim_sha256": hashlib.sha256(claim.read_bytes()).hexdigest(),
        "artifacts": checksums,
    }
    return _exclusive_json(marker, payload, already_message="already finalized")


def _recall(record: Any) -> float:
    for name in (
        "native_dev_recall",
        "native_evidence_recall",
        "evidence_recall",
        "recall",
        "metric",
    ):
        value = _value(record, name)
        if value is not None:
            return float(value)
    raise ValueError("selection run has no native development recall")


def _interval(record: Any, estimate: float) -> tuple[float, float]:
    for name in ("native_dev_recall_ci", "recall_ci", "ci", "interval"):
        value = _value(record, name)
        if value is not None:
            if isinstance(value, Mapping):
                lower = value.get("lower", value.get("low", estimate))
                upper = value.get("upper", value.get("high", estimate))
                return float(lower), float(upper)
            values = tuple(value)
            if len(values) == 2:
                return float(values[0]), float(values[1])
    lower = _value(record, "recall_lower")
    upper = _value(record, "recall_upper")
    if lower is not None and upper is not None:
        return float(lower), float(upper)
    return estimate, estimate


def _cost(record: Any) -> float:
    for name in ("cost_usd", "cost", "measured_cost_usd"):
        value = _value(record, name)
        if value is not None:
            return float(value)
    return float("inf")


def _latency(record: Any) -> float:
    for name in ("latency_ms", "measured_latency_ms", "latency"):
        value = _value(record, name)
        if value is not None:
            return float(value)
    seconds = _value(record, "latency_seconds")
    return float(seconds) * 1000 if seconds is not None else float("inf")


def _overlaps(first: tuple[float, float], second: tuple[float, float]) -> bool:
    return max(first[0], second[0]) <= min(first[1], second[1])


def _run_identifier(record: Any) -> str:
    value = _value(record, "run_id", _value(record, "config_id"))
    if not isinstance(value, str) or not value or any(char.isspace() for char in value):
        raise ValueError("selection run must have a bounded run/config identifier")
    if len(value) > 128:
        raise ValueError("selection run identifier is too long")
    return value


def write_selection_artifact(
    path: Path,
    runs: Sequence[Any],
    *,
    config_sha256: str,
    stage: str = "full_dev",
) -> Path:
    """Persist the deterministic frontier that final holdout must consume."""

    if stage != "full_dev":
        raise ValueError("selection artifacts must come from full_dev")
    if len(config_sha256) != 64:
        raise ValueError("selection config hash is malformed")
    selected = select_non_dominated(runs)
    candidates: list[dict[str, Any]] = []
    for run in selected:
        identifier = _run_identifier(run)
        candidates.append(
            {
                "run_id": str(_value(run, "run_id", identifier)),
                "config_id": str(_value(run, "config_id", identifier)),
                "condition": "native",
                "recall": _recall(run),
                "cost_usd": _cost(run),
                "latency_ms": _latency(run),
            }
        )
    payload: dict[str, Any] = {
        "schema": _SELECTION_SCHEMA,
        "stage": stage,
        "config_sha256": config_sha256,
        "selected": candidates,
    }
    payload["selection_id"] = hashlib.sha256(canonical_json(payload)).hexdigest()
    return _exclusive_json(Path(path), payload, already_message="already exists")


def read_selection_artifact(path: Path, *, config_sha256: str) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("selection artifact is unreadable") from exc
    if not isinstance(payload, Mapping) or payload.get("schema") != _SELECTION_SCHEMA:
        raise ValueError("invalid selection artifact")
    if payload.get("stage") != "full_dev":
        raise ValueError("selection artifact must be full_dev")
    if payload.get("config_sha256") != config_sha256:
        raise ValueError("selection config hash mismatch")
    body = dict(payload)
    selection_id = body.pop("selection_id", None)
    expected = hashlib.sha256(canonical_json(body)).hexdigest()
    if selection_id != expected:
        raise ValueError("selection artifact content hash mismatch")
    body["selection_id"] = selection_id
    selected = body.get("selected")
    if not isinstance(selected, list) or not all(
        isinstance(item, Mapping) for item in selected
    ):
        raise ValueError("selection artifact selected records are malformed")
    if len(selected) == 1:
        body["selected_config_id"] = str(selected[0].get("config_id", ""))
        body["selected_run_id"] = str(selected[0].get("run_id", ""))
    return body


def write_stage_record(
    path: Path,
    *,
    stage: str,
    status: str,
    config_sha256: str,
    run_id: str,
    development_qids: Sequence[str],
    holdout_qids: Sequence[str],
    upstream_manifest_ids: Sequence[str],
) -> Path:
    """Write an immutable stage record with exact split provenance."""

    if not config_sha256 or len(config_sha256) != 64:
        raise ValueError("stage config hash is malformed")
    development = tuple(sorted(str(qid) for qid in development_qids))
    holdout = tuple(sorted(str(qid) for qid in holdout_qids))
    if set(development) & set(holdout):
        raise ValueError("development and holdout qid lists overlap")
    payload: dict[str, Any] = {
        "schema": _STAGE_RECORD_SCHEMA,
        "stage": stage,
        "status": status,
        "config_sha256": config_sha256,
        "run_id": run_id,
        "development_qids": list(development),
        "holdout_qids": list(holdout),
        "development_qids_sha256": hashlib.sha256(
            canonical_json(list(development))
        ).hexdigest(),
        "holdout_qids_sha256": hashlib.sha256(
            canonical_json(list(holdout))
        ).hexdigest(),
        "upstream_manifest_ids": sorted(str(item) for item in upstream_manifest_ids),
    }
    payload["record_id"] = hashlib.sha256(canonical_json(payload)).hexdigest()
    return _exclusive_json(Path(path), payload, already_message="already exists")


def read_stage_record(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("stage record is unreadable") from exc
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema") != _STAGE_RECORD_SCHEMA
    ):
        raise ValueError("invalid stage record")
    body = dict(payload)
    record_id = body.pop("record_id", None)
    if record_id != hashlib.sha256(canonical_json(body)).hexdigest():
        raise ValueError("stage record content hash mismatch")
    for key in ("development_qids", "holdout_qids"):
        values = body.get(key)
        if not isinstance(values, list) or any(
            not isinstance(item, str) for item in values
        ):
            raise ValueError("stage record qid lists are malformed")
        hash_key = f"{key}_sha256"
        expected_hash = hashlib.sha256(canonical_json(values)).hexdigest()
        if body.get(hash_key) != expected_hash:
            raise ValueError(f"stage record qid hash mismatch: {key}")
    return body


def _dominates(first: Any, second: Any) -> bool:
    first_recall, second_recall = _recall(first), _recall(second)
    first_ci = _interval(first, first_recall)
    second_ci = _interval(second, second_recall)
    # If quality intervals overlap, the evidence does not justify dropping
    # either candidate even when point estimates differ.
    if _overlaps(first_ci, second_ci):
        return False
    first_cost, second_cost = _cost(first), _cost(second)
    first_latency, second_latency = _latency(first), _latency(second)
    no_worse = (
        first_recall >= second_recall
        and first_cost <= second_cost
        and first_latency <= second_latency
    )
    strict = (
        first_recall > second_recall
        or first_cost < second_cost
        or first_latency < second_latency
    )
    return no_worse and strict


def select_non_dominated(runs: Sequence[Any]) -> tuple[Any, ...]:
    """Return native-development candidates on the measured quality frontier.

    Oracle and MT diagnostic conditions never participate in selection.  Cost
    and latency are minimised; native evidence Recall is maximised.  A
    confidence-interval overlap preserves both candidates for review.
    """

    candidates = tuple(
        run
        for run in runs
        if str(
            _value(run, "condition", _value(run, "query_condition", "native"))
        )
        == "native"
        and str(_value(run, "partition", _value(run, "split", "development")))
        in {"development", "dev", "native_development"}
    )
    if not candidates:
        return ()
    selected: list[Any] = []
    for candidate in candidates:
        if any(
            _dominates(other, candidate)
            for other in candidates
            if other is not candidate
        ):
            continue
        selected.append(candidate)
    return tuple(selected)


# Explicit aliases make the gate easy to discover for CLI and batch callers.
require_stage = assert_stage_ready
lock_holdout = acquire_holdout_lock
stage_gate = assert_stage_ready
ensure_holdout_once = acquire_holdout_lock
