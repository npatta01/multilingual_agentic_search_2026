"""Stage gates, configuration selection, and one-shot holdout protection."""

from __future__ import annotations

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


def _value(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def _successful(records: Iterable[Any], stage: str) -> bool:
    return any(
        str(_value(record, "stage", "")) == stage
        and (
            str(_value(record, "status", "")) in _SUCCESS
            or bool(_value(record, "success", False))
            or str(_value(record, "result", "")) in _SUCCESS
        )
        for record in records
    )


def assert_stage_ready(stage: str, completed_runs: Iterable[Any]) -> None:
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
    missing = [
        required
        for required in prerequisites
        if not _successful(records, required)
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
    return run_id


def require_holdout_lock(path: Path) -> str:
    """Fail closed when a caller tries to read holdout results too early."""

    if not Path(path).is_file():
        raise PermissionError("holdout lock is required before reading holdout results")
    return read_holdout_lock(path)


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
