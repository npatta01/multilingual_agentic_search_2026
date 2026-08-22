#!/usr/bin/env python3
"""Bound Issue #6 dstack cost and request explicit teardown."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

_DSTACK_COMMAND = "uvx --from dstack==0.20.29 dstack"
_DONE = frozenset({"done"})
_FAILED = frozenset({"failed", "terminated", "aborted"})
_CONTROL_PLANE_FAILURE_LIMIT = 3


def _write_events(path: Path, events: Sequence[Mapping[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            for event in events:
                handle.write(json.dumps(event, sort_keys=True, separators=(",", ":")))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _run_rows(payload: str, run_names: Sequence[str]) -> dict[str, tuple[str, float]]:
    try:
        value = json.loads(payload)
        runs = value["runs"]
        if not isinstance(runs, list):
            raise TypeError
        requested = set(run_names)
        result: dict[str, tuple[str, float]] = {}
        for row in runs:
            name = row["run_spec"]["run_name"]
            if name not in requested:
                continue
            if name in result:
                raise ValueError("duplicate run")
            status = row["status"]
            cost = float(row["cost"])
            if not isinstance(status, str) or cost < 0:
                raise TypeError
            result[name] = (status, cost)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("malformed_control_plane") from exc
    if set(result) != set(run_names):
        raise LookupError("missing_run")
    return result


def watch_runs(
    run_names: Sequence[str],
    *,
    global_cap_usd: float,
    prior_cost_usd: float,
    deadline_epoch: float,
    output_path: Path,
    ps: Callable[[], str],
    stop: Callable[[str], None],
    now: Callable[[], float] = time.time,
    sleeper: Callable[[float], None] = time.sleep,
    poll_seconds: float = 30.0,
) -> int:
    """Poll named runs until success or a bounded stopping condition."""

    names = tuple(run_names)
    if (
        not names
        or len(set(names)) != len(names)
        or any(not name for name in names)
        or global_cap_usd <= 0
        or prior_cost_usd < 0
        or prior_cost_usd >= global_cap_usd
        or deadline_epoch <= 0
        or poll_seconds <= 0
    ):
        raise ValueError("watchdog arguments are invalid")
    events: list[dict[str, Any]] = []
    stopped: set[str] = set()
    consecutive_control_plane_failures = 0

    def stop_all() -> None:
        for name in names:
            if name not in stopped:
                try:
                    stop(name)
                finally:
                    stopped.add(name)

    while True:
        observed_at = now()
        try:
            rows = _run_rows(ps(), names)
        except LookupError:
            reason = "missing_run"
            rows = {}
        except (ValueError, RuntimeError):
            reason = "malformed_control_plane"
            rows = {}
        else:
            consecutive_control_plane_failures = 0
            current_cost = sum(cost for _status, cost in rows.values())
            total_cost = prior_cost_usd + current_cost
            statuses = {name: rows[name][0] for name in names}
            if total_cost >= global_cap_usd:
                reason = "cost_cap"
            elif observed_at >= deadline_epoch:
                reason = "deadline"
            elif any(status in _FAILED for status in statuses.values()):
                reason = "workload_failed"
            elif all(status in _DONE for status in statuses.values()):
                reason = "all_done"
            else:
                reason = "running"
            events.append(
                {
                    "observed_at_epoch": observed_at,
                    "reason": reason,
                    "statuses": statuses,
                    "run_cost_usd": current_cost,
                    "prior_cost_usd": prior_cost_usd,
                    "total_cost_usd": total_cost,
                    "global_cap_usd": global_cap_usd,
                }
            )
            _write_events(output_path, events)
            if reason == "running":
                sleeper(poll_seconds)
                continue
        if rows == {}:
            consecutive_control_plane_failures += 1
            if consecutive_control_plane_failures < _CONTROL_PLANE_FAILURE_LIMIT:
                events.append(
                    {
                        "observed_at_epoch": observed_at,
                        "reason": "control_plane_retry",
                        "statuses": {},
                        "prior_cost_usd": prior_cost_usd,
                        "global_cap_usd": global_cap_usd,
                        "consecutive_control_plane_failures": (
                            consecutive_control_plane_failures
                        ),
                    }
                )
                _write_events(output_path, events)
                sleeper(poll_seconds)
                continue
        if not events or events[-1].get("reason") != reason:
            events.append(
                {
                    "observed_at_epoch": observed_at,
                    "reason": reason,
                    "statuses": {},
                    "prior_cost_usd": prior_cost_usd,
                    "global_cap_usd": global_cap_usd,
                }
            )
            _write_events(output_path, events)
        stop_all()
        return 0 if reason == "all_done" else 1


def _commands(prefix: Sequence[str]) -> tuple[Callable[[], str], Callable[[str], None]]:
    def ps() -> str:
        completed = subprocess.run(
            [*prefix, "ps", "--all", "--format", "json"],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError("dstack ps failed")
        return completed.stdout

    def stop(run_name: str) -> None:
        subprocess.run(
            [*prefix, "stop", "-y", run_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    return ps, stop


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_names", nargs="+")
    parser.add_argument("--global-cap-usd", type=float, required=True)
    parser.add_argument("--prior-cost-usd", type=float, default=0.0)
    parser.add_argument("--deadline-epoch", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--dstack-command", default=_DSTACK_COMMAND)
    args = parser.parse_args()
    prefix = shlex.split(args.dstack_command)
    if not prefix:
        parser.error("dstack command is empty")
    ps, stop = _commands(prefix)
    try:
        result = watch_runs(
            args.run_names,
            global_cap_usd=args.global_cap_usd,
            prior_cost_usd=args.prior_cost_usd,
            deadline_epoch=args.deadline_epoch,
            output_path=args.output,
            ps=ps,
            stop=stop,
            poll_seconds=args.poll_seconds,
        )
    except KeyboardInterrupt:
        for name in args.run_names:
            stop(name)
        raise SystemExit(130) from None
    raise SystemExit(result)


if __name__ == "__main__":
    main()
