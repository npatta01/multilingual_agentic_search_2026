#!/usr/bin/env python3
"""Run a small, frozen set of consumed cases with shared spend and teardown."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from run_thin_serverless_canary import load_private_case

from mast_retrieval.artifact_store import ArtifactStore
from mast_retrieval.thin_config import DEFAULT_THIN_CONFIG_PATH, load_thin_config


def _command(*parts: str) -> dict[str, object]:
    result = subprocess.run(
        parts, check=True, capture_output=True, text=True, timeout=30
    )
    return json.loads(result.stdout)


def _spent(run_dir: Path, cap: float) -> float:
    for name in ("sanitized-summary.json", "failure.json"):
        path = run_dir / name
        if path.is_file():
            metrics = json.loads(path.read_text())["metrics"]
            amount = metrics.get("cost_usd")
            if (
                isinstance(amount, (int, float))
                and math.isfinite(amount)
                and amount >= 0
            ):
                return float(amount)
    return cap  # An interrupted request may have an unreported provider charge.


def _teardown(endpoint_id: str) -> None:
    _command(
        "runpodctl",
        "serverless",
        "update",
        endpoint_id,
        "--workers-min",
        "0",
        "--workers-max",
        "0",
    )
    for _ in range(20):
        health = _command("runpodctl", "serverless", "health", endpoint_id)
        workers = health.get("workers", {})
        if workers and all(int(value) == 0 for value in workers.values()):
            _command(
                "runpodctl",
                "serverless",
                "update",
                endpoint_id,
                "--workers-min",
                "0",
                "--workers-max",
                "1",
            )
            return
        time.sleep(5)
    raise RuntimeError("endpoint did not reach zero workers; ceiling remains zero")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--qid", action="append", required=True)
    parser.add_argument("--endpoint-id", required=True)
    parser.add_argument("--model-cap-usd", type=float, default=30.0)
    parser.add_argument("--case-cap-usd", type=float, default=6.0)
    parser.add_argument("--case-timeout-seconds", type=int, default=2100)
    parser.add_argument("--stage-timeout-seconds", type=int, default=14400)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(args.qid) != len(set(args.qid)):
        parser.error("duplicate qid")
    if (
        not math.isfinite(args.case_cap_usd)
        or not 0
        < args.case_cap_usd
        <= load_thin_config(DEFAULT_THIN_CONFIG_PATH).runtime.max_cost_usd
    ):
        parser.error("case cap exceeds configured maximum")
    if (
        not math.isfinite(args.model_cap_usd)
        or args.model_cap_usd <= 0
        or args.case_timeout_seconds <= 0
        or args.stage_timeout_seconds <= 0
    ):
        parser.error("budget and deadlines must be positive")
    ArtifactStore.require_ignored_git_location(args.run_root.resolve(strict=False))
    inputs = {qid: args.cases_dir / f"{qid}.json" for qid in args.qid}
    for qid, path in inputs.items():
        if load_private_case(path).qid != qid:
            parser.error(f"case ID mismatch: {qid}")
    config_hash = hashlib.sha256(DEFAULT_THIN_CONFIG_PATH.read_bytes()).hexdigest()
    args.run_root.mkdir(parents=True, exist_ok=True)
    prior = [path for path in args.run_root.iterdir() if path.is_dir()]
    for path in prior:
        start = path / "start.json"
        if (
            not start.is_file()
            or json.loads(start.read_text()).get("config_sha256") != config_hash
        ):
            raise RuntimeError(
                f"missing or different frozen configuration: {path.name}"
            )
    spent = sum(_spent(path, args.case_cap_usd) for path in prior)
    pending = [qid for qid in args.qid if not (args.run_root / qid).exists()]
    print(
        json.dumps(
            {
                "pending": pending,
                "prior_model_usd": spent,
                "model_cap_usd": args.model_cap_usd,
            }
        )
    )
    if args.dry_run or not pending:
        return 0
    if not os.getenv("RUNPOD_API_KEY") or not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError("provider credentials are missing")
    endpoint = _command("runpodctl", "serverless", "get", args.endpoint_id)
    if endpoint.get("workersMax") != 1 or endpoint.get("workersMin") != 0:
        raise RuntimeError("endpoint must start at min=0, max=1")
    stage_started = time.monotonic()
    try:
        _command(
            "runpodctl",
            "serverless",
            "update",
            args.endpoint_id,
            "--workers-min",
            "1",
            "--workers-max",
            "1",
        )
        for qid in pending:
            remaining = args.model_cap_usd - spent
            if (
                remaining <= 0
                or time.monotonic() - stage_started >= args.stage_timeout_seconds
            ):
                break
            cap = min(args.case_cap_usd, remaining)
            run_dir = args.run_root / qid
            command = [
                sys.executable,
                str(Path(__file__).with_name("run_thin_serverless_canary.py")),
                "--case",
                str(inputs[qid]),
                "--run-dir",
                str(run_dir),
                "--endpoint-url",
                f"https://{args.endpoint_id}.api.runpod.ai",
                "--max-cost-usd",
                str(cap),
            ]
            with (
                (args.run_root / f"{qid}.stdout").open("w") as stdout,
                (args.run_root / f"{qid}.stderr").open("w") as stderr,
            ):
                process = subprocess.Popen(
                    command, stdout=stdout, stderr=stderr, start_new_session=True
                )
                try:
                    remaining_time = args.stage_timeout_seconds - (
                        time.monotonic() - stage_started
                    )
                    process.wait(
                        timeout=max(1, min(args.case_timeout_seconds, remaining_time))
                    )
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGINT)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                except BaseException:
                    os.killpg(process.pid, signal.SIGINT)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    raise
            charge = _spent(run_dir, cap)
            spent += charge
            outcome = {
                "qid": qid,
                "exit_code": process.returncode,
                "charged_usd": charge,
                "total_charged_usd": spent,
            }
            with (args.run_root / "supervisor.jsonl").open("a") as log:
                log.write(json.dumps(outcome, sort_keys=True) + "\n")
            print(json.dumps(outcome), flush=True)
            if process.returncode != 0:
                break
    finally:
        _teardown(args.endpoint_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
