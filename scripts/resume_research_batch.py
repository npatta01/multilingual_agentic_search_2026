#!/usr/bin/env python3
"""Retry a checkpointing research command without discarding completed cases."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path


def _case_count(run_dir: Path) -> int:
    return sum(path.is_file() for path in (run_dir / "cases").glob("*.json"))


def run_with_checkpoint_retries(
    command: Sequence[str],
    *,
    run_dir: Path,
    max_attempts: int,
    max_stagnant_attempts: int,
    retry_delay_seconds: float = 0.0,
) -> int:
    """Run until success or repeated failures stop making checkpoint progress."""

    if not command:
        raise ValueError("command is required")
    if type(max_attempts) is not int or max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer")
    if type(max_stagnant_attempts) is not int or max_stagnant_attempts <= 0:
        raise ValueError("max_stagnant_attempts must be a positive integer")
    if retry_delay_seconds < 0:
        raise ValueError("retry_delay_seconds must be non-negative")

    run_dir = Path(run_dir)
    stagnant_attempts = 0
    last_returncode = 1
    for attempt in range(1, max_attempts + 1):
        before = _case_count(run_dir)
        completed = subprocess.run(tuple(command), check=False)
        last_returncode = completed.returncode
        after = _case_count(run_dir)
        print(
            "checkpoint_retry "
            f"attempt={attempt} returncode={last_returncode} "
            f"cases_before={before} cases_after={after}",
            file=sys.stderr,
            flush=True,
        )
        if last_returncode == 0:
            return 0
        stagnant_attempts = 0 if after > before else stagnant_attempts + 1
        if stagnant_attempts >= max_stagnant_attempts:
            return last_returncode
        if attempt < max_attempts and retry_delay_seconds:
            time.sleep(retry_delay_seconds)
    return last_returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-attempts", type=int, default=12)
    parser.add_argument("--max-stagnant-attempts", type=int, default=3)
    parser.add_argument("--retry-delay-seconds", type=float, default=5.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = tuple(args.command)
    if command[:1] == ("--",):
        command = command[1:]
    return run_with_checkpoint_retries(
        command,
        run_dir=args.run_dir,
        max_attempts=args.max_attempts,
        max_stagnant_attempts=args.max_stagnant_attempts,
        retry_delay_seconds=args.retry_delay_seconds,
    )


if __name__ == "__main__":
    raise SystemExit(main())
