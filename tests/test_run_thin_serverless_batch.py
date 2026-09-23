from __future__ import annotations

import importlib.util
import json
import signal
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts/run_thin_serverless_batch.py"
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("thin_serverless_batch_runner", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
BATCH = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = BATCH
SPEC.loader.exec_module(BATCH)


class _SlowProcess:
    pid = 101

    def __init__(self) -> None:
        self.alive = True
        self.wait_calls: list[float | None] = []
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return None if self.alive else self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls.append(timeout)
        if timeout is not None and len(self.wait_calls) < 3:
            raise subprocess.TimeoutExpired("canary", timeout)
        self.alive = False
        self.returncode = -signal.SIGKILL
        return self.returncode


def test_stop_process_group_escalates_after_child_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _SlowProcess()
    killed: list[int] = []
    monkeypatch.setattr(
        BATCH.os,
        "killpg",
        lambda _pid, signum: killed.append(signum),
    )

    BATCH._stop_process_group(process, grace_seconds=2)

    assert killed == [signal.SIGINT, signal.SIGTERM, signal.SIGKILL]
    assert process.wait_calls == [2, 2, None]
    assert process.poll() == -signal.SIGKILL


def test_teardown_has_bounded_polling_and_restores_one_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, ...]] = []
    health = iter(
        [
            {"workers": {"initializing": 1}},
            {"workers": {"initializing": 0}},
        ]
    )

    def fake_command(*parts: str) -> dict[str, object]:
        calls.append(parts)
        if parts[2] == "health":
            return next(health)
        return {}

    monkeypatch.setattr(BATCH, "_command", fake_command)
    monkeypatch.setattr(BATCH.time, "sleep", lambda _seconds: None)

    BATCH._teardown("endpoint", timeout_seconds=2, poll_interval_seconds=1)

    assert calls == [
        (
            "runpodctl",
            "serverless",
            "update",
            "endpoint",
            "--workers-min",
            "0",
            "--workers-max",
            "0",
        ),
        ("runpodctl", "serverless", "health", "endpoint"),
        ("runpodctl", "serverless", "health", "endpoint"),
        (
            "runpodctl",
            "serverless",
            "update",
            "endpoint",
            "--workers-min",
            "0",
            "--workers-max",
            "1",
        ),
    ]


def test_teardown_does_not_treat_missing_workers_as_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, ...]] = []

    def fake_command(*parts: str) -> dict[str, object]:
        calls.append(parts)
        return {} if parts[2] == "health" else {}

    monkeypatch.setattr(BATCH, "_command", fake_command)
    monkeypatch.setattr(BATCH.time, "sleep", lambda _seconds: None)

    with pytest.raises(RuntimeError, match="did not reach zero workers"):
        BATCH._teardown("endpoint", timeout_seconds=2, poll_interval_seconds=1)

    assert sum(parts[2] == "health" for parts in calls) == 2
    assert not any(
        parts[2] == "update" and parts[-1] == "1" for parts in calls
    )


def test_signal_stops_child_then_tears_down_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    case_path = tmp_path / "de-1.json"
    case_path.write_text(
        json.dumps({"qid": "de-1", "language": "de", "question": "Frage"}),
        encoding="utf-8",
    )
    run_root = tmp_path / "runs"
    argv = [
        "run_thin_serverless_batch.py",
        "--cases-dir",
        str(tmp_path),
        "--run-root",
        str(run_root),
        "--qid",
        "de-1",
        "--endpoint-id",
        "endpoint",
        "--case-timeout-seconds",
        "60",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setenv("RUNPOD_API_KEY", "test-runpod")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter")
    monkeypatch.setattr(
        BATCH.ArtifactStore,
        "require_ignored_git_location",
        lambda _path: None,
    )

    calls: list[tuple[str, ...]] = []

    def fake_command(*parts: str) -> dict[str, object]:
        calls.append(parts)
        if parts[2] == "get":
            return {"workersMin": 0, "workersMax": 1}
        if parts[2] == "health":
            return {"workers": {"idle": 0}}
        return {}

    monkeypatch.setattr(BATCH, "_command", fake_command)
    killed: list[int] = []
    monkeypatch.setattr(
        BATCH.os,
        "killpg",
        lambda _pid, signum: killed.append(signum),
    )

    class _InterruptedProcess:
        pid = 202
        returncode = -signal.SIGINT

        def __init__(self) -> None:
            self.alive = True
            self.wait_count = 0

        def poll(self) -> int | None:
            return None if self.alive else self.returncode

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self.wait_count += 1
            if self.wait_count == 1:
                handler = signal.getsignal(signal.SIGTERM)
                assert callable(handler)
                handler(signal.SIGTERM, None)
            self.alive = False
            return self.returncode

    process = _InterruptedProcess()
    monkeypatch.setattr(BATCH.subprocess, "Popen", lambda *args, **kwargs: process)

    assert BATCH.main() == 128 + signal.SIGTERM
    assert killed == [signal.SIGINT]
    assert calls[-1][-1] == "1"
    assert any(parts[2] == "health" for parts in calls)
    assert "de-1" in capsys.readouterr().out
