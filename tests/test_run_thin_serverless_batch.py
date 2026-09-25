from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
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


def test_cache_settings_are_checked_before_endpoint_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "MAST_HF_BUCKET_ID",
        "MAST_HF_BUCKET_VISIBILITY",
        "MAST_ARTIFACT_PREFIX",
        "MAST_CACHE_NAMESPACE",
    ):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="MAST_HF_BUCKET_ID"):
        BATCH._require_cache_environment()


def test_spent_accepts_zero_cost_and_keeps_cap_for_unusable_metrics(
    tmp_path: Path,
) -> None:
    zero_cost = tmp_path / "zero-cost"
    zero_cost.mkdir()
    (zero_cost / "failure.json").write_text(
        json.dumps({"metrics": {"provider_calls": 0, "cost_usd": 0.0}}),
        encoding="utf-8",
    )
    assert BATCH._spent(zero_cost, 6.0) == 0.0

    missing = tmp_path / "missing"
    assert BATCH._spent(missing, 6.0) == 6.0

    unreported = tmp_path / "unreported"
    unreported.mkdir()
    (unreported / "failure.json").write_text(
        json.dumps({"metrics": {"provider_calls": 0}}), encoding="utf-8"
    )
    assert BATCH._spent(unreported, 6.0) == 6.0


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
    monkeypatch.setenv("MAST_HF_BUCKET_ID", "test/bucket")
    monkeypatch.setenv("MAST_HF_BUCKET_VISIBILITY", "public")
    monkeypatch.setenv("MAST_ARTIFACT_PREFIX", "test")
    monkeypatch.setenv("MAST_CACHE_NAMESPACE", "test")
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


def test_spawned_child_receives_graceful_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the real fork/exec path; mocks cannot detect inherited masks."""

    (tmp_path / "de-1.json").write_text(
        json.dumps({"qid": "de-1", "language": "de", "question": "Frage"}),
        encoding="utf-8",
    )
    marker = tmp_path / "child-state"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_thin_serverless_batch.py",
            "--cases-dir",
            str(tmp_path),
            "--run-root",
            str(tmp_path / "runs"),
            "--qid",
            "de-1",
            "--endpoint-id",
            "endpoint",
        ],
    )
    monkeypatch.setenv("RUNPOD_API_KEY", "test-runpod")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter")
    monkeypatch.setenv("MAST_HF_BUCKET_ID", "test/bucket")
    monkeypatch.setenv("MAST_HF_BUCKET_VISIBILITY", "public")
    monkeypatch.setenv("MAST_ARTIFACT_PREFIX", "test")
    monkeypatch.setenv("MAST_CACHE_NAMESPACE", "test")
    monkeypatch.setattr(
        BATCH.ArtifactStore, "require_ignored_git_location", lambda _path: None
    )

    def fake_command(*parts: str) -> dict[str, object]:
        if parts[2] == "get":
            return {"workersMin": 0, "workersMax": 1}
        if parts[2] == "health":
            return {"workers": {"idle": 0}}
        return {}

    monkeypatch.setattr(BATCH, "_command", fake_command)
    real_popen = subprocess.Popen
    child_code = (
        "import pathlib, signal, sys, time\n"
        "marker = pathlib.Path(sys.argv[1])\n"
        "def stop(_signal, _frame):\n"
        "    marker.write_text('interrupted')\n"
        "    raise SystemExit(0)\n"
        "signal.signal(signal.SIGINT, stop)\n"
        "marker.write_text('ready')\n"
        "while True: time.sleep(0.1)\n"
    )

    def launch(_command: object, **kwargs: object) -> subprocess.Popen[object]:
        process = real_popen(
            [sys.executable, "-u", "-c", child_code, str(marker)], **kwargs
        )
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.read_text() == "ready"
        # Interrupt during Popen registration, before active_process is set.
        os.kill(os.getpid(), signal.SIGTERM)
        return process

    monkeypatch.setattr(BATCH.subprocess, "Popen", launch)

    assert BATCH.main() == 128 + signal.SIGTERM
    assert marker.read_text() == "interrupted"
