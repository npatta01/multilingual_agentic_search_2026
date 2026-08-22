from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest


def _script() -> ModuleType:
    path = Path("scripts/watch_issue6_runs.py")
    spec = importlib.util.spec_from_file_location("watch_issue6_runs", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _payload(*rows: tuple[str, str, float]) -> str:
    return json.dumps(
        {
            "project": "main",
            "runs": [
                {
                    "run_spec": {"run_name": name},
                    "status": status,
                    "cost": cost,
                }
                for name, status, cost in rows
            ],
        }
    )


class FakeCommands:
    def __init__(self, snapshots: list[str]) -> None:
        self.snapshots = iter(snapshots)
        self.stops: list[str] = []
        self.ps_calls = 0

    def ps(self) -> str:
        self.ps_calls += 1
        return next(self.snapshots)

    def stop(self, run_name: str) -> None:
        self.stops.append(run_name)


def test_success_sums_cost_and_stops_each_terminal_run_once(tmp_path: Path) -> None:
    module = _script()
    commands = FakeCommands(
        [
            _payload(("stage", "running", 1.0), ("fanout", "running", 2.0)),
            _payload(("stage", "done", 1.5), ("fanout", "done", 3.0)),
        ]
    )

    result = module.watch_runs(
        ("stage", "fanout"),
        global_cap_usd=10.0,
        prior_cost_usd=0.5,
        deadline_epoch=100.0,
        output_path=tmp_path / "watch.jsonl",
        ps=commands.ps,
        stop=commands.stop,
        now=lambda: 50.0,
        sleeper=lambda _seconds: None,
        poll_seconds=0.01,
    )

    assert result == 0
    assert commands.stops == ["stage", "fanout"]
    rows = [
        json.loads(line)
        for line in (tmp_path / "watch.jsonl").read_text().splitlines()
    ]
    assert rows[-1]["reason"] == "all_done"
    assert rows[-1]["total_cost_usd"] == 5.0


@pytest.mark.parametrize(
    ("snapshot", "now", "cap", "reason"),
    [
        (_payload(("one", "failed", 1.0)), 1.0, 10.0, "workload_failed"),
        (_payload(("one", "running", 4.1)), 1.0, 4.0, "cost_cap"),
        (_payload(("one", "running", 1.0)), 11.0, 10.0, "deadline"),
    ],
)
def test_failure_or_limit_stops_and_exits_nonzero(
    tmp_path: Path,
    snapshot: str,
    now: float,
    cap: float,
    reason: str,
) -> None:
    module = _script()
    commands = FakeCommands([snapshot])

    result = module.watch_runs(
        ("one",),
        global_cap_usd=cap,
        prior_cost_usd=0.0,
        deadline_epoch=10.0,
        output_path=tmp_path / "watch.jsonl",
        ps=commands.ps,
        stop=commands.stop,
        now=lambda: now,
        sleeper=lambda _seconds: None,
        poll_seconds=0.01,
    )

    assert result == 1
    assert commands.stops == ["one"]
    event = json.loads((tmp_path / "watch.jsonl").read_text().splitlines()[-1])
    assert event["reason"] == reason


@pytest.mark.parametrize(
    ("snapshot", "reason"),
    [
        ("not json", "malformed_control_plane"),
        (_payload(("different", "running", 0.0)), "missing_run"),
    ],
)
def test_invalid_control_plane_is_a_stopping_failure(
    tmp_path: Path, snapshot: str, reason: str
) -> None:
    module = _script()
    commands = FakeCommands([snapshot, snapshot, snapshot])

    result = module.watch_runs(
        ("one",),
        global_cap_usd=10.0,
        prior_cost_usd=0.0,
        deadline_epoch=10.0,
        output_path=tmp_path / "watch.jsonl",
        ps=commands.ps,
        stop=commands.stop,
        now=lambda: 1.0,
        sleeper=lambda _seconds: None,
        poll_seconds=0.01,
    )

    assert result == 1
    assert commands.ps_calls == 3
    assert commands.stops == ["one"]
    assert reason in (tmp_path / "watch.jsonl").read_text()


def test_single_transient_control_plane_failure_recovers_without_stopping(
    tmp_path: Path,
) -> None:
    module = _script()
    commands = FakeCommands(
        [
            _payload(("one", "running", 1.0)),
            "not json",
            _payload(("one", "done", 1.5)),
        ]
    )

    result = module.watch_runs(
        ("one",),
        global_cap_usd=10.0,
        prior_cost_usd=0.0,
        deadline_epoch=10.0,
        output_path=tmp_path / "watch.jsonl",
        ps=commands.ps,
        stop=commands.stop,
        now=lambda: 1.0,
        sleeper=lambda _seconds: None,
        poll_seconds=0.01,
    )

    assert result == 0
    assert commands.ps_calls == 3
    assert commands.stops == ["one"]
    events = [
        json.loads(line)
        for line in (tmp_path / "watch.jsonl").read_text().splitlines()
    ]
    assert [event["reason"] for event in events] == [
        "running",
        "control_plane_retry",
        "all_done",
    ]


def test_valid_poll_resets_control_plane_failure_count(tmp_path: Path) -> None:
    module = _script()
    commands = FakeCommands(
        [
            "not json",
            _payload(("one", "running", 1.0)),
            "not json",
            "not json",
            _payload(("one", "done", 1.5)),
        ]
    )

    result = module.watch_runs(
        ("one",),
        global_cap_usd=10.0,
        prior_cost_usd=0.0,
        deadline_epoch=10.0,
        output_path=tmp_path / "watch.jsonl",
        ps=commands.ps,
        stop=commands.stop,
        now=lambda: 1.0,
        sleeper=lambda _seconds: None,
        poll_seconds=0.01,
    )

    assert result == 0
    assert commands.ps_calls == 5
    assert commands.stops == ["one"]


def test_evidence_never_contains_environment_or_control_plane_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _script()
    monkeypatch.setenv("HF_TOKEN", "forbidden-secret")
    commands = FakeCommands([_payload(("one", "done", 0.25))])

    module.watch_runs(
        ("one",),
        global_cap_usd=10.0,
        prior_cost_usd=0.0,
        deadline_epoch=10.0,
        output_path=tmp_path / "watch.jsonl",
        ps=commands.ps,
        stop=commands.stop,
        now=lambda: 1.0,
        sleeper=lambda _seconds: None,
        poll_seconds=0.01,
    )

    evidence = (tmp_path / "watch.jsonl").read_text()
    assert "forbidden-secret" not in evidence
    assert "run_spec" not in evidence
