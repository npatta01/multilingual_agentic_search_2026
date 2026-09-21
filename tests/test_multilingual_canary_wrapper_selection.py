from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_multilingual_team_canary_dstack.sh"


def _run_preflight(qids: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["MAST_CANARY_QIDS"] = qids
    environment["MAST_RESEARCH_RUN_ID"] = "mast-multilingual-team-canary-v10"
    return subprocess.run(
        ["bash", str(SCRIPT), "--preflight"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "qids",
    [
        "ar-684,ru-10,ml-798,de-469",
        "de-58,hi-354",
        "ar-684",
    ],
)
def test_preflight_accepts_one_to_four_supported_unique_qids(qids: str) -> None:
    result = _run_preflight(qids)

    assert result.returncode == 0, result.stderr
    assert "multilingual team canary preflight passed" in result.stdout
    assert "provider_cost_usd<=1.0" in result.stdout


@pytest.mark.parametrize(
    "qids",
    [
        "",
        "ar-684,ru-10,ml-798,de-469,sw-186",
    ],
)
def test_preflight_rejects_qid_count_outside_one_to_four(qids: str) -> None:
    result = _run_preflight(qids)

    assert result.returncode != 0


@pytest.mark.parametrize("qid", ["en-10", "xx-684", "de", "de-x"])
def test_preflight_rejects_non_benchmark_or_malformed_qids(qid: str) -> None:
    result = _run_preflight(qid)

    assert result.returncode != 0


def test_preflight_rejects_duplicate_qids() -> None:
    result = _run_preflight("ar-684,ru-10,ar-684,ml-798")

    assert result.returncode != 0
