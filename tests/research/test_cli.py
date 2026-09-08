from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

import mast_retrieval.cli as cli_module
from mast_retrieval.cli import app
from mast_retrieval.research.contracts import (
    ResearchPreflight,
    ResearchRunResult,
    ResearchUsage,
)


class FakeResearchRunner:
    calls: list[tuple[str, Path, Path]] = []

    @classmethod
    def from_config(cls, path: Path) -> FakeResearchRunner:
        cls.config = path
        return cls()

    def preflight(self, *, query_source: Path, run_dir: Path) -> ResearchPreflight:
        self.calls.append(("preflight", query_source, run_dir))
        return ResearchPreflight(
            schema="mast-research-preflight-v1",
            run_id="research-1234",
            frozen_manifest_sha256="a" * 64,
            config_sha256="b" * 64,
            query_source_sha256="c" * 64,
            selected_query_sha256=("d" * 64,),
            query_count=1,
            maximum_reserved_cost_usd=1.25,
        )

    def run(self, *, query_source: Path, run_dir: Path) -> ResearchRunResult:
        self.calls.append(("run", query_source, run_dir))
        return ResearchRunResult(
            schema="mast-research-result-v1",
            run_id="research-1234",
            cases=(),
            usage=ResearchUsage(),
            frozen_manifest_sha256="a" * 64,
        )


def test_research_preflight_cli_prints_safe_summary(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    FakeResearchRunner.calls.clear()
    monkeypatch.setattr(cli_module, "ResearchRunner", FakeResearchRunner)
    config = tmp_path / "config.toml"
    queries = tmp_path / "queries.jsonl"
    config.write_text("private question text", encoding="utf-8")
    queries.write_text("private question text", encoding="utf-8")
    run_dir = tmp_path / "private-run"

    result = CliRunner().invoke(
        app,
        [
            "research",
            "preflight",
            "--config",
            str(config),
            "--queries",
            str(queries),
            "--run-dir",
            str(run_dir),
        ],
    )

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] == "preflight_passed"
    assert payload["query_count"] == 1
    assert "private question text" not in result.stdout
    assert FakeResearchRunner.calls == [("preflight", queries, run_dir)]


def test_research_run_cli_forwards_to_runner(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    FakeResearchRunner.calls.clear()
    monkeypatch.setattr(cli_module, "ResearchRunner", FakeResearchRunner)
    config = tmp_path / "config.toml"
    queries = tmp_path / "queries.jsonl"
    config.write_text("config", encoding="utf-8")
    queries.write_text("query", encoding="utf-8")
    run_dir = tmp_path / "private-run"

    result = CliRunner().invoke(
        app,
        [
            "research",
            "run",
            "--config",
            str(config),
            "--queries",
            str(queries),
            "--run-dir",
            str(run_dir),
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["status"] == "complete"
    assert FakeResearchRunner.calls == [("run", queries, run_dir)]


def test_research_summary_needs_no_provider_credentials(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    run_dir = tmp_path / "private-run"
    run_dir.mkdir()
    summary = {
        "schema": "mast-research-result-v1",
        "status": "complete",
        "case_count": 1,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        ["research", "summary", "--run-dir", str(run_dir)],
    )

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout) == summary
