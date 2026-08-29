from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import pytest
import run_issue13_raw_rag as runner

from mast_retrieval.artifact_store import (
    ArtifactStore,
    ArtifactStoreConfigurationError,
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _private_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        json.dumps({"qid": "de-1", "query": "Welche Person?"}) + "\n",
        encoding="utf-8",
    )
    passages = {
        f"p{index}": {
            "passage_id": f"p{index}",
            "docid": f"d{index}",
            "ordinal": 0,
            "start_char": 0,
            "end_char": len(f"passage {index}"),
            "text": f"passage {index}",
            "text_sha256": _digest(f"passage {index}"),
        }
        for index in range(1, 4)
    }
    retrieval = tmp_path / "retrieval.json"
    retrieval.write_text(
        json.dumps(
            {
                "schema": runner.UPSTREAM_SCHEMA,
                "status": "retrieved",
                "items": [
                    {
                        "qid": "de-1",
                        "query_sha256": _digest("Welche Person?"),
                        "lanes": [
                            {
                                "lane_index": 0,
                                "documents": [
                                    {"docid": "d1"},
                                    {"docid": "d2"},
                                    {"docid": "d3"},
                                ],
                            }
                        ],
                        "passages": passages,
                        "baseline_candidates": ["p1", "p2", "p3"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    reranker = tmp_path / "reranker.json"
    reranker.write_text(
        json.dumps(
            {
                "schema": runner.UPSTREAM_SCHEMA,
                "status": "reranked",
                "retrieval_sha256": hashlib.sha256(retrieval.read_bytes()).hexdigest(),
                "model_id": runner.RERANKER_MODEL,
                "model_revision": runner.RERANKER_REVISION,
                "items": [
                    {
                        "qid": "de-1",
                        "query_sha256": _digest("Welche Person?"),
                        "scores": {"p1": 0.2, "p2": 0.9, "p3": 0.5},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return queries, retrieval, reranker


def test_load_bundles_uses_all_raw_candidates_in_reranker_score_order(
    tmp_path: Path,
) -> None:
    queries, retrieval, reranker = _private_inputs(tmp_path)

    bundles = runner.load_bundles(
        queries_path=queries,
        retrieval_path=retrieval,
        reranker_path=reranker,
        qids=("de-1",),
        passage_limit=3,
    )

    assert len(bundles) == 1
    assert [row.passage_id for row in bundles[0].passages] == ["p2", "p3", "p1"]
    assert bundles[0].retrieved_docids == ("d1", "d2", "d3")


def test_preflight_writes_private_bundle_and_sanitized_summary(tmp_path: Path) -> None:
    queries, retrieval, reranker = _private_inputs(tmp_path)
    run_dir = tmp_path / "run"

    summary = runner.preflight(
        argparse.Namespace(
            queries=queries,
            retrieval=retrieval,
            reranker=reranker,
            qids="de-1",
            passage_limit=2,
            run_dir=run_dir,
            cost_cap_usd=0.5,
        )
    )

    assert summary["status"] == "preflight_passed"
    assert summary["query_count"] == 1
    assert summary["passage_count"] == 2
    assert summary["maximum_provider_calls"] == 2
    assert 0 < summary["maximum_reserved_cost_usd"] < 0.5
    assert summary["cost_cap_usd"] == 0.5
    assert len(summary["rag_module_sha256"]) == 64
    assert len(summary["runner_sha256"]) == 64
    private = json.loads((run_dir / "evidence-bundles.json").read_text())
    assert private["items"][0]["question"] == "Welche Person?"
    persisted_summary = json.loads((run_dir / "preflight-summary.json").read_text())
    assert "question" not in json.dumps(persisted_summary)


def test_generate_writes_valid_jsonl_and_warm_replay_avoids_provider(
    monkeypatch: Any, tmp_path: Path
) -> None:
    queries, retrieval, reranker = _private_inputs(tmp_path)
    run_dir = tmp_path / "run"
    args = argparse.Namespace(
        queries=queries,
        retrieval=retrieval,
        reranker=reranker,
        qids="de-1",
        passage_limit=2,
        run_dir=run_dir,
        cost_cap_usd=0.5,
    )
    runner.preflight(args)

    class Cache:
        record: object | None = None

        def read(self, identity: object, response_type: object) -> object | None:
            return self.record

        def write(
            self, identity: object, response: object, response_type: object
        ) -> bool:
            self.record = response
            return True

    cache = Cache()
    calls = 0

    def provider(body: object) -> tuple[dict[str, Any], float]:
        nonlocal calls
        calls += 1
        return (
            {
                "model": runner.GENERATION_MODEL,
                "provider": "OpenAI",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "exact_answer": "Ada",
                                    "explanation": "The evidence identifies Ada.",
                                    "cited_handles": ["DOC_001"],
                                }
                            )
                        }
                    }
                ],
                "usage": {"cost": 0.02},
            },
            0.1,
        )

    monkeypatch.setattr(runner, "_cache", lambda: cache)
    monkeypatch.setattr(runner, "_openrouter", provider)

    first = runner.generate(args)
    second = runner.generate(args)

    assert first["new_provider_calls"] == 1
    assert second["new_provider_calls"] == 0
    assert second["cache_hits"] == 1
    assert calls == 1
    paid_summary = json.loads((run_dir / "generation-summary.json").read_text())
    replay_summary = json.loads((run_dir / "replay-summary.json").read_text())
    assert paid_summary["new_provider_calls"] == 1
    assert paid_summary["new_reported_cost_usd"] == 0.02
    assert replay_summary["new_provider_calls"] == 0
    assert replay_summary["output_sha256"] == paid_summary["output_sha256"]
    rows = [
        json.loads(line) for line in (run_dir / "output.jsonl").read_text().splitlines()
    ]
    assert rows[0]["query_id"] == "de-1"
    assert rows[0]["retrieved_docids"] == [["d1", "d2", "d3"]]


def test_completed_run_with_cache_miss_stops_before_provider(
    monkeypatch: Any, tmp_path: Path
) -> None:
    queries, retrieval, reranker = _private_inputs(tmp_path)
    run_dir = tmp_path / "run"
    args = argparse.Namespace(
        queries=queries,
        retrieval=retrieval,
        reranker=reranker,
        qids="de-1",
        passage_limit=2,
        run_dir=run_dir,
        cost_cap_usd=0.5,
    )
    runner.preflight(args)

    class Cache:
        record: object | None = None

        def read(self, identity: object, response_type: object) -> object | None:
            return self.record

        def write(
            self, identity: object, response: object, response_type: object
        ) -> bool:
            self.record = response
            return True

    cache = Cache()
    calls = 0

    def provider(body: object) -> tuple[dict[str, Any], float]:
        nonlocal calls
        calls += 1
        return (
            {
                "model": runner.GENERATION_MODEL,
                "provider": "OpenAI",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "exact_answer": "Ada",
                                    "explanation": "The evidence identifies Ada.",
                                    "cited_handles": ["DOC_001"],
                                }
                            )
                        }
                    }
                ],
                "usage": {"cost": 0.02},
            },
            0.1,
        )

    monkeypatch.setattr(runner, "_cache", lambda: cache)
    monkeypatch.setattr(runner, "_openrouter", provider)
    runner.generate(args)
    cache.record = None

    with pytest.raises(RuntimeError, match="replay-only"):
        runner.generate(args)

    assert calls == 1


def test_completed_run_rejects_changed_preflight_without_overwriting_provenance(
    monkeypatch: Any, tmp_path: Path
) -> None:
    queries, retrieval, reranker = _private_inputs(tmp_path)
    run_dir = tmp_path / "run"
    args = argparse.Namespace(
        queries=queries,
        retrieval=retrieval,
        reranker=reranker,
        qids="de-1",
        passage_limit=2,
        run_dir=run_dir,
        cost_cap_usd=0.5,
    )
    runner.preflight(args)

    class Cache:
        record: object | None = None

        def read(self, identity: object, response_type: object) -> object | None:
            return self.record

        def write(
            self, identity: object, response: object, response_type: object
        ) -> bool:
            self.record = response
            return True

    cache = Cache()
    monkeypatch.setattr(runner, "_cache", lambda: cache)
    monkeypatch.setattr(
        runner,
        "_openrouter",
        lambda body: (
            {
                "model": runner.GENERATION_MODEL,
                "provider": "OpenAI",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "exact_answer": "Ada",
                                    "explanation": "The evidence identifies Ada.",
                                    "cited_handles": ["DOC_001"],
                                }
                            )
                        }
                    }
                ],
                "usage": {"cost": 0.02},
            },
            0.1,
        ),
    )
    runner.generate(args)
    original_preflight = (run_dir / "preflight-summary.json").read_bytes()
    original_output = (run_dir / "output.jsonl").read_bytes()
    changed = argparse.Namespace(**vars(args))
    changed.passage_limit = 3

    with pytest.raises(RuntimeError, match="immutable"):
        runner.preflight(changed)

    assert (run_dir / "preflight-summary.json").read_bytes() == original_preflight
    assert (run_dir / "output.jsonl").read_bytes() == original_output


def test_generation_stops_before_call_when_preflight_identity_changed(
    monkeypatch: Any, tmp_path: Path
) -> None:
    queries, retrieval, reranker = _private_inputs(tmp_path)
    run_dir = tmp_path / "run"
    preflight_args = argparse.Namespace(
        queries=queries,
        retrieval=retrieval,
        reranker=reranker,
        qids="de-1",
        passage_limit=2,
        run_dir=run_dir,
        cost_cap_usd=0.5,
    )
    runner.preflight(preflight_args)
    generation_args = argparse.Namespace(**vars(preflight_args))
    generation_args.passage_limit = 3
    monkeypatch.setattr(
        runner,
        "_openrouter",
        lambda body: (_ for _ in ()).throw(AssertionError("provider was called")),
    )

    try:
        runner.generate(generation_args)
    except RuntimeError as exc:
        assert "preflight" in str(exc)
    else:
        raise AssertionError("generation accepted a changed preflight identity")


def test_run_directory_must_be_ignored_inside_a_git_worktree(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    subprocess.run(
        ["git", "init", "--quiet", str(repository)],
        check=True,
    )
    (repository / ".gitignore").write_text("private/\n", encoding="utf-8")

    ArtifactStore.require_ignored_git_location(repository / "private" / "run")
    with pytest.raises(ArtifactStoreConfigurationError, match="must be ignored"):
        ArtifactStore.require_ignored_git_location(repository / "visible-run")


def test_invalid_repair_records_paid_failure_summary(
    monkeypatch: Any, tmp_path: Path
) -> None:
    queries, retrieval, reranker = _private_inputs(tmp_path)
    run_dir = tmp_path / "run"
    args = argparse.Namespace(
        queries=queries,
        retrieval=retrieval,
        reranker=reranker,
        qids="de-1",
        passage_limit=2,
        run_dir=run_dir,
        cost_cap_usd=0.5,
    )
    runner.preflight(args)

    class EmptyCache:
        def read(self, identity: object, response_type: object) -> None:
            return None

        def write(
            self, identity: object, response: object, response_type: object
        ) -> bool:
            return True

    def invalid_provider(body: object) -> tuple[dict[str, Any], float]:
        return (
            {
                "model": runner.GENERATION_MODEL,
                "provider": "OpenAI",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "exact_answer": "wrong",
                                    "explanation": "unsupported citation",
                                    "cited_handles": ["DOC_999"],
                                }
                            )
                        }
                    }
                ],
                "usage": {"cost": 0.01},
            },
            0.1,
        )

    monkeypatch.setattr(runner, "_cache", lambda: EmptyCache())
    monkeypatch.setattr(runner, "_openrouter", invalid_provider)

    with pytest.raises(runner.InvalidProviderResponseError):
        runner.generate(args)

    failure = json.loads(
        (run_dir / "generation-failure-summary.json").read_text(encoding="utf-8")
    )
    assert failure["new_provider_calls"] == 2
    assert failure["known_reported_cost_usd"] == pytest.approx(0.02)
    assert failure["budget_accounted_cost_usd"] == pytest.approx(0.02)

    with pytest.raises(RuntimeError, match="use a new run directory"):
        runner.generate(args)
