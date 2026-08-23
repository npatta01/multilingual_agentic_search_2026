from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import run_issue7_planning_eval as runner


class MissCache:
    def read(self, identity: object, response_type: object) -> None:
        return None

    def write(
        self, identity: object, response: object, response_type: object
    ) -> bool:
        return True


class SafetyBlock(RuntimeError):
    def __init__(self, *, provider_calls: int, reported_cost: float) -> None:
        super().__init__("provider safety block")
        self.provider_calls = provider_calls
        self.reported_cost = reported_cost


def test_freeze_records_every_remaining_eligible_question_as_expansion(
    tmp_path: Path,
) -> None:
    qids = [f"q{index:02d}" for index in range(50)]
    labels = {
        qid: (
            "original_only_candidate"
            if index < 10
            else "one_shot_plan"
            if index < 30
            else "iterative_likely"
        )
        for index, qid in enumerate(qids)
    }
    prompt_development_qids = ("q00", "q10", "q11", "q30", "q31", "q32")
    audit_labels = tmp_path / "audit.jsonl"
    audit_labels.write_text(
        "".join(
            json.dumps({"qid": qid, "route": labels[qid]}) + "\n"
            for qid in qids
        )
    )
    planner_development = tmp_path / "planner-development.json"
    planner_development.write_text(
        json.dumps(
            {"results": [{"qid": qid} for qid in prompt_development_qids]}
        )
    )
    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        "".join(
            json.dumps({"qid": qid, "query": f"question {index}"}) + "\n"
            for index, qid in enumerate(qids)
        )
    )
    run_dir = tmp_path / "run"

    runner.freeze(
        argparse.Namespace(
            run_dir=run_dir,
            queries=queries,
            audit_labels=audit_labels,
            planner_development=planner_development,
        )
    )

    frozen = json.loads((run_dir / "frozen.json").read_text())
    excluded = set(prompt_development_qids) | set(frozen["heldout_qids"])
    expected = [qid for qid in qids if qid not in excluded]
    assert frozen["expansion_qids"] == expected
    assert len(frozen["expansion_qids"]) == 24
    assert frozen["expansion_qids_sha256"] == hashlib.sha256(
        json.dumps(expected, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def test_expansion_judging_requires_passed_calibration_gate(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    expansion_dir = run_dir / "expansion"
    calibration_dir = run_dir / "calibration"
    expansion_dir.mkdir(parents=True)
    calibration_dir.mkdir(parents=True)
    (expansion_dir / "retrieval.json").write_text(json.dumps({"items": []}))
    (expansion_dir / "reranker.json").write_text(
        json.dumps({"status": "reranked", "items": []})
    )
    (calibration_dir / "labels.json").write_text(
        json.dumps({"agreement_gate": "failed"})
    )
    queries = tmp_path / "queries.jsonl"
    queries.write_text("")

    with pytest.raises(RuntimeError, match="calibration judge agreement gate"):
        runner.judge(
            argparse.Namespace(
                run_dir=run_dir,
                queries=queries,
                partition="expansion",
            )
        )


def test_preflight_bounds_the_larger_expansion_partition(
    monkeypatch: Any, tmp_path: Path
) -> None:
    queries = tmp_path / "queries.jsonl"
    queries.write_text("private queries")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "frozen.json").write_text(
        json.dumps(
            {
                "schema": runner.SCHEMA,
                "query_file_sha256": hashlib.sha256(
                    queries.read_bytes()
                ).hexdigest(),
                "heldout_qids": [f"h{index}" for index in range(20)],
                "expansion_qids": [f"e{index}" for index in range(24)],
            }
        )
    )

    class Response:
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "data": {
                        "endpoints": [
                            {
                                "provider_name": "Google",
                                "name": runner.PLANNER_ENDPOINT_REVISION,
                            }
                        ]
                    }
                }
            ).encode()

    class Store:
        namespace = "test"

        def write(self, key: str, payload: bytes) -> bool:
            self.payload = payload
            return True

        def evict_local(self, key: str) -> None:
            return None

        def read_validated(self, key: str, decoder: Any) -> bytes:
            return decoder(self.payload)

    monkeypatch.setattr(runner.urllib.request, "urlopen", lambda *a, **k: Response())
    monkeypatch.setattr(runner, "_store", Store)

    result = runner.preflight(argparse.Namespace(run_dir=run_dir, queries=queries))

    assert result["maximum_planner_calls"] == 48
    assert result["maximum_judge_pairs"] == 1920
    assert result["maximum_reranker_pairs"] == 9600


def test_embed_queries_uses_cache_before_loading_model(
    monkeypatch: Any, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    expansion_dir = run_dir / "expansion"
    expansion_dir.mkdir(parents=True)
    (expansion_dir / "plans.json").write_text(
        json.dumps(
            {
                "status": "planned",
                "partition": "expansion",
                "items": [
                    {
                        "qid": "q1",
                        "accepted_searches": ["a separate evidence need"],
                    }
                ],
            }
        )
    )
    queries = tmp_path / "queries.jsonl"
    queries.write_text(json.dumps({"qid": "q1", "query": "question"}) + "\n")

    class HitCache:
        def __init__(self, store: object, *, namespace: str) -> None:
            return None

        def read(self, identity: object) -> Any:
            return runner.np.zeros((2, runner.EXPECTED_DIMENSION), dtype="float32")

    monkeypatch.setattr(runner, "QueryEmbeddingCache", HitCache)
    monkeypatch.setattr(runner, "_store", lambda: object())
    monkeypatch.setattr(
        runner,
        "load_embedding_model",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("model was loaded")),
    )
    monkeypatch.setenv("MAST_CACHE_NAMESPACE", "test")

    result = runner.embed_queries(
        argparse.Namespace(
            run_dir=run_dir,
            queries=queries,
            partition="expansion",
            device="cuda",
        )
    )

    assert result["lane_count"] == 2
    assert result["query_embedding_cache_hit"]
    assert not result["query_embedding_model_loaded"]


def test_combine_recomputes_primary_result_across_both_evaluation_cohorts(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "heldout").mkdir(parents=True)
    (run_dir / "expansion").mkdir(parents=True)

    def row(qid_hash: str, delta: float) -> dict[str, Any]:
        arm_metrics = {
            "precision_at_10": 0.2,
            "precision_at_20": 0.1,
            "mean_grade_at_10": 0.4,
            "mean_grade_at_20": 0.2,
            "ndcg_at_10": 0.3,
            "ndcg_at_20": 0.25,
        }
        return {
            "qid_sha256": qid_hash,
            "primary_delta": delta,
            "metrics": {
                arm: dict(arm_metrics)
                for arm in (
                    "baseline_pre",
                    "treatment_pre",
                    "baseline_post",
                    "treatment_post",
                )
            },
            "useful_treatment_only_count": 1,
            "useful_baseline_displaced_count": 0,
            "planned_only_top20_count": 2,
            "planned_lane_any_top20_count": 3,
        }

    (run_dir / "heldout" / "summary.json").write_text(
        json.dumps(
            {
                "status": "analyzed",
                "partition": "heldout",
                "items": [row("a" * 64, 0.1)],
            }
        )
    )
    (run_dir / "expansion" / "summary.json").write_text(
        json.dumps(
            {
                "status": "analyzed",
                "partition": "expansion",
                "items": [row("b" * 64, -0.1)],
            }
        )
    )

    result = runner.combine(argparse.Namespace(run_dir=run_dir))

    assert result["partition"] == "combined"
    assert result["source_partitions"] == ["heldout", "expansion"]
    assert result["query_count"] == 2
    assert result["primary"]["mean_delta"] == 0.0
    assert result["primary"]["wins"] == 1
    assert result["primary"]["regressions"] == 1
    assert result["decision"] == "reject"


def _raw(content: str, cost: float) -> dict[str, Any]:
    return {
        "model": runner.JUDGE_MODEL,
        "provider": "Google",
        "choices": [{"message": {"content": content}}],
        "usage": {"cost": cost},
    }


def test_judge_repair_accounts_for_both_provider_calls(
    monkeypatch: Any,
) -> None:
    responses = iter(
        (
            (_raw("not-json", 0.001), 0.1),
            (_raw('{"relevance":2,"reason":"useful"}', 0.002), 0.2),
        )
    )
    monkeypatch.setattr(runner, "_openrouter", lambda body: next(responses))

    record, cache_hit, repaired, provider_calls, reported_cost = runner._judge_call(
        "question", "passage", seed=42, cache=MissCache()
    )

    assert record.judgment.relevance == 2
    assert not cache_hit
    assert repaired
    assert provider_calls == 2
    assert reported_cost == 0.003


def test_judge_can_give_repair_attempt_a_larger_output_budget(
    monkeypatch: Any,
) -> None:
    bodies: list[dict[str, Any]] = []
    responses = iter(
        (
            (_raw("", 0.001), 0.1),
            (_raw('{"relevance":2,"reason":"useful"}', 0.002), 0.2),
        )
    )

    def openrouter(body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        bodies.append(body)
        return next(responses)

    monkeypatch.setattr(runner, "_openrouter", openrouter)

    runner._judge_call(
        "question",
        "passage",
        seed=42,
        cache=MissCache(),
        max_tokens=400,
        repair_max_tokens=1000,
    )

    assert [body["max_tokens"] for body in bodies] == [400, 1000]


def test_judge_uses_cached_repair_before_repeating_invalid_primary_call(
    monkeypatch: Any,
) -> None:
    repaired_record = runner.JudgeRecord(
        model_requested=runner.JUDGE_MODEL,
        model_returned=runner.JUDGE_MODEL,
        provider="Google",
        endpoint_revision=runner.PLANNER_ENDPOINT_REVISION,
        latency_seconds=0.2,
        usage={"cost": 0.002},
        judgment=runner.Judgment(relevance=2, reason="useful"),
    )

    class RepairOnlyCache:
        def read(self, identity: Any, response_type: object) -> Any:
            system_prompt = identity.request["messages"][0]["content"]
            if "single permitted repair attempt" in system_prompt:
                return repaired_record
            return None

        def write(
            self, identity: object, response: object, response_type: object
        ) -> bool:
            return True

    monkeypatch.setattr(
        runner,
        "_openrouter",
        lambda body: (_ for _ in ()).throw(AssertionError("provider was called")),
    )

    record, cache_hit, repaired, provider_calls, reported_cost = runner._judge_call(
        "question", "passage", seed=42, cache=RepairOnlyCache()
    )

    assert record == repaired_record
    assert cache_hit
    assert repaired
    assert provider_calls == 0
    assert reported_cost == 0.0


def test_judge_identifies_prohibited_content_error_envelope(
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(runner, "JudgeSafetyBlock", SafetyBlock, raising=False)
    monkeypatch.setattr(
        runner,
        "_openrouter",
        lambda body: (
            {
                "error": {
                    "code": 400,
                    "message": "Gemini blocked the request: PROHIBITED_CONTENT",
                }
            },
            0.1,
        ),
    )

    with pytest.raises(SafetyBlock) as caught:
        runner._judge_call("question", "passage", seed=42, cache=MissCache())

    assert caught.value.provider_calls == 1
    assert caught.value.reported_cost == 0.0


def test_judge_rejudges_whole_question_with_fallback_after_safety_block(
    monkeypatch: Any, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    heldout_dir = run_dir / "heldout"
    calibration_dir = run_dir / "calibration"
    heldout_dir.mkdir(parents=True)
    calibration_dir.mkdir(parents=True)
    retrieval = {
        "items": [
            {
                "qid": "q1",
                "passages": {"p1": {"text": "first"}, "p2": {"text": "blocked"}},
            }
        ]
    }
    reranker = {
        "status": "reranked",
        "items": [
            {
                "qid": "q1",
                "baseline_pre": ["p1", "p2"],
                "treatment_pre": ["p1", "p2"],
                "baseline_post": ["p1", "p2"],
                "treatment_post": ["p1", "p2"],
            }
        ],
    }
    (heldout_dir / "retrieval.json").write_text(json.dumps(retrieval))
    (heldout_dir / "reranker.json").write_text(json.dumps(reranker))
    (calibration_dir / "labels.json").write_text(
        json.dumps({"agreement_gate": "passed"})
    )
    queries = tmp_path / "queries.jsonl"
    queries.write_text(json.dumps({"qid": "q1", "query": "question"}) + "\n")
    monkeypatch.setattr(runner, "JudgeSafetyBlock", SafetyBlock, raising=False)
    monkeypatch.setattr(runner, "_store", lambda: object())
    monkeypatch.setenv("MAST_CACHE_NAMESPACE", "test")
    calls: list[tuple[str, str]] = []

    def fake_judge_call(
        question: str,
        passage: str,
        *,
        seed: int,
        cache: object,
        model: str = runner.JUDGE_MODEL,
        **kwargs: Any,
    ) -> tuple[runner.JudgeRecord, bool, bool, int, float]:
        calls.append((model, passage))
        if model == runner.JUDGE_MODEL and passage == "blocked":
            raise SafetyBlock(provider_calls=1, reported_cost=0.0)
        provider = "Google" if model == runner.JUDGE_MODEL else "Azure"
        return (
            runner.JudgeRecord(
                model_requested=model,
                model_returned=model,
                provider=provider,
                endpoint_revision="pinned",
                latency_seconds=0.1,
                usage={"cost": 0.001},
                judgment=runner.Judgment(relevance=2, reason="useful"),
            ),
            False,
            False,
            1,
            0.001,
        )

    monkeypatch.setattr(runner, "_judge_call", fake_judge_call)

    summary = runner.judge(
        argparse.Namespace(run_dir=run_dir, queries=queries, partition="heldout")
    )
    payload = json.loads((heldout_dir / "labels.json").read_text())

    assert summary["fallback_question_count"] == 1
    assert calls == [
        (runner.JUDGE_MODEL, "first"),
        (runner.JUDGE_MODEL, "blocked"),
        ("openai/gpt-5.4-mini", "first"),
        ("openai/gpt-5.4-mini", "blocked"),
    ]
    assert {item["judge_model"] for item in payload["items"]} == {
        "openai/gpt-5.4-mini"
    }
    assert len(payload["items"]) == 2


def test_judge_complete_local_artifact_avoids_cache_and_provider(
    monkeypatch: Any, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    heldout_dir = run_dir / "heldout"
    calibration_dir = run_dir / "calibration"
    heldout_dir.mkdir(parents=True)
    calibration_dir.mkdir(parents=True)
    retrieval = {
        "items": [
            {"qid": "q1", "passages": {"p1": {"text": "first passage"}}}
        ]
    }
    reranker = {
        "status": "reranked",
        "items": [
            {
                "qid": "q1",
                "baseline_pre": ["p1"],
                "treatment_pre": ["p1"],
                "baseline_post": ["p1"],
                "treatment_post": ["p1"],
            }
        ],
    }
    retrieval_path = heldout_dir / "retrieval.json"
    reranker_path = heldout_dir / "reranker.json"
    retrieval_path.write_text(json.dumps(retrieval))
    reranker_path.write_text(json.dumps(reranker))
    (calibration_dir / "labels.json").write_text(
        json.dumps({"agreement_gate": "passed"})
    )
    queries = tmp_path / "queries.jsonl"
    queries.write_text(json.dumps({"qid": "q1", "query": "question"}) + "\n")

    def digest(value: str) -> str:
        return hashlib.sha256(value.encode()).hexdigest()

    labels = {
        "status": "judged",
        "retrieval_sha256": hashlib.sha256(retrieval_path.read_bytes()).hexdigest(),
        "reranker_sha256": hashlib.sha256(reranker_path.read_bytes()).hexdigest(),
        "unique_pair_count": 1,
        "new_provider_calls": 9,
        "cache_hits": 0,
        "new_reported_cost_usd": 0.01,
        "items": [
            {
                "qid": "q1",
                "qid_sha256": digest("q1"),
                "query_sha256": digest("question"),
                "passage_id": "p1",
                "passage_text_sha256": digest("first passage"),
                "relevance": 2,
                "reason": "useful",
                "judge_model": runner.JUDGE_MODEL,
                "judge_provider": "Google",
                "cache_hit": False,
                "repair_used": False,
            }
        ],
    }
    (heldout_dir / "labels.json").write_text(json.dumps(labels))
    monkeypatch.setattr(
        runner,
        "_store",
        lambda: (_ for _ in ()).throw(AssertionError("cache was opened")),
    )
    monkeypatch.setattr(
        runner,
        "_judge_call",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("provider path was reached")
        ),
    )

    result = runner.judge(
        argparse.Namespace(run_dir=run_dir, queries=queries, partition="heldout")
    )

    assert result["artifact_cache_hit"]
    assert result["new_provider_calls"] == 0
    assert result["cache_hits"] == 1
    assert result["new_reported_cost_usd"] == 0.0
