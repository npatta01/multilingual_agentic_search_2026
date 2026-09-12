from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

RUNNER_PATH = Path(__file__).parents[1] / "scripts/run_agentic_document_stress.py"
SPEC = importlib.util.spec_from_file_location("agentic_document_runner", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)
CALIBRATION_QIDS = RUNNER.CALIBRATION_QIDS
freeze = RUNNER.freeze
contract_smoke = RUNNER.contract_smoke
select_fresh_gate_qid = RUNNER.select_fresh_gate_qid
retry_incomplete_provider_envelope = RUNNER.retry_incomplete_provider_envelope
bounded_openai_provider_route = RUNNER.bounded_openai_provider_route
adapt_openai_route_request = RUNNER.adapt_openai_route_request


def _write_queries(path: Path, *, count: int = 50, suffix: str = "") -> None:
    rows = [
        {"qid": f"en-{index}", "query": f"private question {index}{suffix}"}
        for index in range(count)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _write_index(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "shards": [
                    {
                        "embedding_manifest_path": f"/private/e{index}.json",
                        "passage_path": f"/private/p{index}.parquet",
                    }
                    for index in range(7)
                ]
            }
        ),
        encoding="utf-8",
    )


def test_freeze_records_call_ceilings_without_plaintext(tmp_path: Path) -> None:
    queries = tmp_path / "queries.jsonl"
    index = tmp_path / "inputs.json"
    run_dir = tmp_path / "run"
    _write_queries(queries)
    _write_index(index)

    summary = freeze(queries=queries, index_inputs=index, run_dir=run_dir)

    frozen_text = (run_dir / "frozen.json").read_text(encoding="utf-8")
    assert summary["query_count"] == 50
    assert summary["maximum_searches"] == 150
    assert summary["maximum_document_extractions"] == 750
    assert summary["maximum_logical_llm_calls"] == 1000
    assert summary["maximum_provider_attempts"] == 2050
    assert summary["contract_schema"] == "generic-evidence-obligation-v1"
    assert "private question" not in frozen_text
    assert "query" not in json.loads(frozen_text)["queries"]["qids"][0]
    frozen = json.loads(frozen_text)
    assert (
        frozen["limits"]["budget_scope"]
        == "one_bounded_subresearcher_per_question"
    )
    assert frozen["limits"]["hard_search_limit_per_obligation"] == 3
    assert frozen["retrieval"]["reranker_passages_per_search"] == 500
    assert not frozen["retrieval"]["reranker_expansion_allowed"]
    assert frozen["ceilings"]["reranker_pairs"] == 75_000
    assert not frozen["research_contract"]["candidate_specific_core_state"]
    assert frozen["research_contract"]["evidence_relations_persisted_in_state"]
    assert frozen["research_contract"][
        "evidence_provenance_bound_to_selected_documents"
    ]
    assert frozen["research_contract"]["checkpoint_json_round_trip"]


def test_freeze_rejects_non_50_row_english_input(tmp_path: Path) -> None:
    queries = tmp_path / "queries.jsonl"
    index = tmp_path / "inputs.json"
    _write_queries(queries, count=49)
    _write_index(index)

    with pytest.raises(ValueError, match="exactly 50"):
        freeze(queries=queries, index_inputs=index, run_dir=tmp_path / "run")


def test_freeze_rejects_incomplete_or_duplicate_shard_identities(
    tmp_path: Path,
) -> None:
    queries = tmp_path / "queries.jsonl"
    index = tmp_path / "inputs.json"
    _write_queries(queries)
    index.write_text(json.dumps({"shards": [{} for _ in range(7)]}), encoding="utf-8")

    with pytest.raises(ValueError, match="identity is incomplete"):
        freeze(queries=queries, index_inputs=index, run_dir=tmp_path / "run-a")

    duplicate = {
        "embedding_manifest_path": "/private/e.json",
        "passage_path": "/private/p.parquet",
    }
    index.write_text(
        json.dumps({"shards": [duplicate for _ in range(7)]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate shard identities"):
        freeze(queries=queries, index_inputs=index, run_dir=tmp_path / "run-b")


def test_freeze_refuses_changed_inputs_in_existing_run(tmp_path: Path) -> None:
    queries = tmp_path / "queries.jsonl"
    index = tmp_path / "inputs.json"
    run_dir = tmp_path / "run"
    _write_queries(queries)
    _write_index(index)
    freeze(queries=queries, index_inputs=index, run_dir=run_dir)
    _write_queries(queries, suffix=" changed")

    with pytest.raises(RuntimeError, match="immutable"):
        freeze(queries=queries, index_inputs=index, run_dir=run_dir)


def test_fresh_gate_selection_excludes_calibration_without_reading_text() -> None:
    qids = tuple((*CALIBRATION_QIDS, "en-1", "en-2", "en-3"))

    selected = select_fresh_gate_qid(qids)

    assert selected in {"en-1", "en-2", "en-3"}
    assert selected not in CALIBRATION_QIDS


def test_incomplete_provider_envelope_is_retried_once() -> None:
    responses = iter(
        [
            ({"choices": []}, 0.2),
            ({"choices": [], "usage": {"cost": 0.01}}, 0.3),
        ]
    )
    invalid: list[tuple[int, str]] = []
    waits: list[tuple[int, str]] = []

    def validate(value: dict[str, object]) -> None:
        if not isinstance(value.get("usage"), dict):
            raise ValueError("provider response has no usage")

    response, latency, attempts = retry_incomplete_provider_envelope(
        call=lambda: next(responses),
        validate=validate,
        on_invalid=lambda attempt, _value, error: invalid.append((attempt, str(error))),
        before_retry=lambda attempt, error: waits.append((attempt, str(error))),
    )

    assert response["usage"] == {"cost": 0.01}
    assert latency == pytest.approx(0.5)
    assert attempts == 2
    assert invalid == [(1, "provider response has no usage")]
    assert waits == [(1, "provider response has no usage")]


def test_incomplete_provider_envelope_fails_after_one_retry() -> None:
    calls = 0

    def call() -> tuple[dict[str, object], float]:
        nonlocal calls
        calls += 1
        return {"choices": []}, 0.1

    with pytest.raises(ValueError, match="no usage"):
        retry_incomplete_provider_envelope(
            call=call,
            validate=lambda _value: (_ for _ in ()).throw(
                ValueError("provider response has no usage")
            ),
            on_invalid=lambda _attempt, _value, _error: None,
        )

    assert calls == 2


def test_openai_fallback_route_is_provider_and_price_bounded() -> None:
    assert bounded_openai_provider_route() == {
        "only": ["openai"],
        "sort": "price",
        "max_price": {"prompt": 0.22, "completion": 1.32},
        "allow_fallbacks": False,
        "require_parameters": True,
        "data_collection": "deny",
    }


def test_openai_fallback_uses_its_supported_token_parameter() -> None:
    original = {"max_completion_tokens": 123, "messages": []}

    adapted = adapt_openai_route_request(original)

    assert adapted["max_tokens"] == 123
    assert "max_completion_tokens" not in adapted
    assert adapted["provider"] == bounded_openai_provider_route()
    assert original == {"max_completion_tokens": 123, "messages": []}


def test_contract_smoke_runs_non_entity_derivation_without_provider_calls() -> None:
    result = contract_smoke()

    assert result == {
        "schema": "mast-agentic-doc-english-stress-v2",
        "contract_schema": "generic-evidence-obligation-v1",
        "status": "passed",
        "provider_calls": 0,
        "retrieval_calls": 0,
        "first_query_untouched": True,
        "searches": 1,
        "documents": 5,
        "evidence_items": 2,
        "derived_conclusions": 1,
        "decision": "finalize",
        "evidence_status": "supported",
        "candidate_specific_core_state": False,
    }
