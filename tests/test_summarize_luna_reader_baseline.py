from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType


def _load_script() -> ModuleType:
    path = Path("scripts/summarize_luna_reader_baseline.py")
    spec = importlib.util.spec_from_file_location("summarize_baseline", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _case(qid: str, language: str, *, fallback: bool = False) -> dict[str, object]:
    passages = [
        {
            "docid": f"doc-{index}",
            "handle": f"DOC_{index:03d}",
            "passage_id": f"passage-{index}",
            "reranker_score": 1.0 / index,
            "text": f"text {index}",
            "text_sha256": f"hash-{index}",
        }
        for index in range(1, 51)
    ]
    reader_record = None
    validation_errors = ["invalid_json"]
    unresolved_needs: list[dict[str, str]] = []
    assembled_passages = passages
    if not fallback:
        reader_record = {
            "status": "ok",
            "unresolved_needs": (
                []
                if qid.endswith("-1")
                else [
                    {
                        "need_id": "target",
                        "need": "target missing",
                        "focused_query": "target query",
                        "acceptance_condition": "target source",
                    }
                ]
            ),
        }
        unresolved_needs = list(reader_record["unresolved_needs"])
        validation_errors = []
        assembled_passages = passages[:1]
    source_bundle = {
        "schema": "mast-evidence-bundle-v1",
        "qid": qid,
        "question": "question",
        "question_sha256": "question-hash",
        "language": language,
        "passages": passages,
        "retrieved_docids": [passage["docid"] for passage in passages],
    }
    return {
        "schema": "mast-research-case-envelope-v2",
        "result": {
            "qid": qid,
            "answer": "answer",
            "citations": ["DOC_001"],
            "evidence_status": "supported",
            "unresolved_needs": unresolved_needs,
            "documents_read": [],
            "searches": [
                {
                    "original_query": True,
                    "candidate_documents": 500,
                    "candidate_passages": 500,
                }
            ],
            "usage": {
                "searches": 1,
                "documents": 1,
                "provider_calls": 3 if fallback else 2,
                "cache_hits": 0,
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "latency_ms": 50,
                "cost_usd": 0.1,
            },
        },
        "submission": {"query_id": qid, "language": language},
        "reader_audit": {
            "qid": qid,
            "source_bundle": source_bundle,
            "input_passage_count": 50,
            "request_bytes": 1000,
            "request_byte_budget": 440000,
            "reader_record": reader_record,
            "reader_outcome": (
                "invalid_output_raw_fallback" if fallback else "validated"
            ),
            "validation_errors": validation_errors,
            "assembled_bundle": {**source_bundle, "passages": assembled_passages},
            "reader_usage": {
                "provider_calls": 2 if fallback else 1,
                "cache_hit": False,
                "prompt_tokens": 80,
                "completion_tokens": 8,
                "latency_ms": 40,
                "cost_usd": 0.08,
            },
            "answer_usage": {
                "provider_calls": 1,
                "cache_hit": False,
                "prompt_tokens": 20,
                "completion_tokens": 2,
                "latency_ms": 10,
                "cost_usd": 0.02,
            },
        },
    }


def test_summarize_checks_invariants_and_aggregates(tmp_path: Path) -> None:
    module = _load_script()
    run_dirs = []
    for run_index, language in enumerate(("en", "hi")):
        run_dir = tmp_path / f"run-{run_index}"
        cases_dir = run_dir / "cases"
        cases_dir.mkdir(parents=True)
        for index in (1, 2):
            case = _case(
                f"{language}-{index}",
                language,
                fallback=language == "hi" and index == 2,
            )
            (cases_dir / f"{language}-{index}.json").write_text(
                json.dumps(case), encoding="utf-8"
            )
        run_dirs.append(run_dir)

    metrics = module.summarize(
        run_dirs, expected_cases=4, expected_languages=("en", "hi")
    )

    assert metrics["case_count"] == 4
    assert metrics["language_case_counts"] == {"en": 2, "hi": 2}
    assert metrics["reader_outcome_counts"] == {
        "invalid_output_raw_fallback": 1,
        "validated": 3,
    }
    assert metrics["unresolved_need_case_count"] == 1
    assert metrics["reader_repair_case_count"] == 1
    assert metrics["answer_repair_case_count"] == 0
    assert metrics["answer_fallback_case_count"] == 0
    assert metrics["usage"]["provider_calls"] == 9
    assert metrics["request_bytes"]["maximum"] == 1000
    assert metrics["invariants"] == {
        "all_cases_have_50_passages": True,
        "all_cases_have_one_original_search": True,
        "all_cases_keep_query_language": True,
        "all_requests_within_budget": True,
        "unique_query_ids": True,
    }


def test_summarize_rejects_cross_language_case(tmp_path: Path) -> None:
    module = _load_script()
    run_dir = tmp_path / "run"
    cases_dir = run_dir / "cases"
    cases_dir.mkdir(parents=True)
    case = _case("en-1", "hi")
    (cases_dir / "en-1.json").write_text(json.dumps(case), encoding="utf-8")

    try:
        module.summarize([run_dir], expected_cases=1, expected_languages=("en",))
    except ValueError as exc:
        assert "language" in str(exc)
    else:
        raise AssertionError("cross-language case was accepted")
