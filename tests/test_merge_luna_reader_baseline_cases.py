from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType


def _load_script() -> ModuleType:
    path = Path("scripts/merge_luna_reader_baseline_cases.py")
    spec = importlib.util.spec_from_file_location("merge_baseline", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _submission(language: str, index: int) -> dict[str, object]:
    return {
        "query_id": f"{language}-{index}",
        "language": language,
        "retriever": "retriever",
        "llm": "openai/gpt-5.6-luna-20260709",
        "tool_call_counts": {"search": 1},
        "retrieved_docids": [["doc-1"]],
        "result": [
            {
                "type": "reasoning",
                "tool_name": None,
                "arguments": None,
                "output": "reason",
            },
            {
                "type": "tool_call",
                "tool_name": "search",
                "arguments": "query",
                "output": "result",
            },
            {
                "type": "output_text",
                "tool_name": None,
                "arguments": "{}",
                "output": "Exact Answer: answer",
            },
        ],
    }


def _write_case(run_dir: Path, language: str, index: int) -> None:
    cases = run_dir / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    qid = f"{language}-{index}"
    envelope = {
        "schema": "mast-research-case-envelope-v2",
        "submission": _submission(language, index),
    }
    (cases / f"{qid}.json").write_text(json.dumps(envelope), encoding="utf-8")


def test_merge_combines_disjoint_partial_runs(tmp_path: Path) -> None:
    module = _load_script()
    first = tmp_path / "first"
    second = tmp_path / "second"
    for language in ("en", "hi"):
        for index in range(1, 26):
            _write_case(first, language, index)
        for index in range(26, 51):
            _write_case(second, language, index)

    manifest = module.merge_cases(
        (first, second),
        tmp_path / "merged",
        expected_languages=("en", "hi"),
        expected_per_language=50,
    )

    assert manifest["case_count"] == 100
    assert manifest["language_case_counts"] == {"en": 50, "hi": 50}
    assert len(list((tmp_path / "merged" / "cases").glob("*.json"))) == 100
    for language in ("en", "hi"):
        rows = [
            json.loads(line)
            for line in (
                tmp_path / "merged" / "submission-files" / f"{language}.jsonl"
            )
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(rows) == 50
        assert {row["query_id"] for row in rows} == {
            f"{language}-{index}" for index in range(1, 51)
        }


def test_merge_rejects_duplicate_query_id(tmp_path: Path) -> None:
    module = _load_script()
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_case(first, "en", 1)
    _write_case(second, "en", 1)

    try:
        module.merge_cases(
            (first, second),
            tmp_path / "merged",
            expected_languages=("en",),
            expected_per_language=1,
        )
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate query ID was accepted")
