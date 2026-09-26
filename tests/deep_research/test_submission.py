import json
from pathlib import Path

import pytest

from mast_retrieval.deep_research.submission import (
    build_mast_submission_record,
    export_mast_submission_files,
    validate_mast_submission_record,
)


def _events() -> list[dict[str, object]]:
    return [
        {
            "kind": "search_result",
            "details": {"query": "original question", "document_ids": ["7", "8"]},
        },
        {
            "kind": "document_read",
            "details": {
                "document_id": "7",
                "focused_question": "Who founded it?",
                "result": {
                    "status": "complete",
                    "findings": [{"statement": "Ada founded it."}],
                },
            },
        },
        {
            "kind": "search_cache_hit",
            "details": {"query": "founder", "document_ids": ["7"]},
        },
        {
            "kind": "researcher_report",
            "details": {
                "objective": "Find the founder",
                "proposed_answer": "Ada",
                "remaining_gaps": [],
                "partial": False,
            },
        },
        {
            "kind": "lead_packet",
            "details": {
                "proposed_answer": "Ada",
                "open_needs": [],
                "uncertainty": None,
            },
        },
        {
            "kind": "final_answer",
            "details": {"exact_answer": "Ada", "explanation": "Doc 7 names Ada."},
        },
        {
            "kind": "terminal",
            "details": {"terminal_reason": "completed"},
        },
    ]


def _private_row(trace_path: Path) -> dict[str, object]:
    return {
        "case_id": "cy-553",
        "answer": {"exact_answer": "Ada", "explanation": "Doc 7 names Ada."},
        "terminal_reason": "completed",
        "trace_path": str(trace_path),
    }


def _write_trace(path: Path, *, case_id: str = "cy-553") -> None:
    path.write_text(
        json.dumps(
            {
                "schema": "mast-deep-research-trace-v2",
                "metadata": {
                    "case_id": case_id,
                    "models": {"finalizer": "openai/gpt-6-luna-pro"},
                },
                "events": _events(),
            }
        ),
        encoding="utf-8",
    )


def test_builds_multi_round_organizer_record_from_observable_trace() -> None:
    record = build_mast_submission_record(
        query_id="cy-553",
        retriever="hybrid-reranked",
        llm="openai/gpt-6-luna-pro",
        events=_events(),
    )

    assert record["language"] == "cy"
    assert record["tool_call_counts"] == {"search": 2, "read_document": 1}
    assert record["retrieved_docids"] == [["7", "8"], ["7"]]
    assert record["result"][-1]["output"].endswith("Exact Answer: Ada")
    validate_mast_submission_record(record)


def test_existing_live_trace_exports_without_private_raw_documents() -> None:
    path = Path(
        "artifacts/private/deep-research-canary-1ff3a9c/cy-553/trajectory.json"
    )
    if not path.exists():
        pytest.skip("private live trace is not present")
    trace = json.loads(path.read_text(encoding="utf-8"))

    record = build_mast_submission_record(
        query_id="cy-553",
        retriever="hybrid-reranked",
        llm="openai/gpt-6-luna-pro",
        events=trace["events"],
    )

    assert record["tool_call_counts"]["search"] == 25
    assert record["tool_call_counts"]["read_document"] == 8
    assert len(record["retrieved_docids"]) == 25
    assert "Exact Answer: Femi Aghedo" in record["result"][-1]["output"]


def test_rejects_empty_search_round() -> None:
    events = _events()
    events[0]["details"] = {"query": "question", "document_ids": []}

    with pytest.raises(ValueError, match="cannot be empty"):
        build_mast_submission_record(
            query_id="cy-553",
            retriever="hybrid-reranked",
            llm="openai/gpt-6-luna-pro",
            events=events,
        )


def test_exports_language_files_from_private_trace_rows(tmp_path: Path) -> None:
    trace_path = tmp_path / "trace.json"
    _write_trace(trace_path)

    counts = export_mast_submission_files(
        rows=[_private_row(trace_path)],
        output_directory=tmp_path / "submission",
        retriever="hybrid-reranked",
        llm="openai/gpt-6-luna-pro",
    )

    assert counts == {"cy": 1}
    rows = [
        json.loads(line)
        for line in (tmp_path / "submission" / "cy.jsonl").read_text().splitlines()
    ]
    assert rows[0]["query_id"] == "cy-553"
    validate_mast_submission_record(rows[0])


def test_export_refuses_failed_run(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot export failed run"):
        export_mast_submission_files(
            rows=[{"case_id": "cy-553", "error_type": "RuntimeError"}],
            output_directory=tmp_path / "submission",
            retriever="hybrid-reranked",
            llm="openai/gpt-6-luna-pro",
        )


def test_export_refuses_duplicate_case_ids(tmp_path: Path) -> None:
    trace_path = tmp_path / "trace.json"
    _write_trace(trace_path)
    row = _private_row(trace_path)

    with pytest.raises(ValueError, match="duplicate case_id"):
        export_mast_submission_files(
            rows=[row, row],
            output_directory=tmp_path / "submission",
            retriever="hybrid-reranked",
            llm="openai/gpt-6-luna-pro",
        )


def test_export_rejects_stale_trace_for_another_case(tmp_path: Path) -> None:
    trace_path = tmp_path / "trace.json"
    _write_trace(trace_path, case_id="cy-999")

    with pytest.raises(ValueError, match="case_id mismatch"):
        export_mast_submission_files(
            rows=[_private_row(trace_path)],
            output_directory=tmp_path / "submission",
            retriever="hybrid-reranked",
            llm="openai/gpt-6-luna-pro",
        )


def test_export_rejects_answer_mismatch(tmp_path: Path) -> None:
    trace_path = tmp_path / "trace.json"
    _write_trace(trace_path)
    row = _private_row(trace_path)
    row["answer"] = {"exact_answer": "Grace", "explanation": "Different."}

    with pytest.raises(ValueError, match="exact_answer mismatch"):
        export_mast_submission_files(
            rows=[row],
            output_directory=tmp_path / "submission",
            retriever="hybrid-reranked",
            llm="openai/gpt-6-luna-pro",
        )
