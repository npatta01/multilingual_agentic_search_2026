"""Deterministic MAST organizer export from a completed private trajectory."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_STEP_TYPES = {"reasoning", "tool_call", "output_text"}
_TRACE_SCHEMAS = {"mast-deep-research-trace-v1", "mast-deep-research-trace-v2"}


def _language(query_id: str) -> str:
    language, separator, number = query_id.rpartition("-")
    if not separator or not language or not number.isdigit():
        raise ValueError("query_id must use the organizer language-number form")
    return language


def _details(event: Mapping[str, Any]) -> Mapping[str, Any]:
    details = event.get("details")
    return details if isinstance(details, Mapping) else {}


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _matching_final_answer(
    *, row: Mapping[str, Any], events: Sequence[Mapping[str, Any]], query_id: str
) -> None:
    answer = row.get("answer")
    final_events = [event for event in events if event.get("kind") == "final_answer"]
    if not isinstance(answer, Mapping) or len(final_events) != 1:
        raise ValueError(f"run row and trace need one final answer: {query_id}")
    details = _details(final_events[0])
    for field in ("exact_answer", "explanation"):
        if answer.get(field) != details.get(field):
            raise ValueError(f"row and trace {field} mismatch: {query_id}")


def _validate_trace_identity(
    *,
    row: Mapping[str, Any],
    trace: Mapping[str, Any],
    query_id: str,
    llm: str,
) -> list[Mapping[str, Any]]:
    if trace.get("schema") not in _TRACE_SCHEMAS:
        raise ValueError(f"unsupported trace schema: {query_id}")
    metadata = trace.get("metadata")
    if not isinstance(metadata, Mapping) or metadata.get("case_id") != query_id:
        raise ValueError(f"row and trace case_id mismatch: {query_id}")
    models = metadata.get("models")
    if not isinstance(models, Mapping) or models.get("finalizer") != llm:
        raise ValueError(f"row config and trace finalizer model mismatch: {query_id}")
    events = trace.get("events")
    if not isinstance(events, list) or any(
        not isinstance(event, Mapping) for event in events
    ):
        raise ValueError(f"trace has no valid event list: {query_id}")
    terminal_events = [event for event in events if event.get("kind") == "terminal"]
    if len(terminal_events) != 1:
        raise ValueError(f"trace needs one terminal event: {query_id}")
    terminal = _details(terminal_events[0]).get("terminal_reason")
    if terminal != "completed" or row.get("terminal_reason") != "completed":
        raise ValueError(f"cannot export incomplete run: {query_id}")
    _matching_final_answer(row=row, events=events, query_id=query_id)
    return events


def build_mast_submission_record(
    *,
    query_id: str,
    retriever: str,
    llm: str,
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Map observable agent actions into the published multi-round MAST schema."""

    if not retriever.strip() or not llm.strip():
        raise ValueError("retriever and llm labels must be non-empty")
    search_rounds: list[list[str]] = []
    result_steps: list[dict[str, Any]] = [
        {
            "type": "reasoning",
            "tool_name": None,
            "arguments": None,
            "output": (
                "Delegate focused research, inspect retrieved evidence, and "
                "consolidate a source-grounded English answer."
            ),
        }
    ]
    tool_counts: Counter[str] = Counter()
    final_answer: Mapping[str, Any] | None = None

    for event in events:
        kind = event.get("kind")
        details = _details(event)
        if kind in {"search_result", "search_cache_hit"}:
            raw_docids = details.get("document_ids")
            if not isinstance(raw_docids, Sequence) or isinstance(raw_docids, str):
                raise ValueError("search event has no document IDs")
            docids = list(
                dict.fromkeys(
                    value
                    for value in raw_docids
                    if isinstance(value, str) and value.strip()
                )
            )
            if not docids:
                raise ValueError("organizer search round cannot be empty")
            query = details.get("query")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("search event has no query")
            search_rounds.append(docids)
            tool_counts["search"] += 1
            result_steps.append(
                {
                    "type": "tool_call",
                    "tool_name": "search",
                    "arguments": f"query: {_json(query)}",
                    "output": _json({"retrieved_docids": docids}),
                }
            )
        elif kind == "document_read":
            document_id = details.get("document_id")
            focused_question = details.get("focused_question")
            result = details.get("result")
            if not isinstance(document_id, str) or not document_id:
                continue
            compact_result: dict[str, Any] = {"document_id": document_id}
            if isinstance(result, Mapping):
                compact_result["status"] = result.get("status")
                findings = result.get("findings")
                if isinstance(findings, Sequence) and not isinstance(findings, str):
                    compact_result["findings"] = [
                        finding.get("statement")
                        for finding in findings
                        if isinstance(finding, Mapping)
                        and isinstance(finding.get("statement"), str)
                    ]
            tool_counts["read_document"] += 1
            result_steps.append(
                {
                    "type": "tool_call",
                    "tool_name": "read_document",
                    "arguments": _json(
                        {
                            "document_id": document_id,
                            "focused_question": focused_question,
                        }
                    ),
                    "output": _json(compact_result),
                }
            )
        elif kind == "researcher_report":
            result_steps.append(
                {
                    "type": "reasoning",
                    "tool_name": None,
                    "arguments": None,
                    "output": _json(
                        {
                            "role": "focused_researcher",
                            "objective": details.get("objective"),
                            "proposed_answer": details.get("proposed_answer"),
                            "remaining_gaps": details.get("remaining_gaps"),
                            "partial": details.get("partial"),
                        }
                    ),
                }
            )
        elif kind == "lead_packet":
            result_steps.append(
                {
                    "type": "reasoning",
                    "tool_name": None,
                    "arguments": None,
                    "output": _json(
                        {
                            "role": "research_lead",
                            "proposed_answer": details.get("proposed_answer"),
                            "open_needs": details.get("open_needs"),
                            "uncertainty": details.get("uncertainty"),
                        }
                    ),
                }
            )
        elif kind == "final_answer":
            final_answer = details

    if not search_rounds:
        raise ValueError("submission has no successful search rounds")
    if final_answer is None:
        raise ValueError("submission has no final answer")
    exact_answer = final_answer.get("exact_answer")
    explanation = final_answer.get("explanation")
    if not isinstance(exact_answer, str) or not exact_answer.strip():
        raise ValueError("final answer is empty")
    if not isinstance(explanation, str):
        explanation = ""
    explanation = explanation.replace("Exact Answer:", "Exact answer:").strip()
    result_steps.append(
        {
            "type": "output_text",
            "tool_name": None,
            "arguments": None,
            "output": (
                f"Explanation: {explanation} "
                f"Exact Answer: {exact_answer.strip()}"
            ),
        }
    )
    record = {
        "query_id": query_id,
        "language": _language(query_id),
        "retriever": retriever.strip(),
        "llm": llm.strip(),
        "tool_call_counts": dict(tool_counts),
        "retrieved_docids": search_rounds,
        "result": result_steps,
    }
    validate_mast_submission_record(record)
    return record


def validate_mast_submission_record(record: Mapping[str, Any]) -> None:
    """Validate the strict, warning-free subset of the pinned MAST schema."""

    required = {
        "query_id",
        "language",
        "retriever",
        "llm",
        "tool_call_counts",
        "retrieved_docids",
        "result",
    }
    if set(record) != required:
        raise ValueError("submission record fields are invalid")
    query_id = record["query_id"]
    language = record["language"]
    if not isinstance(query_id, str) or not isinstance(language, str):
        raise ValueError("query_id and language must be strings")
    if _language(query_id) != language:
        raise ValueError("query_id language prefix does not match language")
    for field in ("retriever", "llm"):
        if not isinstance(record[field], str) or not record[field].strip():
            raise ValueError(f"{field} must be a non-empty string")
    counts = record["tool_call_counts"]
    rounds = record["retrieved_docids"]
    if not isinstance(counts, Mapping) or any(
        not isinstance(name, str)
        or type(count) is not int
        or count < 0
        for name, count in counts.items()
    ):
        raise ValueError("tool_call_counts is invalid")
    if not isinstance(rounds, list) or any(
        not isinstance(round_ids, list)
        or not round_ids
        or any(not isinstance(docid, str) or not docid for docid in round_ids)
        for round_ids in rounds
    ):
        raise ValueError("retrieved_docids rounds are invalid")
    if counts.get("search") != len(rounds):
        raise ValueError("search count does not match retrieval rounds")
    steps = record["result"]
    if not isinstance(steps, list) or not steps:
        raise ValueError("submission result is empty")
    for step in steps:
        if not isinstance(step, Mapping) or set(step) != {
            "type",
            "tool_name",
            "arguments",
            "output",
        }:
            raise ValueError("submission result step is invalid")
        if step["type"] not in _STEP_TYPES:
            raise ValueError("submission result step type is invalid")
        if not isinstance(step["output"], str) or not step["output"].strip():
            raise ValueError("submission result output is empty")
    final = steps[-1]
    if final["type"] != "output_text" or final["output"].count("Exact Answer:") != 1:
        raise ValueError("submission has no unique final exact answer")


def export_mast_submission_files(
    *,
    rows: Sequence[Mapping[str, Any]],
    output_directory: Path,
    retriever: str,
    llm: str,
) -> dict[str, int]:
    """Write one organizer JSONL file per language from successful private runs."""

    if not rows:
        raise ValueError("cannot export an empty run")
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError(
            f"refusing to mix submissions in nonempty directory: {output_directory}"
        )
    records_by_language: dict[str, list[dict[str, Any]]] = {}
    seen_query_ids: set[str] = set()
    for row in rows:
        query_id = row.get("case_id")
        trace_path = row.get("trace_path")
        if not isinstance(query_id, str) or not query_id:
            raise ValueError("run row has no case_id")
        if query_id in seen_query_ids:
            raise ValueError(f"duplicate case_id: {query_id}")
        seen_query_ids.add(query_id)
        if row.get("error_type") is not None:
            raise ValueError(f"cannot export failed run: {query_id}")
        if not isinstance(trace_path, str) or not trace_path:
            raise ValueError(f"run row has no trace_path: {query_id}")
        try:
            trace = json.loads(Path(trace_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not read trace for {query_id}: {exc}") from exc
        if not isinstance(trace, Mapping):
            raise ValueError(f"trace is not an object: {query_id}")
        events = _validate_trace_identity(
            row=row,
            trace=trace,
            query_id=query_id,
            llm=llm,
        )
        record = build_mast_submission_record(
            query_id=query_id,
            retriever=retriever,
            llm=llm,
            events=events,
        )
        records_by_language.setdefault(record["language"], []).append(record)

    output_directory.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for language, records in sorted(records_by_language.items()):
        records.sort(key=lambda record: record["query_id"])
        target = output_directory / f"{language}.jsonl"
        temporary = target.with_suffix(".jsonl.tmp")
        temporary.write_text(
            "".join(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                for record in records
            ),
            encoding="utf-8",
        )
        temporary.replace(target)
        counts[language] = len(records)
    return counts


__all__ = [
    "build_mast_submission_record",
    "export_mast_submission_files",
    "validate_mast_submission_record",
]
