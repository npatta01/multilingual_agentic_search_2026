"""Load untouched private query text and apply a validated selector."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mast_retrieval.research.config import QuerySelector

_QID = re.compile(r"^(?P<language>[a-z]{2,3})-[^\s]+$")


@dataclass(frozen=True, slots=True)
class SelectedQuery:
    qid: str
    language: str
    text: str
    text_sha256: str


def _selected_query(row: Any, *, line_number: int) -> SelectedQuery:
    if not isinstance(row, dict) or frozenset(row) != {"qid", "query"}:
        raise ValueError(f"query line {line_number} must contain exactly qid and query")
    qid = row["qid"]
    text = row["query"]
    if not isinstance(qid, str):
        raise ValueError(f"query line {line_number} qid must be text")
    match = _QID.fullmatch(qid)
    if match is None:
        raise ValueError(f"query line {line_number} has malformed qid")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"query line {line_number} has empty query text")
    return SelectedQuery(
        qid=qid,
        language=match.group("language"),
        text=text,
        text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def load_selected_queries(
    path: Path, selector: QuerySelector
) -> tuple[SelectedQuery, ...]:
    """Read JSONL once and select rows without normalizing their query text."""

    rows: list[SelectedQuery] = []
    by_qid: dict[str, SelectedQuery] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"could not read private query source {path}: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on query line {line_number}") from exc
        row = _selected_query(raw, line_number=line_number)
        if row.qid in by_qid:
            raise ValueError(f"duplicate source query ID: {row.qid}")
        by_qid[row.qid] = row
        rows.append(row)

    selectors = sum(
        (
            selector.language is not None,
            bool(selector.languages),
            bool(selector.qids),
        )
    )
    if selectors != 1:
        raise ValueError("query selector must contain exactly one selection")

    if selector.language is not None:
        selected = tuple(row for row in rows if row.language == selector.language)
        if not selected:
            raise ValueError(
                f"query selection is empty for language {selector.language}"
            )
        return selected

    if selector.languages:
        allowed = set(selector.languages)
        selected = tuple(row for row in rows if row.language in allowed)
        if not selected:
            listed = ", ".join(selector.languages)
            raise ValueError(f"query selection is empty for languages {listed}")
        return selected

    missing = tuple(qid for qid in selector.qids if qid not in by_qid)
    if missing:
        raise ValueError(f"missing requested query IDs: {', '.join(missing)}")
    selected = tuple(by_qid[qid] for qid in selector.qids)
    if not selected:
        raise ValueError("query selection is empty")
    return selected


__all__ = ["SelectedQuery", "load_selected_queries"]
