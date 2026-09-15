import hashlib
import json
from pathlib import Path

import pytest

from mast_retrieval.research.config import QuerySelector
from mast_retrieval.research.queries import load_selected_queries


def write_queries(tmp_path: Path) -> Path:
    path = tmp_path / "queries.jsonl"
    rows = (
        {"qid": "en-2", "query": "  untouched query?  "},
        {"qid": "hi-1", "query": "हिंदी प्रश्न"},
        {"qid": "en-1", "query": "another question"},
    )
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def test_language_selection_preserves_source_order(tmp_path: Path) -> None:
    source = write_queries(tmp_path)

    rows = load_selected_queries(source, QuerySelector(language="en", qids=()))

    assert tuple(row.qid for row in rows) == ("en-2", "en-1")
    assert tuple(row.language for row in rows) == ("en", "en")
    assert rows[0].text == "  untouched query?  "
    assert rows[0].text_sha256 == hashlib.sha256(
        b"  untouched query?  "
    ).hexdigest()


def test_explicit_qids_follow_configured_order(tmp_path: Path) -> None:
    source = write_queries(tmp_path)

    rows = load_selected_queries(
        source,
        QuerySelector(language=None, qids=("en-1", "hi-1")),
    )

    assert tuple(row.qid for row in rows) == ("en-1", "hi-1")


def test_language_list_selection_preserves_source_order(tmp_path: Path) -> None:
    source = write_queries(tmp_path)

    rows = load_selected_queries(
        source,
        QuerySelector(language=None, languages=("hi", "en"), qids=()),
    )

    assert tuple(row.qid for row in rows) == ("en-2", "hi-1", "en-1")


def test_missing_explicit_qid_is_rejected(tmp_path: Path) -> None:
    source = write_queries(tmp_path)

    with pytest.raises(ValueError, match="missing requested query IDs: en-99"):
        load_selected_queries(
            source,
            QuerySelector(language=None, qids=("en-99",)),
        )


def test_duplicate_source_qid_is_rejected(tmp_path: Path) -> None:
    source = write_queries(tmp_path)
    source.write_text(
        source.read_text(encoding="utf-8")
        + json.dumps({"qid": "en-2", "query": "different"})
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate source query ID: en-2"):
        load_selected_queries(source, QuerySelector(language="en", qids=()))


@pytest.mark.parametrize(
    "row",
    [
        {"qid": "en-1", "query": "   "},
        {"qid": "malformed", "query": "question"},
        {"qid": "en-1", "query": "question", "extra": True},
        {"qid": 1, "query": "question"},
    ],
)
def test_invalid_source_row_is_rejected(tmp_path: Path, row: object) -> None:
    source = tmp_path / "queries.jsonl"
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_selected_queries(source, QuerySelector(language="en", qids=()))


def test_malformed_json_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "queries.jsonl"
    source.write_text("{not json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid JSON on query line 1"):
        load_selected_queries(source, QuerySelector(language="en", qids=()))
