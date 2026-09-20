from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from mast_retrieval.lexical import BM25Index, bm25_documents, tokenize
from mast_retrieval.types import Passage, QueryRecord


def passage(pid: str, docid: str, text: str) -> Passage:
    return Passage(
        passage_id=pid,
        docid=docid,
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


def test_english_tokenization_is_case_and_punctuation_stable() -> None:
    assert tokenize("The quick, brown foxes' search!") == (
        "the",
        "quick",
        "brown",
        "foxes",
        "search",
    )


def test_bm25_scores_and_ties_are_deterministic() -> None:
    passages = (
        passage("p2", "d2", "search result"),
        passage("p1", "d1", "search result"),
        passage("p3", "d3", "unrelated"),
    )
    index = BM25Index(passages)
    first = index.search("search", k=2)
    second = index.search("search", k=2)
    assert type(index._retriever).__module__.startswith("bm25s")
    assert [item.passage.passage_id for item in first] == ["p1", "p2"]
    assert [item.score for item in first] == [item.score for item in second]


def test_sparse_bm25_uses_same_unicode_casefold_for_corpus_and_query() -> None:
    index = BM25Index(
        (
            passage("p1", "d1", "Straße award"),
            passage("p2", "d2", "unrelated material"),
        )
    )

    lower = index.search("straße", k=2)
    upper = index.search("STRASSE", k=2)

    assert lower[0].passage.passage_id == "p1"
    assert upper[0].passage.passage_id == "p1"
    assert lower[0].score > 0
    assert upper[0].score == lower[0].score


def test_document_budget_uses_shared_aggregation_and_expands_pages() -> None:
    passages = tuple(
        passage(f"p{index}", docid, text)
        for index, (docid, text) in enumerate(
            (
                ("d1", "search search search"),
                ("d1", "search"),
                ("d2", "search result"),
                ("d3", "search result"),
            )
        )
    )
    result = bm25_documents(BM25Index(passages), "search", unique_documents=2)
    assert [item.docid for item in result] == ["d1", "d2"]
    assert len(result[0].passages) <= 2


def test_bm25_condition_labels_keep_native_weak_and_english_controls() -> None:
    index = BM25Index((passage("p1", "d1", "English query"),))
    native = QueryRecord("de-1", "1", "de", "native", "de frage", "a" * 64)
    mt = QueryRecord("de-1", "1", "de", "mt_en", "English query", "b" * 64)
    oracle = QueryRecord("en-1", "1", "en", "oracle_en", "English query", "c" * 64)
    assert index.condition_label(native) == "native_weak"
    assert index.condition_label(mt) == "mt_en"
    assert index.condition_label(oracle) == "oracle_en"


def test_bm25_round_trip_preserves_passage_order(tmp_path: Path) -> None:
    passages = (
        passage("p1", "d1", "rare token alpha"),
        passage("p2", "d2", "rare token beta"),
        passage("p3", "d3", "ordinary gamma"),
        passage("p4", "d4", "unrelated delta"),
    )
    original = BM25Index(passages)
    original.save(tmp_path / "bm25")

    restored = BM25Index.load(tmp_path / "bm25", passages, mmap=True)

    for query in ("rare token", "gamma", "missing"):
        assert restored.search(query, 3) == original.search(query, 3)


def test_bm25_load_rejects_changed_passage_order(tmp_path: Path) -> None:
    passages = (
        passage("p1", "d1", "rare token alpha"),
        passage("p2", "d2", "rare token beta"),
    )
    BM25Index(passages).save(tmp_path / "bm25")

    with pytest.raises(ValueError, match="passage identity"):
        BM25Index.load(tmp_path / "bm25", tuple(reversed(passages)), mmap=True)


def test_document_search_preserves_requested_passage_budget() -> None:
    passages = (
        passage("p1", "d1", "search search search"),
        passage("p2", "d1", "search search"),
        passage("p3", "d1", "search"),
        passage("p4", "d2", "other"),
    )

    result = BM25Index(passages).search_documents(
        "search", unique_documents=1, max_passages=3
    )

    assert [item.passage.passage_id for item in result[0].passages] == [
        "p1",
        "p2",
        "p3",
    ]
