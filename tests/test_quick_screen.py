from __future__ import annotations

import hashlib

import numpy as np

from mast_retrieval.quick_screen import rank_exact_documents, summarize_rankings
from mast_retrieval.types import Passage, QueryRecord


def _passage(index: int, docid: str) -> Passage:
    text = f"passage {index}"
    return Passage(
        passage_id=f"p{index}",
        docid=docid,
        ordinal=index,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


def test_exact_screen_ranks_unique_documents_and_keeps_two_passages() -> None:
    passages = (
        _passage(0, "d1"),
        _passage(1, "d1"),
        _passage(2, "d2"),
        _passage(3, "d3"),
    )
    passage_vectors = np.asarray(
        [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [0.5, 0.5]],
        dtype=np.float32,
    )
    query_vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    rankings = rank_exact_documents(
        query_vectors,
        passage_vectors,
        passages,
        top_documents=2,
        passages_per_document=2,
        device="cpu",
    )

    assert [[row.docid for row in ranking] for ranking in rankings] == [
        ["d1", "d3"],
        ["d2", "d3"],
    ]
    assert [row.passage.passage_id for row in rankings[0][0].passages] == [
        "p0",
        "p1",
    ]


def test_screen_summary_is_plaintext_free_and_scores_each_query() -> None:
    passages = (_passage(0, "d1"), _passage(1, "d2"), _passage(2, "d3"))
    rankings = rank_exact_documents(
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        np.asarray([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32),
        passages,
        top_documents=3,
        device="cpu",
    )
    queries = (
        QueryRecord("ar-1", "1", "ar", "native", "private first", "h1"),
        QueryRecord("sw-2", "2", "sw", "native", "private second", "h2"),
    )

    result = summarize_rankings(
        queries,
        rankings,
        evidence_qrels={"1": {"d1", "d3"}, "2": {"d2"}},
        gold_qrels={"1": {"d1"}, "2": {"d2"}},
    )

    assert result["overall"]["evidence_recall_at_1"] == 0.75
    assert result["overall"]["gold_recall_at_1"] == 1.0
    assert result["by_language"]["ar"]["query_count"] == 1
    assert "private first" not in repr(result)
