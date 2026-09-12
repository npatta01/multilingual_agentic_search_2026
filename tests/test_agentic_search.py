from __future__ import annotations

import numpy as np
import pytest

from mast_retrieval.agentic_search import (
    FIXED_RERANK_PASSAGES,
    rerank_fixed_passages,
)
from mast_retrieval.types import Passage, ScoredPassage


class RecordingReranker:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.queries: list[str] = []
        self.passages: list[tuple[Passage, ...]] = []

    def score_pairs(
        self, query: str, passages: tuple[Passage, ...]
    ) -> np.ndarray:
        self.queries.append(query)
        self.passages.append(passages)
        return np.asarray(self.scores[: len(passages)], dtype=np.float32)


def _candidate(index: int, *, docid: str | None = None) -> ScoredPassage:
    text = f"passage {index}"
    passage = Passage(
        passage_id=f"P{index:04d}",
        docid=docid or f"D{index:04d}",
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=f"{index:064x}"[-64:],
    )
    return ScoredPassage(passage=passage, score=float(1_000 - index))


def test_reranks_exactly_first_500_dense_passages() -> None:
    candidates = tuple(_candidate(index) for index in range(501))
    scores = [float(index) for index in range(FIXED_RERANK_PASSAGES)]
    reranker = RecordingReranker(scores)

    result = rerank_fixed_passages("focused evidence query", candidates, reranker)

    assert FIXED_RERANK_PASSAGES == 500
    assert result.candidate_count == 500
    assert len(result.ranked_passages) == 500
    assert reranker.queries == ["focused evidence query"]
    assert len(reranker.passages[0]) == 500
    assert all(
        row.passage.passage_id != "P0500" for row in result.ranked_passages
    )
    assert result.ranked_passages[0].passage.passage_id == "P0499"


def test_selects_five_distinct_unseen_documents_from_reranked_passages() -> None:
    candidates = [
        _candidate(0, docid="seen"),
        _candidate(1, docid="repeated"),
        _candidate(2, docid="repeated"),
        *(_candidate(index) for index in range(3, 500)),
    ]
    scores = [1_000.0 - index for index in range(500)]
    reranker = RecordingReranker(scores)

    result = rerank_fixed_passages(
        "focused evidence query",
        candidates,
        reranker,
        seen_docids={"seen"},
    )

    assert [row.docid for row in result.selected_documents] == [
        "repeated",
        "D0003",
        "D0004",
        "D0005",
        "D0006",
    ]
    assert result.selected_documents[0].best_passage.passage_id == "P0001"
    assert len({row.docid for row in result.selected_documents}) == 5


def test_rejects_a_pool_smaller_than_the_fixed_boundary() -> None:
    candidates = tuple(_candidate(index) for index in range(499))

    with pytest.raises(ValueError, match="at least 500"):
        rerank_fixed_passages(
            "focused evidence query",
            candidates,
            RecordingReranker([0.0] * 499),
        )


def test_rejects_duplicate_passage_ids_inside_the_fixed_boundary() -> None:
    candidates = [_candidate(index) for index in range(500)]
    candidates[-1] = candidates[0]

    with pytest.raises(ValueError, match="unique passage IDs"):
        rerank_fixed_passages(
            "focused evidence query",
            candidates,
            RecordingReranker([0.0] * 500),
        )


@pytest.mark.parametrize("document_limit", [0, 6])
def test_document_limit_remains_bounded(document_limit: int) -> None:
    candidates = tuple(_candidate(index) for index in range(500))

    with pytest.raises(ValueError, match="between one and five"):
        rerank_fixed_passages(
            "focused evidence query",
            candidates,
            RecordingReranker([0.0] * 500),
            document_limit=document_limit,
        )
