import hashlib
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mast_retrieval.research.config import load_research_config
from mast_retrieval.research.queries import SelectedQuery
from mast_retrieval.research.raw_retrieval import (
    FullCorpusRawRetriever,
    rank_evidence,
)
from mast_retrieval.types import Passage, ScoredPassage

QUERY = SelectedQuery(
    qid="en-1",
    language="en",
    text="  untouched query?  ",
    text_sha256=hashlib.sha256(b"  untouched query?  ").hexdigest(),
)


def passage(docid: str, ordinal: int, score: float) -> ScoredPassage:
    passage_id = f"{docid}-p{ordinal}"
    return ScoredPassage(
        Passage(
            passage_id=passage_id,
            docid=docid,
            ordinal=ordinal,
            start_char=ordinal * 10,
            end_char=ordinal * 10 + 9,
            text=f"text for {passage_id}",
            text_sha256=(str(ordinal) * 64)[:64],
        ),
        score,
    )


class FixedScores:
    def __init__(self, values: Sequence[float]) -> None:
        self.values = np.asarray(values, dtype=np.float32)
        self.queries: list[str] = []
        self.passage_ids: list[tuple[str, ...]] = []

    def score_pairs(self, query: str, passages: Sequence[Passage]) -> np.ndarray:
        self.queries.append(query)
        self.passage_ids.append(tuple(row.passage_id for row in passages))
        return self.values


def candidates() -> tuple[ScoredPassage, ...]:
    return (
        passage("d1", 1, 0.99),
        passage("d2", 1, 0.95),
        passage("d3", 1, 0.90),
        passage("d4", 1, 0.85),
        passage("d1", 2, 0.80),
        passage("d1", 3, 0.75),
        passage("d5", 1, 0.70),
        passage("d6", 1, 0.65),
    )


def test_rank_evidence_enforces_document_and_passage_caps() -> None:
    reranker = FixedScores((0.80, 0.99, 0.70, 0.60))

    result = rank_evidence(
        query=QUERY,
        dense_candidates=candidates(),
        reranker=reranker,
        candidate_documents=3,
        passages_per_document=2,
        candidate_passages=4,
        answer_passages=3,
    )

    assert result.retrieved_docids == ("d1", "d2", "d3")
    assert tuple(row.passage.docid for row in result.passages) == (
        "d2",
        "d1",
        "d3",
    )
    assert reranker.queries == ["  untouched query?  "]
    assert reranker.passage_ids == [("d1-p1", "d2-p1", "d3-p1", "d1-p2")]
    assert result.search_audit.original_query is True
    assert result.search_audit.query_sha256 == QUERY.text_sha256


def test_reranker_ties_preserve_dense_order() -> None:
    reranker = FixedScores((0.5, 0.5, 0.5))

    result = rank_evidence(
        query=QUERY,
        dense_candidates=candidates(),
        reranker=reranker,
        candidate_documents=3,
        passages_per_document=1,
        candidate_passages=3,
        answer_passages=3,
    )

    assert tuple(row.passage.passage_id for row in result.passages) == (
        "d1-p1",
        "d2-p1",
        "d3-p1",
    )


def test_duplicate_passage_ids_fail_before_reranking() -> None:
    duplicate = candidates()[0]

    with pytest.raises(ValueError, match="duplicate passage IDs"):
        rank_evidence(
            query=QUERY,
            dense_candidates=(duplicate, duplicate),
            reranker=FixedScores((0.5,)),
            candidate_documents=1,
            passages_per_document=2,
            candidate_passages=1,
            answer_passages=1,
        )


def test_insufficient_candidate_depth_fails() -> None:
    with pytest.raises(ValueError, match="fewer than 4 passages"):
        rank_evidence(
            query=QUERY,
            dense_candidates=candidates()[:3],
            reranker=FixedScores((0.5, 0.4, 0.3)),
            candidate_documents=3,
            passages_per_document=2,
            candidate_passages=4,
            answer_passages=3,
        )


def test_full_retriever_passes_original_query_to_dense_source() -> None:
    config = load_research_config(Path("configs/research/native-control.toml"))
    config = replace(
        config,
        retrieval=replace(
            config.retrieval,
            candidate_documents=3,
            passages_per_document=1,
        ),
        reranking=replace(
            config.reranking,
            candidate_passages=3,
            answer_passages=2,
        ),
    )
    seen: list[str] = []

    def dense_source(query: str) -> tuple[ScoredPassage, ...]:
        seen.append(query)
        return candidates()

    retriever = FullCorpusRawRetriever._with_adapters(
        config=config,
        dense_source=dense_source,
        reranker=FixedScores((0.1, 0.3, 0.2)),
    )

    result = retriever.search(QUERY)

    assert seen == ["  untouched query?  "]
    assert len(result.passages) == 2
