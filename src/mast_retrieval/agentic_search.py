"""Fixed-cost passage reranking for document-focused agentic search."""

from __future__ import annotations

from collections.abc import Sequence, Set
from dataclasses import dataclass

import numpy as np

from mast_retrieval.reranking import Reranker
from mast_retrieval.types import Passage, ScoredPassage

FIXED_RERANK_PASSAGES = 500
MAX_DOCUMENTS_PER_SEARCH = 5


@dataclass(frozen=True, slots=True)
class SelectedSearchDocument:
    """The best reranked passage anchoring one selected unseen document."""

    docid: str
    best_passage: Passage
    reranker_score: float


@dataclass(frozen=True, slots=True)
class FixedPassageSearchResult:
    """A complete fixed-500 ranking and its distinct document selection."""

    candidate_count: int
    ranked_passages: tuple[ScoredPassage, ...]
    selected_documents: tuple[SelectedSearchDocument, ...]


def rerank_fixed_passages(
    query: str,
    dense_candidates: Sequence[ScoredPassage],
    reranker: Reranker,
    *,
    seen_docids: Set[str] = frozenset(),
    document_limit: int = MAX_DOCUMENTS_PER_SEARCH,
) -> FixedPassageSearchResult:
    """Rerank exactly the first 500 dense passages and choose unseen documents.

    ``dense_candidates`` is ordered best-first by the dense retriever. Extra
    candidates are deliberately ignored. Missing evidence must cause a new
    focused query rather than expansion of this fixed reranking boundary.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be non-empty text")
    if type(document_limit) is not int or not 1 <= document_limit <= 5:
        raise ValueError("document_limit must be between one and five")
    candidates = tuple(dense_candidates)
    if len(candidates) < FIXED_RERANK_PASSAGES:
        raise ValueError("dense candidate pool must contain at least 500 passages")
    fixed = candidates[:FIXED_RERANK_PASSAGES]
    if any(not isinstance(row, ScoredPassage) for row in fixed):
        raise TypeError("dense candidates must contain ScoredPassage records")
    passage_ids = [row.passage.passage_id for row in fixed]
    if len(passage_ids) != len(set(passage_ids)):
        raise ValueError("fixed candidates must have unique passage IDs")
    if any(not np.isfinite(row.score) for row in fixed):
        raise ValueError("dense candidate scores must be finite")
    if any(not isinstance(docid, str) or not docid for docid in seen_docids):
        raise ValueError("seen_docids must contain non-empty strings")

    raw_scores = reranker.score_pairs(
        query,
        tuple(row.passage for row in fixed),
    )
    scores = np.asarray(raw_scores, dtype=np.float64)
    if scores.shape != (FIXED_RERANK_PASSAGES,):
        raise ValueError("reranker must return exactly 500 passage scores")
    if not np.isfinite(scores).all():
        raise ValueError("reranker scores must be finite")

    order = sorted(
        range(FIXED_RERANK_PASSAGES),
        key=lambda index: (-float(scores[index]), index),
    )
    ranked = tuple(
        ScoredPassage(fixed[index].passage, float(scores[index]))
        for index in order
    )
    selected: list[SelectedSearchDocument] = []
    selected_docids = set(seen_docids)
    for row in ranked:
        docid = row.passage.docid
        if docid in selected_docids:
            continue
        selected_docids.add(docid)
        selected.append(
            SelectedSearchDocument(
                docid=docid,
                best_passage=row.passage,
                reranker_score=row.score,
            )
        )
        if len(selected) == document_limit:
            break

    return FixedPassageSearchResult(
        candidate_count=FIXED_RERANK_PASSAGES,
        ranked_passages=ranked,
        selected_documents=tuple(selected),
    )


__all__ = [
    "FIXED_RERANK_PASSAGES",
    "MAX_DOCUMENTS_PER_SEARCH",
    "FixedPassageSearchResult",
    "SelectedSearchDocument",
    "rerank_fixed_passages",
]
