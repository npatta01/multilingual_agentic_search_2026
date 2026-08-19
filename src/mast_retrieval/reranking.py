"""Fixed-candidate document reranking utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from mast_retrieval.models.base import FloatArray
from mast_retrieval.types import Passage, QueryRecord, RankedDocument


@runtime_checkable
class Reranker(Protocol):
    """Narrow scoring interface shared by Qwen adapters and test fakes."""

    def score_pairs(
        self,
        query: str | QueryRecord,
        passages: Sequence[Passage],
    ) -> FloatArray:
        """Return one score per passage in input order."""


def rerank_documents(
    documents: Sequence[RankedDocument],
    reranker: Reranker,
    query: str | QueryRecord = "",
    *,
    max_passages: int = 2,
) -> tuple[RankedDocument, ...]:
    """Rerank the supplied fixed candidate set at document level.

    The caller supplies the exact query condition used during retrieval.  No
    query translation or oracle substitution happens here.  All retained
    passages are scored once, a document receives its maximum passage score,
    and output order is score descending followed by ``docid`` ascending.
    Candidate documents are never added, removed, or deduplicated silently.
    """

    if isinstance(max_passages, bool) or not isinstance(max_passages, int):
        raise ValueError("max_passages must be an integer")
    if max_passages <= 0 or max_passages > 2:
        raise ValueError("max_passages must be between one and two")
    values = tuple(documents)
    if len(values) > 100:
        raise ValueError("reranking supports at most 100 candidate documents")
    if any(not isinstance(document, RankedDocument) for document in values):
        raise TypeError("reranking candidates must be RankedDocument records")
    docids = [document.docid for document in values]
    if len(set(docids)) != len(docids):
        raise ValueError("reranking candidates must have unique docids")
    if any(len(document.passages) == 0 for document in values):
        raise ValueError("reranking candidates must retain at least one passage")
    if any(len(document.passages) > max_passages for document in values):
        raise ValueError("candidates may contain at most two passages per document")

    flattened = tuple(
        scored.passage for document in values for scored in document.passages
    )
    if any(not isinstance(item, Passage) for item in flattened):
        raise TypeError("reranking candidates must contain Passage records")
    raw_scores = reranker.score_pairs(query, flattened)
    scores = np.asarray(raw_scores, dtype=np.float64)
    if scores.shape != (len(flattened),):
        raise ValueError(
            "reranker returned one score per passage; "
            f"expected {len(flattened)}, got shape {scores.shape}"
        )
    if not np.isfinite(scores).all():
        raise ValueError("reranker scores must be finite")

    reranked: list[RankedDocument] = []
    offset = 0
    for document in values:
        count = len(document.passages)
        document_score = float(np.max(scores[offset : offset + count]))
        reranked.append(
            RankedDocument(
                docid=document.docid,
                score=document_score,
                passages=document.passages,
            )
        )
        offset += count
    reranked.sort(key=lambda item: (-item.score, item.docid))
    return tuple(reranked)


__all__ = ["Reranker", "rerank_documents"]
