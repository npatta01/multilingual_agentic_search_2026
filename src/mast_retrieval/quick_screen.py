"""Small exact-retrieval path for the one-shard decision experiment."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Literal

import numpy as np

from mast_retrieval.metrics import ndcg_at_k, recall_at_k
from mast_retrieval.types import Passage, QueryRecord, RankedDocument, ScoredPassage


def _score_batches(
    queries: np.ndarray,
    passages: np.ndarray,
    device: Literal["cpu", "cuda"],
    batch_size: int,
) -> Iterator[np.ndarray]:
    if device == "cpu":
        for start in range(0, len(queries), batch_size):
            yield np.asarray(
                queries[start : start + batch_size] @ passages.T,
                dtype=np.float32,
            )
        return
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - GPU runtime dependency.
        raise RuntimeError("torch is required for CUDA exact retrieval") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA exact retrieval requested without a CUDA device")
    passage_tensor = torch.as_tensor(passages, dtype=torch.float32, device="cuda")
    for start in range(0, len(queries), batch_size):
        query_tensor = torch.as_tensor(
            queries[start : start + batch_size],
            dtype=torch.float32,
            device="cuda",
        )
        with torch.inference_mode():
            scores = query_tensor @ passage_tensor.T
        yield np.asarray(scores.cpu().numpy(), dtype=np.float32)


def rank_exact_documents(
    query_vectors: np.ndarray,
    passage_vectors: np.ndarray,
    passages: Sequence[Passage],
    *,
    top_documents: int,
    passages_per_document: int = 2,
    device: Literal["cpu", "cuda"] = "cpu",
    query_batch_size: int = 256,
) -> tuple[tuple[RankedDocument, ...], ...]:
    """Score all passages exactly, then rank unique documents by max score."""

    queries = np.asarray(query_vectors, dtype=np.float32)
    vectors = np.asarray(passage_vectors, dtype=np.float32)
    if queries.ndim != 2 or vectors.ndim != 2:
        raise ValueError("query and passage vectors must be two-dimensional")
    if queries.shape[1] != vectors.shape[1]:
        raise ValueError("query and passage vector dimensions must match")
    if vectors.shape[0] != len(passages):
        raise ValueError("passage vector rows must match passage records")
    if not np.isfinite(queries).all() or not np.isfinite(vectors).all():
        raise ValueError("retrieval vectors must be finite")
    if type(top_documents) is not int or top_documents <= 0:
        raise ValueError("top_documents must be a positive integer")
    if type(passages_per_document) is not int or passages_per_document <= 0:
        raise ValueError("passages_per_document must be a positive integer")
    if type(query_batch_size) is not int or query_batch_size <= 0:
        raise ValueError("query_batch_size must be a positive integer")
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")

    doc_indexes: dict[str, int] = {}
    passage_doc_indexes = np.empty(len(passages), dtype=np.int64)
    passage_indexes_by_doc: list[list[int]] = []
    for passage_index, passage in enumerate(passages):
        doc_index = doc_indexes.get(passage.docid)
        if doc_index is None:
            doc_index = len(doc_indexes)
            doc_indexes[passage.docid] = doc_index
            passage_indexes_by_doc.append([])
        passage_doc_indexes[passage_index] = doc_index
        passage_indexes_by_doc[doc_index].append(passage_index)
    docids = np.asarray(tuple(doc_indexes), dtype=object)
    passage_ids = np.asarray(
        [passage.passage_id for passage in passages], dtype=object
    )

    results: list[tuple[RankedDocument, ...]] = []
    for score_batch in _score_batches(queries, vectors, device, query_batch_size):
        for query_scores in score_batch:
            document_scores = np.full(len(docids), -np.inf, dtype=np.float32)
            np.maximum.at(document_scores, passage_doc_indexes, query_scores)
            ranked_doc_indexes = np.lexsort((docids, -document_scores))[
                :top_documents
            ]
            ranked: list[RankedDocument] = []
            for doc_index in ranked_doc_indexes:
                indexes = np.asarray(
                    passage_indexes_by_doc[int(doc_index)], dtype=np.int64
                )
                local_order = np.lexsort(
                    (passage_ids[indexes], -query_scores[indexes])
                )[:passages_per_document]
                selected_indexes = indexes[local_order]
                retained = tuple(
                    ScoredPassage(
                        passage=passages[int(passage_index)],
                        score=float(query_scores[int(passage_index)]),
                    )
                    for passage_index in selected_indexes
                )
                ranked.append(
                    RankedDocument(
                        docid=str(docids[int(doc_index)]),
                        score=float(document_scores[int(doc_index)]),
                        passages=retained,
                    )
                )
            results.append(tuple(ranked))
    return tuple(results)


def _row_metrics(
    query: QueryRecord,
    ranking: Sequence[RankedDocument],
    evidence_qrels: dict[str, set[str] | frozenset[str]],
    gold_qrels: dict[str, set[str] | frozenset[str]],
) -> dict[str, str | float]:
    keyed_ranking = {query.qid: ranking}
    metrics: dict[str, str | float] = {
        "qid": query.qid,
        "source_qid": query.source_qid,
        "language": query.language,
        "condition": query.condition,
        "text_sha256": query.text_sha256,
    }
    for name, qrels in (("evidence", evidence_qrels), ("gold", gold_qrels)):
        for cutoff in (1, 10, 50, 100, 200):
            value = recall_at_k(keyed_ranking, qrels, cutoff)
            if value.evaluated_queries != 1:
                raise ValueError(f"{name} qrels missing for query {query.source_qid}")
            metrics[f"{name}_recall_at_{cutoff}"] = value.value
        value = ndcg_at_k(keyed_ranking, qrels, 10)
        if value.evaluated_queries != 1:
            raise ValueError(f"{name} qrels missing for query {query.source_qid}")
        metrics[f"{name}_ndcg_at_10"] = value.value
    return metrics


def _aggregate(rows: Sequence[dict[str, str | float]]) -> dict[str, float | int]:
    metric_names = sorted(
        key
        for key in rows[0]
        if key.startswith(("evidence_", "gold_"))
    )
    return {
        "query_count": len(rows),
        **{
            name: float(sum(float(row[name]) for row in rows) / len(rows))
            for name in metric_names
        },
    }


def summarize_rankings(
    queries: Sequence[QueryRecord],
    rankings: Sequence[Sequence[RankedDocument]],
    *,
    evidence_qrels: dict[str, set[str] | frozenset[str]],
    gold_qrels: dict[str, set[str] | frozenset[str]],
) -> dict[str, object]:
    """Create query-level and macro metrics without retaining query plaintext."""

    if not queries or len(queries) != len(rankings):
        raise ValueError("queries and rankings must be non-empty and aligned")
    rows = [
        _row_metrics(query, ranking, evidence_qrels, gold_qrels)
        for query, ranking in zip(queries, rankings, strict=True)
    ]
    languages = sorted({query.language for query in queries})
    conditions = sorted({query.condition for query in queries})
    return {
        "overall": _aggregate(rows),
        "by_language": {
            language: _aggregate(
                [row for row in rows if row["language"] == language]
            )
            for language in languages
        },
        "by_condition": {
            condition: _aggregate(
                [row for row in rows if row["condition"] == condition]
            )
            for condition in conditions
        },
        "rows": rows,
    }


__all__ = ["rank_exact_documents", "summarize_rankings"]
