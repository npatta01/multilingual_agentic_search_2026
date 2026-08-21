"""Small exact-retrieval path for the one-shard decision experiment."""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from mast_retrieval.chunking import passage_manifest_hash
from mast_retrieval.embedding import (
    EmbeddingManifest,
    iter_embedding_batches,
    read_embedding_manifest,
)
from mast_retrieval.metrics import ndcg_at_k, recall_at_k
from mast_retrieval.types import Passage, QueryRecord, RankedDocument, ScoredPassage


def _embedding_provenance(manifest: EmbeddingManifest) -> tuple[object, ...]:
    return (
        manifest.schema,
        manifest.model_id,
        manifest.model_revision,
        manifest.tokenizer_revision,
        manifest.config_hash,
        manifest.inference_dtype,
        manifest.model_batch_size,
        manifest.dimension,
        manifest.dtype,
        manifest.batch_size,
    )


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


def rank_exact_manifests(
    query_vectors: np.ndarray,
    shards: Sequence[
        tuple[EmbeddingManifest | Path, Sequence[Passage]]
    ],
    *,
    top_documents: int,
    passages_per_document: int = 2,
    device: Literal["cpu", "cuda"] = "cpu",
    query_batch_size: int = 128,
    normalized: bool = False,
    stats: MutableMapping[str, int | bool] | None = None,
) -> tuple[tuple[RankedDocument, ...], ...]:
    """Globally rank documents while streaming verified manifest batches."""

    queries = np.asarray(query_vectors, dtype=np.float32)
    if queries.ndim != 2 or not np.isfinite(queries).all():
        raise ValueError("query vectors must be a finite two-dimensional array")
    if not shards:
        raise ValueError("at least one embedding manifest is required")
    if type(top_documents) is not int or top_documents <= 0:
        raise ValueError("top_documents must be a positive integer")
    if type(passages_per_document) is not int or passages_per_document <= 0:
        raise ValueError("passages_per_document must be a positive integer")
    if type(query_batch_size) is not int or query_batch_size <= 0:
        raise ValueError("query_batch_size must be a positive integer")
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if normalized:
        query_norms = np.linalg.norm(queries, axis=1)
        if not np.allclose(query_norms, 1.0, rtol=0.0, atol=1e-4):
            raise ValueError("query vectors are not unit-normalized")
    manifest_addresses: set[str] = set()
    if stats is not None:
        stats.clear()
        stats.update(
            {
                "batch_reads": 0,
                "concatenated_vector_matrix": False,
                "distinct_manifest_addresses": 0,
                "manifest_reads": 0,
                "maximum_vector_batch_bytes": 0,
                "maximum_vector_batch_rows": 0,
                "streaming": True,
            }
        )

    manifests: list[EmbeddingManifest] = []
    shard_indexes: list[np.ndarray] = []
    unique_passages: list[Passage] = []
    passage_indexes: dict[str, int] = {}
    dimension: int | None = None
    provenance: tuple[object, ...] | None = None
    for source, shard_passages in shards:
        if isinstance(source, Path):
            manifest_addresses.add(str(source.resolve()))
            if stats is not None:
                stats["manifest_reads"] = int(stats["manifest_reads"]) + 1
        manifest = (
            source
            if isinstance(source, EmbeddingManifest)
            else read_embedding_manifest(source)
        )
        passage_values = tuple(shard_passages)
        if (
            not manifest.complete
            or manifest.total_rows != len(passage_values)
            or manifest.passage_manifest_hash
            != passage_manifest_hash(passage_values)
        ):
            raise ValueError("embedding manifest does not match its passages")
        if dimension is None:
            dimension = manifest.dimension
            provenance = _embedding_provenance(manifest)
        if manifest.dimension != dimension:
            raise ValueError("embedding manifests have incompatible dimensions")
        if _embedding_provenance(manifest) != provenance:
            raise ValueError("embedding manifests have incompatible provenance")
        passage_global_indexes: list[int] = []
        for passage in passage_values:
            index = passage_indexes.get(passage.passage_id)
            if index is None:
                index = len(unique_passages)
                passage_indexes[passage.passage_id] = index
                unique_passages.append(passage)
            elif unique_passages[index] != passage:
                raise ValueError("duplicate passage ID has conflicting metadata")
            passage_global_indexes.append(index)
        manifests.append(manifest)
        shard_indexes.append(np.asarray(passage_global_indexes, dtype=np.int64))
    if stats is not None:
        stats["distinct_manifest_addresses"] = len(manifest_addresses)
    assert dimension is not None
    if queries.shape[1] != dimension:
        raise ValueError("query and passage vector dimensions must match")

    doc_indexes: dict[str, int] = {}
    passage_doc_indexes = np.empty(len(unique_passages), dtype=np.int64)
    passage_indexes_by_doc: list[list[int]] = []
    for passage_index, passage in enumerate(unique_passages):
        doc_index = doc_indexes.get(passage.docid)
        if doc_index is None:
            doc_index = len(doc_indexes)
            doc_indexes[passage.docid] = doc_index
            passage_indexes_by_doc.append([])
        passage_doc_indexes[passage_index] = doc_index
        passage_indexes_by_doc[doc_index].append(passage_index)
    docids = np.asarray(tuple(doc_indexes), dtype=object)
    passage_ids = np.asarray(
        [passage.passage_id for passage in unique_passages], dtype=object
    )

    runtime_torch: Any | None = None
    if device == "cuda":
        try:
            import torch as torch_module
        except ImportError as exc:  # pragma: no cover - GPU-only dependency.
            raise RuntimeError("torch is required for CUDA exact retrieval") from exc
        if not torch_module.cuda.is_available():
            raise RuntimeError("CUDA exact retrieval requested without a CUDA device")
        runtime_torch = torch_module

    results: list[tuple[RankedDocument, ...]] = []
    for query_start in range(0, len(queries), query_batch_size):
        query_batch = queries[query_start : query_start + query_batch_size]
        passage_scores = np.full(
            (len(query_batch), len(unique_passages)), -np.inf, dtype=np.float32
        )
        query_tensor = (
            runtime_torch.as_tensor(
                query_batch, dtype=runtime_torch.float32, device="cuda"
            )
            if runtime_torch is not None
            else None
        )
        for manifest, global_indexes in zip(
            manifests, shard_indexes, strict=True
        ):
            offset = 0
            for vectors in iter_embedding_batches(manifest):
                if stats is not None:
                    stats["batch_reads"] = int(stats["batch_reads"]) + 1
                    stats["maximum_vector_batch_rows"] = max(
                        int(stats["maximum_vector_batch_rows"]), len(vectors)
                    )
                    stats["maximum_vector_batch_bytes"] = max(
                        int(stats["maximum_vector_batch_bytes"]), vectors.nbytes
                    )
                if normalized:
                    norms = np.linalg.norm(vectors, axis=1)
                    if not np.allclose(norms, 1.0, rtol=0.0, atol=1e-4):
                        raise ValueError("passage vectors are not unit-normalized")
                if query_tensor is None:
                    scores = np.asarray(query_batch @ vectors.T, dtype=np.float32)
                else:
                    assert runtime_torch is not None
                    with runtime_torch.inference_mode():
                        vector_tensor = runtime_torch.as_tensor(
                            vectors, dtype=runtime_torch.float32, device="cuda"
                        )
                        scores = np.asarray(
                            (query_tensor @ vector_tensor.T).cpu().numpy(),
                            dtype=np.float32,
                        )
                batch_indexes = global_indexes[offset : offset + len(vectors)]
                passage_scores[:, batch_indexes] = np.maximum(
                    passage_scores[:, batch_indexes], scores
                )
                offset += len(vectors)
            if offset != len(global_indexes):
                raise ValueError("embedding rows do not match passage records")

        for query_scores in passage_scores:
            document_scores = np.full(len(docids), -np.inf, dtype=np.float32)
            np.maximum.at(document_scores, passage_doc_indexes, query_scores)
            ranked_doc_indexes = np.lexsort((docids, -document_scores))[
                :top_documents
            ]
            ranking: list[RankedDocument] = []
            for doc_index in ranked_doc_indexes:
                doc_passage_indexes = np.asarray(
                    passage_indexes_by_doc[int(doc_index)], dtype=np.int64
                )
                local_order = np.lexsort(
                    (
                        passage_ids[doc_passage_indexes],
                        -query_scores[doc_passage_indexes],
                    )
                )[:passages_per_document]
                retained = tuple(
                    ScoredPassage(
                        passage=unique_passages[int(passage_index)],
                        score=float(query_scores[int(passage_index)]),
                    )
                    for passage_index in doc_passage_indexes[local_order]
                )
                ranking.append(
                    RankedDocument(
                        docid=str(docids[int(doc_index)]),
                        score=float(document_scores[int(doc_index)]),
                        passages=retained,
                    )
                )
            results.append(tuple(ranking))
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


__all__ = ["rank_exact_documents", "rank_exact_manifests", "summarize_rankings"]
