"""Metadata-only representative performance sampling.

The sampler deliberately accepts already-loaded documents and models.  It keeps
source text in memory for the duration of the measurement but emits only
counts, timings, dimensions, and resource metadata.
"""

from __future__ import annotations

import math
import resource
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from mast_retrieval.chunking import ChunkSpec, _token_offsets, chunk_document
from mast_retrieval.reranking import rerank_documents
from mast_retrieval.types import Document, RankedDocument, ScoredPassage


def _peak_rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # Linux reports KiB; macOS reports bytes.  The benchmark runs on Linux,
    # but keeping this branch makes the metadata meaningful on both hosts.
    value = int(usage.ru_maxrss)
    return value * 1024 if value < 10_000_000 else value


def _percentile(values: Sequence[int], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def _length_strata(token_counts: Sequence[int]) -> dict[str, int]:
    counts = {name: 0 for name in ("short", "median", "long", "extreme")}
    for rank in range(len(token_counts)):
        bucket = min(3, rank * 4 // max(1, len(token_counts)))
        counts[tuple(counts)[bucket]] += 1
    return counts


def _validate_rate(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return result


def run_performance_sample(
    documents: Sequence[Document],
    tokenizer: Any,
    embedding_model: Any,
    reranker: Any,
    *,
    sample_label: str = "representative",
    chunk_spec: ChunkSpec | None = None,
    embedding_batch_size: int = 32,
    target_gpu_rate_usd: float | None = None,
    projected_gpu_seconds: float | None = None,
) -> dict[str, Any]:
    """Measure chunking, embedding, and fixed-candidate reranking.

    The return value is safe for a tracked report: it contains no document
    IDs, URLs, text, or hashes of source text.  GPU projections are supplied by
    the caller because a local CPU measurement cannot be presented as GPU
    throughput.
    """

    if not documents:
        raise ValueError("performance sample requires at least one document")
    if type(embedding_batch_size) is not int or embedding_batch_size <= 0:
        raise ValueError("embedding_batch_size must be positive")
    if target_gpu_rate_usd is not None:
        target_gpu_rate_usd = _validate_rate(target_gpu_rate_usd, "GPU rate")
    if projected_gpu_seconds is not None:
        projected_gpu_seconds = _validate_rate(
            projected_gpu_seconds, "projected GPU seconds"
        )

    selected_chunk_spec = chunk_spec or ChunkSpec(tokens=512, overlap=64)
    token_counts = [
        len(_token_offsets(tokenizer, document.text)) for document in documents
    ]
    started = time.perf_counter()
    passages = tuple(
        passage
        for document in documents
        for passage in chunk_document(document, tokenizer, selected_chunk_spec)
    )
    chunk_seconds = time.perf_counter() - started
    if not passages:
        raise ValueError("performance sample produced no passages")

    embedding_started = time.perf_counter()
    vector_rows = 0
    for start in range(0, len(passages), embedding_batch_size):
        batch = passages[start : start + embedding_batch_size]
        vectors = np.asarray(
            embedding_model.embed_passages([passage.text for passage in batch]),
            dtype=np.float32,
        )
        if vectors.ndim != 2 or vectors.shape[0] != len(batch):
            raise ValueError("embedding model returned malformed sample vectors")
        if not np.isfinite(vectors).all():
            raise ValueError("embedding sample vectors must be finite")
        vector_rows += int(vectors.shape[0])
    embedding_seconds = time.perf_counter() - embedding_started

    grouped: dict[str, list[ScoredPassage]] = {}
    for passage in passages:
        grouped.setdefault(passage.docid, []).append(
            ScoredPassage(passage=passage, score=0.0)
        )
    candidates = tuple(
        RankedDocument(
            docid=docid,
            score=0.0,
            passages=tuple(values[:2]),
        )
        for docid, values in list(grouped.items())[:100]
    )
    rerank_started = time.perf_counter()
    reranked = rerank_documents(candidates, reranker, query="", max_passages=2)
    rerank_seconds = time.perf_counter() - rerank_started
    pair_count = sum(len(document.passages) for document in candidates)
    if len(reranked) != len(candidates):
        raise ValueError("reranker changed the fixed candidate set")

    projection: dict[str, float | None] = {"gpu_hours": None, "cost_usd": None}
    if projected_gpu_seconds is not None:
        gpu_hours = projected_gpu_seconds / 3600.0
        projection["gpu_hours"] = gpu_hours
        if target_gpu_rate_usd is not None:
            projection["cost_usd"] = gpu_hours * target_gpu_rate_usd

    return {
        "schema": "mast-performance-sample-v1",
        "label": sample_label,
        "sample_size": len(documents),
        "strata": _length_strata(token_counts),
        "token_count": {
            "total": sum(token_counts),
            "p50": _percentile(token_counts, 0.5),
            "p95": _percentile(token_counts, 0.95),
            "maximum": max(token_counts),
        },
        "passage_count": len(passages),
        "chunking": {
            "elapsed_seconds": chunk_seconds,
            "tokens": selected_chunk_spec.tokens,
        },
        "embedding": {
            "rows": vector_rows,
            "dimension": int(getattr(embedding_model, "dimension", 0)),
            "elapsed_seconds": embedding_seconds,
            "passages_per_second": vector_rows / max(embedding_seconds, 1e-12),
            "tokens_per_second": sum(token_counts) / max(embedding_seconds, 1e-12),
        },
        "reranking": {
            "documents": len(candidates),
            "pairs": pair_count,
            "elapsed_seconds": rerank_seconds,
            "pairs_per_second": pair_count / max(rerank_seconds, 1e-12),
        },
        "peak_memory_bytes": _peak_rss_bytes(),
        "projection": projection,
    }


__all__ = ["run_performance_sample"]
