"""Representative performance sampling with sanitized aggregate output."""

from __future__ import annotations

import math
import platform
import resource
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mast_retrieval.chunking import ChunkSpec, PassageChunker, _token_offsets
from mast_retrieval.reranking import rerank_documents
from mast_retrieval.types import Document, RankedDocument, ScoredPassage

_DEFAULT_CHUNK_SPECS = (
    ChunkSpec(tokens=512, overlap=64),
    ChunkSpec(tokens=1024, overlap=128),
    ChunkSpec(tokens=2048, overlap=256),
    ChunkSpec(tokens=4096, overlap=512),
)
_LENGTH_BUCKETS = ("short", "median", "long", "extreme")
_RELEVANCE_LABELS = frozenset({"positive", "distractor"})


def _peak_rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    value = int(usage.ru_maxrss)
    if platform.system() == "Linux":
        return value * 1024
    return value


def _peak_cuda_bytes() -> int:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return 0
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.max_memory_allocated())


def _reset_cuda_peak() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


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


def _length_strata(token_counts: Sequence[int]) -> tuple[dict[str, int], list[str]]:
    assignments = [""] * len(token_counts)
    order = sorted(
        range(len(token_counts)), key=lambda index: (token_counts[index], index)
    )
    for rank, index in enumerate(order):
        assignments[index] = _LENGTH_BUCKETS[
            min(len(_LENGTH_BUCKETS) - 1, rank * len(_LENGTH_BUCKETS) // len(order))
        ]
    counts = {name: assignments.count(name) for name in _LENGTH_BUCKETS}
    return counts, assignments


def _normalise_relevance(
    documents: Sequence[Document], relevance_labels: Mapping[str, str | bool]
) -> list[str]:
    expected = {document.docid for document in documents}
    actual = set(relevance_labels)
    if actual != expected:
        raise ValueError("relevance labels must cover exactly the sample documents")
    result: list[str] = []
    for document in documents:
        raw = relevance_labels[document.docid]
        if isinstance(raw, bool):
            label = "positive" if raw else "distractor"
        else:
            label = raw
        if label not in _RELEVANCE_LABELS:
            raise ValueError("relevance labels must be positive or distractor")
        result.append(label)
    return result


def _validate_specs(chunk_specs: Sequence[ChunkSpec] | None) -> tuple[ChunkSpec, ...]:
    specs = tuple(chunk_specs or _DEFAULT_CHUNK_SPECS)
    if not specs:
        raise ValueError("at least one chunk specification is required")
    if any(not isinstance(spec, ChunkSpec) for spec in specs):
        raise TypeError("chunk_specs must contain ChunkSpec values")
    if len({(spec.tokens, spec.overlap) for spec in specs}) != len(specs):
        raise ValueError("chunk_specs must be unique")
    return specs


def run_performance_sample(
    documents: Sequence[Document],
    tokenizer: Any,
    embedding_model: Any,
    reranker: Any,
    *,
    relevance_labels: Mapping[str, str | bool],
    chunk_specs: Sequence[ChunkSpec] | None = None,
    embedding_batch_size: int = 32,
    target_gpu_rate_usd: float | None = None,
    projected_gpu_seconds: float | None = None,
) -> dict[str, Any]:
    """Measure all configured chunk grids plus embedding/reranking throughput.

    Source text remains in caller memory only. The returned structure contains
    counts, timings, dimensions, and resource metadata; it contains no source
    IDs, URLs, text, or source-text hashes.
    """

    if not documents:
        raise ValueError("performance sample requires at least one document")
    if type(embedding_batch_size) is not int or embedding_batch_size <= 0:
        raise ValueError("embedding_batch_size must be positive")
    specs = _validate_specs(chunk_specs)
    labels = _normalise_relevance(documents, relevance_labels)
    if target_gpu_rate_usd is not None:
        target_gpu_rate_usd = _validate_rate(target_gpu_rate_usd, "GPU rate")
    if projected_gpu_seconds is not None:
        projected_gpu_seconds = _validate_rate(
            projected_gpu_seconds, "projected GPU seconds"
        )
    declared_dimension = getattr(embedding_model, "dimension", None)
    if type(declared_dimension) is not int or declared_dimension <= 0:
        raise ValueError("embedding model requires a declared embedding dimension")

    token_counts = [
        len(_token_offsets(tokenizer, document.text)) for document in documents
    ]
    length_counts, length_assignments = _length_strata(token_counts)
    relevance_counts = {
        label: labels.count(label) for label in sorted(_RELEVANCE_LABELS)
    }
    cell_counts = {
        f"{length}_{label}": sum(
            assignment == length and relevance == label
            for assignment, relevance in zip(
                length_assignments, labels, strict=True
            )
        )
        for length in _LENGTH_BUCKETS
        for label in sorted(_RELEVANCE_LABELS)
    }

    chunked: list[tuple[ChunkSpec, tuple[Any, ...], float]] = []
    for spec in specs:
        started = time.perf_counter()
        chunker = PassageChunker(tokenizer, spec)
        passages = tuple(
            passage
            for document in documents
            for passage in chunker.chunk(document)
        )
        chunked.append((spec, passages, time.perf_counter() - started))
    if any(not passages for _spec, passages, _elapsed in chunked):
        raise ValueError("performance sample produced no passages")

    embedding_spec, passages, _chunk_elapsed = chunked[0]
    _reset_cuda_peak()
    embedding_started = time.perf_counter()
    vector_rows = 0
    token_rows = 0
    for start in range(0, len(passages), embedding_batch_size):
        batch = passages[start : start + embedding_batch_size]
        vectors = np.asarray(
            embedding_model.embed_passages([passage.text for passage in batch]),
            dtype=np.float32,
        )
        if vectors.shape != (len(batch), declared_dimension):
            raise ValueError(
                "embedding vectors do not match declared embedding dimension"
            )
        if not np.isfinite(vectors).all():
            raise ValueError("embedding sample vectors must be finite")
        vector_rows += int(vectors.shape[0])
        token_rows += sum(
            len(_token_offsets(tokenizer, passage.text)) for passage in batch
        )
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
        "schema": "mast-performance-sample-v2",
        "sample_size": len(documents),
        "strata": {
            "length": length_counts,
            "relevance": relevance_counts,
            "cells": cell_counts,
        },
        "token_count": {
            "total": sum(token_counts),
            "p50": _percentile(token_counts, 0.5),
            "p95": _percentile(token_counts, 0.95),
            "maximum": max(token_counts),
        },
        "chunk_configs": [
            {
                "tokens": spec.tokens,
                "overlap": spec.overlap,
                "passage_count": len(values),
                "elapsed_seconds": elapsed,
            }
            for spec, values, elapsed in chunked
        ],
        "embedding": {
            "chunk_tokens": embedding_spec.tokens,
            "rows": vector_rows,
            "dimension": declared_dimension,
            "elapsed_seconds": embedding_seconds,
            "passages_per_second": vector_rows / max(embedding_seconds, 1e-12),
            "tokens_per_second": token_rows / max(embedding_seconds, 1e-12),
        },
        "reranking": {
            "candidate_documents": len(candidates),
            "pairs": pair_count,
            "elapsed_seconds": rerank_seconds,
            "pairs_per_second": pair_count / max(rerank_seconds, 1e-12),
        },
        "peak_memory_bytes": {
            "rss": _peak_rss_bytes(),
            "cuda_allocated": _peak_cuda_bytes(),
        },
        "projection": projection,
    }


def _validate_rate(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return result


__all__ = ["run_performance_sample"]
