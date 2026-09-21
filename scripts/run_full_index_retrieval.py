#!/usr/bin/env python3
"""Retrieve aligned Indic candidates from one verified full dense index."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mast_retrieval.full_index import read_full_index_manifest
from mast_retrieval.quick_screen import rank_exact_manifests
from mast_retrieval.research.config import QuerySelector, load_research_config
from mast_retrieval.research.queries import SelectedQuery, load_selected_queries
from mast_retrieval.research.raw_retrieval import FullCorpusRawRetriever

INDIC_LANGUAGES = ("bn", "gu", "hi", "kn", "ml", "or", "pa", "ta", "te")


def build_candidate_payload(
    *,
    queries: Sequence[SelectedQuery],
    rankings: Sequence[Sequence[Any]],
    candidate_depth: int,
    model_id: str,
    model_revision: str,
    index_model_id: str,
    index_model_revision: str,
    index_sha256: str,
    runtime_seconds: float,
) -> dict[str, Any]:
    """Build the private ranked-doc input consumed by the sanitized comparison."""

    if (model_id, model_revision) != (index_model_id, index_model_revision):
        raise ValueError("model/index provenance mismatch")
    if len(index_sha256) != 64 or candidate_depth < 100:
        raise ValueError("retrieval identity is malformed")
    if len(queries) != 450 or len(rankings) != len(queries):
        raise ValueError("retrieval must contain 450 aligned Indic queries")
    language_counts = Counter(query.language for query in queries)
    if language_counts != Counter({language: 50 for language in INDIC_LANGUAGES}):
        raise ValueError("retrieval must contain 50 queries per Indic language")

    rows: list[dict[str, Any]] = []
    qids: set[str] = set()
    for query, ranking in zip(queries, rankings, strict=True):
        if query.qid in qids or not query.qid.startswith(f"{query.language}-"):
            raise ValueError("retrieval query identity is malformed")
        qids.add(query.qid)
        docids = [str(document.docid) for document in ranking]
        if len(docids) != candidate_depth or len(set(docids)) != candidate_depth:
            raise ValueError("retrieval ranking depth is malformed")
        rows.append(
            {
                "qid": query.qid,
                "source_qid": query.qid.split("-", 1)[1],
                "language": query.language,
                "text_sha256": query.text_sha256,
                "docids": docids,
            }
        )

    return {
        "schema": "mast-retrieval-candidates-v1",
        "candidate_depth": candidate_depth,
        "model": {"id": model_id, "revision": model_revision},
        "index": {
            "model_id": index_model_id,
            "model_revision": index_model_revision,
            "sha256": index_sha256,
        },
        "runtime_seconds": float(runtime_seconds),
        "results": rows,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--index-inputs", type=Path, required=True)
    parser.add_argument("--full-index-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--query-batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.query_batch_size <= 0:
        parser.error("--query-batch-size must be positive")

    config = load_research_config(args.config)
    selector = QuerySelector(language=None, qids=(), languages=INDIC_LANGUAGES)
    queries = load_selected_queries(args.queries, selector)
    full_index = read_full_index_manifest(args.full_index_manifest)
    index_identity = full_index.shards[0].cache_identity
    retriever = FullCorpusRawRetriever(
        config=config,
        index_inputs_path=args.index_inputs,
        device=args.device,
    )

    started = time.monotonic()
    query_vectors = np.concatenate(
        tuple(retriever._query_vector(query.text) for query in queries), axis=0
    )
    if (
        query_vectors.shape != (450, index_identity.dimension)
        or not np.isfinite(query_vectors).all()
        or not np.allclose(
            np.linalg.norm(query_vectors, axis=1), 1.0, rtol=0.0, atol=1e-4
        )
    ):
        raise ValueError("query embeddings are invalid")
    rankings = rank_exact_manifests(
        query_vectors,
        retriever._load_shards(),
        top_documents=config.retrieval.candidate_documents,
        passages_per_document=config.retrieval.passages_per_document,
        device=retriever.dense_device,
        query_batch_size=args.query_batch_size,
        normalized=True,
    )
    payload = build_candidate_payload(
        queries=queries,
        rankings=rankings,
        candidate_depth=config.retrieval.candidate_documents,
        model_id=config.models.embedding,
        model_revision=config.models.embedding_revision,
        index_model_id=index_identity.model_id,
        index_model_revision=index_identity.model_revision,
        index_sha256=_sha256_file(args.full_index_manifest),
        runtime_seconds=time.monotonic() - started,
    )
    _write_json(args.output, payload)
    print(
        json.dumps(
            {
                "status": "ok",
                "query_count": len(queries),
                "candidate_depth": payload["candidate_depth"],
                "query_cache_hits": retriever.embedding_cache_hits,
                "query_cache_misses": retriever.embedding_cache_misses,
                "output_sha256": _sha256_file(args.output),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
