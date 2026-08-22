#!/usr/bin/env python3
"""Verify the private full index and run one deterministic exact-search smoke."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import resource
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import msgspec
import numpy as np

from mast_retrieval.embedding import load_validated_passages
from mast_retrieval.embedding_cache import EmbeddingCacheIdentity
from mast_retrieval.full_index import (
    MAST_DOCUMENTS_BY_SHARD,
    ShardIndexInput,
    build_full_index_manifest,
    write_full_index_manifest,
)
from mast_retrieval.quick_screen import rank_exact_manifests

EXPECTED_CORPUS_REVISION = "8c0eab1689410716fe699083b4ea5898e7cc3673"
EXPECTED_MODEL_REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
EXPECTED_DIMENSION = 4_096
DEFAULT_PASSAGES_PER_DOCUMENT = 4
DEFAULT_TOP_DOCUMENTS = 100
_RESULT_SCHEMA = "mast-full-index-verification-v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        payload = json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
        with temporary.open("x", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def load_shard_inputs(path: Path) -> tuple[ShardIndexInput, ...]:
    """Load private local addresses and typed cache identities."""

    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = payload["shards"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("input shard list is empty")
        result = tuple(
            ShardIndexInput(
                shard=str(row["shard"]),
                source_sha256=str(row["source_sha256"]),
                passage_path=Path(row["passage_path"]),
                embedding_manifest_path=Path(row["embedding_manifest_path"]),
                cache_identity=msgspec.convert(
                    row["cache_identity"], type=EmbeddingCacheIdentity
                ),
                passage_uri=str(row["passage_uri"]),
                embedding_cache_uri=str(row["embedding_cache_uri"]),
            )
            for row in rows
        )
    except (
        OSError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        msgspec.ValidationError,
    ) as exc:
        raise ValueError("private shard input manifest is invalid") from exc
    return result


def _ranking_sha256(rankings: Sequence[Sequence[Any]]) -> str:
    digest = hashlib.sha256()
    digest.update(b"mast-exact-ranking-v1\0")
    for query_ranking in rankings:
        digest.update(b"query\0")
        for document in query_ranking:
            digest.update(document.docid.encode("utf-8"))
            digest.update(b"\0")
            digest.update(float(document.score).hex().encode("ascii"))
            digest.update(b"\0")
            for scored_passage in document.passages:
                digest.update(scored_passage.passage.passage_id.encode("utf-8"))
                digest.update(b"\0")
                digest.update(float(scored_passage.score).hex().encode("ascii"))
                digest.update(b"\0")
    return digest.hexdigest()


def _peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def verify_exact_search(
    query_vector: np.ndarray,
    inputs: Sequence[ShardIndexInput],
    *,
    query_sha256: str,
    device: Literal["cpu", "cuda"],
    top_documents: int,
    passages_per_document: int,
) -> dict[str, Any]:
    """Stream every verified batch twice and return sanitized operational evidence."""

    vector = np.asarray(query_vector, dtype=np.float32)
    if (
        vector.ndim != 2
        or vector.shape[0] != 1
        or not np.isfinite(vector).all()
        or not np.allclose(
            np.linalg.norm(vector, axis=1), 1.0, rtol=0.0, atol=1e-4
        )
    ):
        raise ValueError("query vector must contain one normalized finite row")
    if len(query_sha256) != 64:
        raise ValueError("query hash is invalid")
    shards = tuple(
        (
            item.embedding_manifest_path,
            load_validated_passages(item.passage_path),
        )
        for item in inputs
    )
    if not shards:
        raise ValueError("at least one shard is required")

    first_stats: dict[str, int | bool] = {}
    started = time.monotonic()
    first = rank_exact_manifests(
        vector,
        shards,
        top_documents=top_documents,
        passages_per_document=passages_per_document,
        device=device,
        normalized=True,
        stats=first_stats,
    )
    first_seconds = time.monotonic() - started
    repeat_stats: dict[str, int | bool] = {}
    started = time.monotonic()
    repeat = rank_exact_manifests(
        vector,
        shards,
        top_documents=top_documents,
        passages_per_document=passages_per_document,
        device=device,
        normalized=True,
        stats=repeat_stats,
    )
    repeat_seconds = time.monotonic() - started
    first_digest = _ranking_sha256(first)
    repeat_digest = _ranking_sha256(repeat)
    if first_digest != repeat_digest or first_stats != repeat_stats:
        raise ValueError("repeated exact search is not deterministic")
    return {
        "schema": _RESULT_SCHEMA,
        "status": "ok",
        "query_sha256": query_sha256,
        "query_dimension": int(vector.shape[1]),
        "top_documents": top_documents,
        "passages_per_document": passages_per_document,
        "deterministic": True,
        "ranking_sha256": first_digest,
        "repeat_ranking_sha256": repeat_digest,
        "first_seconds": first_seconds,
        "repeat_seconds": repeat_seconds,
        "first_stats": first_stats,
        "repeat_stats": repeat_stats,
        "peak_rss_bytes": _peak_rss_bytes(),
    }


def _preflight() -> dict[str, Any]:
    return {
        "status": "ok",
        "corpus_revision": EXPECTED_CORPUS_REVISION,
        "model_revision": EXPECTED_MODEL_REVISION,
        "dimension": EXPECTED_DIMENSION,
        "expected_documents": sum(MAST_DOCUMENTS_BY_SHARD.values()),
        "expected_shards": len(MAST_DOCUMENTS_BY_SHARD),
        "query_count": 1,
        "passages_per_document": DEFAULT_PASSAGES_PER_DOCUMENT,
        "streaming_exact_search": True,
    }


def _real_query(source_root: Path) -> Any:
    runner = importlib.import_module("run_quick_shard")
    queries = runner._selected_queries(source_root, 30, runner.DEFAULT_LANGUAGES)
    return next(query for query in queries if query.condition == "native")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--global-manifest", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--top-documents", type=int, default=DEFAULT_TOP_DOCUMENTS)
    parser.add_argument(
        "--passages-per-document",
        type=int,
        default=DEFAULT_PASSAGES_PER_DOCUMENT,
    )
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(_preflight(), sort_keys=True))
        return
    required = {
        "inputs": args.inputs,
        "source_root": args.source_root,
        "global_manifest": args.global_manifest,
        "result": args.result,
    }
    missing = sorted(name for name, value in required.items() if value is None)
    if missing:
        parser.error("missing required arguments: " + ", ".join(missing))

    inputs = load_shard_inputs(args.inputs)
    manifest = build_full_index_manifest(inputs)
    if (
        manifest.corpus_revision != EXPECTED_CORPUS_REVISION
        or manifest.total_documents != sum(MAST_DOCUMENTS_BY_SHARD.values())
    ):
        raise ValueError("global inventory does not match frozen corpus")
    write_full_index_manifest(args.global_manifest, manifest)

    from mast_retrieval.models.hf_embedding import load_embedding_model

    regression = importlib.import_module("run_shard_regression")
    query = _real_query(args.source_root)
    adapter = load_embedding_model("qwen3_8b", device=args.device)
    regression.validate_query_adapter(adapter)
    query_vector = np.asarray(adapter.embed_queries([query.text]), dtype=np.float32)
    if query_vector.shape != (1, EXPECTED_DIMENSION):
        raise ValueError("query embedding dimension does not match frozen model")
    result = verify_exact_search(
        query_vector,
        inputs,
        query_sha256=query.text_sha256,
        device=args.device,
        top_documents=args.top_documents,
        passages_per_document=args.passages_per_document,
    )
    result["global_manifest_sha256"] = _sha256_file(args.global_manifest)
    result["total_documents"] = manifest.total_documents
    result["total_passages"] = manifest.total_passages
    result["shard_count"] = len(manifest.shards)
    _atomic_json(args.result, result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
