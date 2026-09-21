"""Retrieval-only worker for a RunPod Serverless queue endpoint.

This module deliberately stops at compact passage retrieval.  The agentic
controller and all provider calls stay outside the GPU worker.
"""

from __future__ import annotations

import hashlib
import os
import tomllib
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from mast_retrieval.artifact_store import ArtifactStore, ArtifactStoreRemoteError
from mast_retrieval.bm25_artifact import load_bm25_artifact
from mast_retrieval.embedding import load_validated_passages, read_embedding_manifest
from mast_retrieval.full_index import load_shard_index_inputs
from mast_retrieval.models.hf_embedding import (
    load_embedding_model,
    load_model_registry,
)
from mast_retrieval.query_embedding_cache import (
    QueryEmbeddingCache,
    QueryEmbeddingIdentity,
)
from mast_retrieval.quick_screen import rank_exact_manifests
from mast_retrieval.types import Passage, ScoredPassage

SCHEMA = "mast-retrieval-serverless-v1"
DEFAULT_CONFIG = Path(
    "/opt/mast-retrieval/configs/serverless-retrieval-qwen3-v1.toml"
)
DEFAULT_INDEX_INPUTS = Path("/runpod-volume/mast-retrieval/index-inputs.json")
DEFAULT_BM25_ARTIFACT = Path("/runpod-volume/mast-retrieval/bm25")
DEFAULT_MODEL = "qwen3_8b"
DEFAULT_DEVICE: Literal["cpu", "cuda"] = "cuda"


@dataclass(frozen=True, slots=True)
class RetrievalSettings:
    index_inputs_path: Path = DEFAULT_INDEX_INPUTS
    bm25_artifact_dir: Path = DEFAULT_BM25_ARTIFACT
    model_name: str = DEFAULT_MODEL
    device: Literal["cpu", "cuda"] = DEFAULT_DEVICE
    dense_candidates: int = 64
    bm25_candidates: int = 64
    top_k: int = 8
    rrf_rank_constant: float = 60.0
    max_query_chars: int = 4096
    max_snippet_chars: int = 1600

    def __post_init__(self) -> None:
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        for name in (
            "dense_candidates",
            "bm25_candidates",
            "top_k",
            "max_query_chars",
            "max_snippet_chars",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.top_k > self.dense_candidates or self.top_k > self.bm25_candidates:
            raise ValueError("candidate pools must cover top_k")
        if not np.isfinite(self.rrf_rank_constant) or self.rrf_rank_constant <= 0:
            raise ValueError("rrf_rank_constant must be positive and finite")


class QueryEncoder(Protocol):
    model_id: str
    model_revision: str

    def encode(self, query: str) -> tuple[np.ndarray, bool]: ...


class PassageSearch(Protocol):
    passages: tuple[Passage, ...]

    def search(self, query: str, k: int) -> tuple[ScoredPassage, ...]: ...


class QwenQueryEncoder:
    """Lazily load pinned Qwen weights and cache each query vector."""

    def __init__(
        self,
        store: ArtifactStore,
        *,
        model_name: str = DEFAULT_MODEL,
        device: Literal["cpu", "cuda"] = DEFAULT_DEVICE,
        registry_path: Path = Path("configs/models.toml"),
        model_loader: Callable[..., Any] = load_embedding_model,
    ) -> None:
        registry = load_model_registry(registry_path)
        try:
            self.spec = registry[model_name]
        except KeyError:
            raise ValueError(f"unknown embedding model: {model_name}") from None
        if self.spec.dimension is None:
            raise ValueError("embedding registry dimension is required")
        if not self.spec.revision or not self.spec.tokenizer_revision:
            raise ValueError("embedding revisions must be pinned")
        self.model_id = self.spec.model_id
        self.model_revision = self.spec.revision
        self.device = device
        self.registry_path = registry_path
        self.model_loader = model_loader
        self.cache = QueryEmbeddingCache(store, namespace=store.namespace)
        self._model: Any | None = None

    def _identity(self, query: str) -> QueryEmbeddingIdentity:
        return QueryEmbeddingIdentity(
            model_id=self.spec.model_id,
            model_revision=self.spec.revision,
            tokenizer_revision=self.spec.tokenizer_revision or self.spec.revision,
            query_instruction=self.spec.query_instruction,
            query_template=self.spec.query_template
            or "Instruct: {instruction}\\nQuery: {text}",
            normalize=self.spec.normalize,
            inference_dtype="float16" if self.device == "cuda" else "float32",
            model_batch_size=self.spec.batch_size,
            dimension=self.spec.dimension,
            output_dtype="float32",
            text_sha256=(hashlib.sha256(query.encode("utf-8")).hexdigest(),),
        )

    def encode(self, query: str) -> tuple[np.ndarray, bool]:
        identity = self._identity(query)
        try:
            cached = self.cache.read(identity)
        except ArtifactStoreRemoteError:
            warnings.warn(
                "remote query embedding cache unavailable; using local/model path",
                RuntimeWarning,
                stacklevel=2,
            )
            cached = None
        if cached is not None:
            return np.asarray(cached[0], dtype=np.float32), True
        if self._model is None:
            import torch

            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self._model = self.model_loader(
                self.spec.name,
                registry_path=self.registry_path,
                device=self.device,
                dtype=dtype,
                inference_dtype="float16" if self.device == "cuda" else "float32",
                batch_size=self.spec.batch_size,
            )
        vectors = np.asarray(self._model.embed_queries([query]), dtype=np.float32)
        expected = (1, self.spec.dimension)
        if vectors.shape != expected or not np.isfinite(vectors).all():
            raise ValueError("query encoder returned an invalid vector")
        if self.spec.normalize:
            norm = float(np.linalg.norm(vectors[0]))
            if not np.isfinite(norm) or abs(norm - 1.0) > 1e-4:
                raise ValueError("query encoder returned a non-normalized vector")
        self.cache.write(identity, vectors)
        return vectors[0], False


class RetrievalWorker:
    """Fuse exact dense and BM25 passage rankings with deterministic RRF."""

    def __init__(
        self,
        *,
        encoder: QueryEncoder,
        dense_shards: Sequence[tuple[Any, Sequence[Passage]]],
        bm25_index: PassageSearch,
        settings: RetrievalSettings,
    ) -> None:
        self.encoder = encoder
        self.dense_shards = tuple(
            (manifest, tuple(rows)) for manifest, rows in dense_shards
        )
        self.bm25 = bm25_index
        self.settings = settings
        self.passages = tuple(row for _, rows in self.dense_shards for row in rows)
        if not self.passages or tuple(self.bm25.passages) != self.passages:
            raise ValueError("dense and BM25 passage order must match")

    @staticmethod
    def _validate_ranking(rows: Sequence[ScoredPassage]) -> tuple[ScoredPassage, ...]:
        values = tuple(rows)
        if any(not isinstance(row, ScoredPassage) for row in values):
            raise TypeError("retrieval rankings must contain scored passages")
        ids = [row.passage.passage_id for row in values]
        if len(ids) != len(set(ids)) or any(
            not np.isfinite(row.score) for row in values
        ):
            raise ValueError("retrieval ranking contains invalid scores or IDs")
        return values

    def search(self, query: str, *, top_k: int | None = None) -> dict[str, object]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        query = query.strip()
        if len(query) > self.settings.max_query_chars:
            raise ValueError("query exceeds the maximum length")
        limit = self.settings.top_k if top_k is None else top_k
        if type(limit) is not int or limit <= 0 or limit > self.settings.top_k:
            raise ValueError("top_k is outside the worker bound")
        vector, cache_hit = self.encoder.encode(query)
        dense_docs = rank_exact_manifests(
            vector[None, :],
            self.dense_shards,
            top_documents=self.settings.dense_candidates,
            passages_per_document=self.settings.dense_candidates,
            device=self.settings.device,
            query_batch_size=1,
            normalized=True,
        )
        dense = self._validate_ranking(
            tuple(row for document in dense_docs[0] for row in document.passages)
        )
        dense = tuple(
            sorted(dense, key=lambda row: (-row.score, row.passage.passage_id))
        )
        lexical = self._validate_ranking(
            self.bm25.search(query, self.settings.bm25_candidates)
        )
        by_id = {row.passage.passage_id: row.passage for row in dense}
        by_id.update({row.passage.passage_id: row.passage for row in lexical})
        dense_scores = {row.passage.passage_id: row.score for row in dense}
        lexical_scores = {row.passage.passage_id: row.score for row in lexical}
        fused: dict[str, float] = {}
        for rank, row in enumerate(dense, start=1):
            fused[row.passage.passage_id] = 1.0 / (
                self.settings.rrf_rank_constant + rank
            )
        for rank, row in enumerate(lexical, start=1):
            pid = row.passage.passage_id
            fused[pid] = fused.get(pid, 0.0) + 1.0 / (
                self.settings.rrf_rank_constant + rank
            )
        ordered = sorted(fused, key=lambda pid: (-fused[pid], pid))[:limit]
        return {
            "schema": SCHEMA,
            "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
            "embedding": {
                "model_id": self.encoder.model_id,
                "model_revision": self.encoder.model_revision,
                "cache_hit": cache_hit,
            },
            "passages": [
                {
                    "passage_id": pid,
                    "docid": by_id[pid].docid,
                    "ordinal": by_id[pid].ordinal,
                    "snippet": by_id[pid].text[: self.settings.max_snippet_chars],
                    "snippet_truncated": len(by_id[pid].text)
                    > self.settings.max_snippet_chars,
                    "dense_score": dense_scores.get(pid),
                    "bm25_score": lexical_scores.get(pid),
                    "rrf_score": fused[pid],
                }
                for pid in ordered
            ],
        }


def build_worker_from_env(
    *,
    config_path: Path | None = None,
    store: ArtifactStore | None = None,
) -> RetrievalWorker:
    """Build one worker from mounted index artifacts and cache settings."""

    selected_config = config_path or Path(
        os.getenv("MAST_SERVERLESS_RETRIEVAL_CONFIG", str(DEFAULT_CONFIG))
    )
    try:
        raw = tomllib.loads(selected_config.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError("serverless retrieval config is unreadable") from exc
    if raw.get("schema") != SCHEMA:
        raise ValueError("serverless retrieval config schema is invalid")
    settings = RetrievalSettings(
        index_inputs_path=Path(
            os.getenv(
                "MAST_INDEX_INPUTS_PATH",
                str(raw.get("index_inputs_path", DEFAULT_INDEX_INPUTS)),
            )
        ),
        bm25_artifact_dir=Path(
            os.getenv(
                "MAST_BM25_ARTIFACT_DIR",
                str(raw.get("bm25_artifact_dir", DEFAULT_BM25_ARTIFACT)),
            )
        ),
        model_name=str(raw.get("model", DEFAULT_MODEL)),
        device=os.getenv(
            "MAST_RETRIEVAL_DEVICE", str(raw.get("device", DEFAULT_DEVICE))
        ),  # type: ignore[arg-type]
        dense_candidates=int(raw.get("dense_candidates", 64)),
        bm25_candidates=int(raw.get("bm25_candidates", 64)),
        top_k=int(raw.get("top_k", 8)),
        rrf_rank_constant=float(raw.get("rrf_rank_constant", 60.0)),
        max_query_chars=int(raw.get("max_query_chars", 4096)),
        max_snippet_chars=int(raw.get("max_snippet_chars", 1600)),
    )
    inputs = load_shard_index_inputs(settings.index_inputs_path)
    root = settings.index_inputs_path.parent
    dense_shards: list[tuple[Any, tuple[Passage, ...]]] = []
    for item in inputs:
        passage_path = (
            item.passage_path
            if item.passage_path.is_absolute()
            else root / item.passage_path
        )
        manifest_path = (
            item.embedding_manifest_path
            if item.embedding_manifest_path.is_absolute()
            else root / item.embedding_manifest_path
        )
        passages = load_validated_passages(passage_path)
        dense_shards.append((read_embedding_manifest(manifest_path), passages))
    passages = tuple(row for _, rows in dense_shards for row in rows)
    bm25 = load_bm25_artifact(passages, settings.bm25_artifact_dir)
    artifact_store = store or ArtifactStore.from_env()
    encoder = QwenQueryEncoder(
        artifact_store,
        model_name=settings.model_name,
        device=settings.device,
        registry_path=Path(
            os.getenv("MAST_MODEL_REGISTRY_PATH", "configs/models.toml")
        ),
    )
    for manifest, _ in dense_shards:
        if (
            manifest.model_id != encoder.model_id
            or manifest.model_revision != encoder.model_revision
            or manifest.tokenizer_revision
            != encoder.spec.tokenizer_revision
            or manifest.dimension != encoder.spec.dimension
        ):
            raise ValueError("dense index embedding provenance does not match Qwen")
    return RetrievalWorker(
        encoder=encoder,
        dense_shards=dense_shards,
        bm25_index=bm25,
        settings=settings,
    )


__all__ = [
    "DEFAULT_BM25_ARTIFACT",
    "DEFAULT_INDEX_INPUTS",
    "RetrievalSettings",
    "RetrievalWorker",
    "QwenQueryEncoder",
    "SCHEMA",
    "build_worker_from_env",
]
