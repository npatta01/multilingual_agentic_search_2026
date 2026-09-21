"""Resident semantic and lexical passage retrieval."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any, Literal, Protocol

import numpy as np

from mast_retrieval.artifact_store import ArtifactStoreRemoteError
from mast_retrieval.lexical import BM25Index
from mast_retrieval.query_embedding_cache import (
    QueryEmbeddingCache,
    QueryEmbeddingIdentity,
)
from mast_retrieval.serving.release import LoadedServingRelease
from mast_retrieval.types import ScoredPassage


class _QueryModel(Protocol):
    model_id: str
    model_revision: str
    tokenizer_revision: str
    query_instruction: str
    query_template: str | None
    pooling: str
    normalize: bool
    inference_dtype: str
    batch_size: int

    @property
    def dimension(self) -> int: ...

    @property
    def max_input_tokens(self) -> int: ...

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray: ...


class _QueryCache(Protocol):
    def read(self, identity: QueryEmbeddingIdentity) -> np.ndarray | None: ...

    def write(self, identity: QueryEmbeddingIdentity, vectors: np.ndarray) -> bool: ...


class CachedQueryEncoder:
    """Cache one complete normalized query vector by all affecting inputs."""

    def __init__(
        self,
        model: _QueryModel,
        cache: QueryEmbeddingCache | _QueryCache,
    ) -> None:
        self.model = model
        self.cache = cache
        self.dimension = model.dimension
        self.last_cache_status: Literal["hit", "miss", "remote_error"] = "miss"

    def encode(self, query: str) -> np.ndarray:
        identity = QueryEmbeddingIdentity(
            model_id=self.model.model_id,
            model_revision=self.model.model_revision,
            tokenizer_revision=self.model.tokenizer_revision,
            query_instruction=self.model.query_instruction,
            query_template=self.model.query_template or "{text}",
            pooling=self.model.pooling,
            max_input_tokens=self.model.max_input_tokens,
            normalize=self.model.normalize,
            inference_dtype=self.model.inference_dtype,
            model_batch_size=self.model.batch_size,
            dimension=self.model.dimension,
            output_dtype="float32",
            text_sha256=(hashlib.sha256(query.encode()).hexdigest(),),
        )
        try:
            cached = self.cache.read(identity)
        except ArtifactStoreRemoteError:
            cached = None
            self.last_cache_status = "remote_error"
        if cached is not None:
            self.last_cache_status = "hit"
            return self._validate(cached[0])
        values = np.asarray(self.model.embed_queries([query]), dtype=np.float32)
        if values.shape != (1, self.dimension):
            raise ValueError("query encoder returned an invalid dimension")
        vector = self._validate(values[0])
        self.cache.write(identity, vector.reshape(1, -1))
        if self.last_cache_status != "remote_error":
            self.last_cache_status = "miss"
        return vector

    def _validate(self, value: np.ndarray) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float32)
        if vector.shape != (self.dimension,) or not np.isfinite(vector).all():
            raise ValueError("query vector shape or values are invalid")
        if self.model.normalize and not np.isclose(
            np.linalg.norm(vector), 1.0, rtol=0.0, atol=1e-4
        ):
            raise ValueError("query vector must be unit-normalized")
        return vector


class ResidentExactRetriever:
    """Exact inner-product search over one matrix loaded once per worker."""

    def __init__(
        self,
        release: LoadedServingRelease,
        encoder: CachedQueryEncoder | Any,
        *,
        device: Literal["cpu", "cuda"] = "cpu",
        validate_vectors: bool = True,
    ) -> None:
        values = np.asarray(release.vectors, dtype=np.float32)
        if values.shape != (
            len(release.passages),
            release.manifest.vector_dimension,
        ):
            raise ValueError("resident vector matrix shape mismatch")
        if validate_vectors and (
            not np.isfinite(values).all()
            or not np.allclose(
                np.linalg.norm(values, axis=1), 1.0, rtol=0.0, atol=1e-4
            )
        ):
            raise ValueError("resident vectors must be finite and unit-normalized")
        if device not in {"cpu", "cuda"}:
            raise ValueError("semantic device must be cpu or cuda")
        self.release = release
        self.encoder = encoder
        self.device = device
        if device == "cuda":
            try:
                import torch  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "torch is required for CUDA semantic search"
                ) from exc
            if not torch.cuda.is_available():
                raise RuntimeError("requested semantic CUDA device is unavailable")
            self._vectors: Any = torch.as_tensor(values, device="cuda")
        else:
            self._vectors = values

    def search_passages(
        self,
        query: str,
        *,
        passages: int,
    ) -> tuple[ScoredPassage, ...]:
        """Return the highest-scoring passages without document aggregation."""

        _positive("passages", passages)
        query_vector = np.asarray(self.encoder.encode(query), dtype=np.float32)
        if query_vector.shape != (self.release.manifest.vector_dimension,):
            raise ValueError("query and resident vector dimensions do not match")
        if not np.isfinite(query_vector).all() or not np.isclose(
            np.linalg.norm(query_vector), 1.0, rtol=0.0, atol=1e-4
        ):
            raise ValueError("query vector must be finite and unit-normalized")
        scores = self._score(query_vector)
        selected = sorted(
            range(len(self.release.passages)),
            key=lambda index: (
                -float(scores[index]),
                self.release.passages[index].passage_id,
            ),
        )[:passages]
        return tuple(
            ScoredPassage(self.release.passages[index], float(scores[index]))
            for index in selected
        )

    def _score(self, query_vector: np.ndarray) -> np.ndarray:
        if self.device == "cpu":
            return np.asarray(self._vectors @ query_vector, dtype=np.float32)
        import torch

        query = torch.as_tensor(query_vector, device="cuda")
        result = self._vectors.mv(query).detach().cpu().numpy()
        return np.asarray(result, dtype=np.float32)


class LexicalPassageRetriever:
    def __init__(self, index: BM25Index) -> None:
        self.index = index

    def search_passages(
        self,
        query: str,
        *,
        passages: int,
    ) -> tuple[ScoredPassage, ...]:
        """Return only passages with positive lexical evidence."""

        _positive("passages", passages)
        return tuple(
            item for item in self.index.search(query, passages) if item.score > 0
        )

def _positive(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


__all__ = [
    "CachedQueryEncoder",
    "LexicalPassageRetriever",
    "ResidentExactRetriever",
]
