"""Resident semantic/lexical retrieval and deterministic document fusion."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from mast_retrieval.artifact_store import ArtifactStoreRemoteError
from mast_retrieval.lexical import BM25Index
from mast_retrieval.query_embedding_cache import (
    QueryEmbeddingCache,
    QueryEmbeddingIdentity,
)
from mast_retrieval.serving.release import LoadedServingRelease
from mast_retrieval.types import Passage, RankedDocument, ScoredPassage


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
        self._document_ids = tuple(sorted({item.docid for item in release.passages}))
        document_indexes = {
            docid: index for index, docid in enumerate(self._document_ids)
        }
        self._passage_document_indexes = np.asarray(
            [document_indexes[item.docid] for item in release.passages],
            dtype=np.int64,
        )
        by_document: list[list[int]] = [[] for _ in self._document_ids]
        for passage_index, document_index in enumerate(
            self._passage_document_indexes.tolist()
        ):
            by_document[document_index].append(passage_index)
        self._passage_indexes = tuple(
            np.asarray(indexes, dtype=np.int64) for indexes in by_document
        )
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

    def search(
        self,
        query: str,
        *,
        documents: int,
        passages_per_document: int,
    ) -> tuple[RankedDocument, ...]:
        _positive("documents", documents)
        _positive("passages_per_document", passages_per_document)
        query_vector = np.asarray(self.encoder.encode(query), dtype=np.float32)
        if query_vector.shape != (self.release.manifest.vector_dimension,):
            raise ValueError("query and resident vector dimensions do not match")
        if not np.isfinite(query_vector).all() or not np.isclose(
            np.linalg.norm(query_vector), 1.0, rtol=0.0, atol=1e-4
        ):
            raise ValueError("query vector must be finite and unit-normalized")
        scores = self._score(query_vector)
        document_scores = np.full(len(self._document_ids), -np.inf, dtype=np.float32)
        np.maximum.at(document_scores, self._passage_document_indexes, scores)
        selected = sorted(
            range(len(self._document_ids)),
            key=lambda index: (
                -float(document_scores[index]),
                self._document_ids[index],
            ),
        )[:documents]
        result: list[RankedDocument] = []
        for document_index in selected:
            passage_indexes = sorted(
                self._passage_indexes[document_index].tolist(),
                key=lambda index: (
                    -float(scores[index]),
                    self.release.passages[index].passage_id,
                ),
            )[:passages_per_document]
            result.append(
                RankedDocument(
                    docid=self._document_ids[document_index],
                    score=float(document_scores[document_index]),
                    passages=tuple(
                        ScoredPassage(
                            self.release.passages[index], float(scores[index])
                        )
                        for index in passage_indexes
                    ),
                )
            )
        return tuple(result)

    def _score(self, query_vector: np.ndarray) -> np.ndarray:
        if self.device == "cpu":
            return np.asarray(self._vectors @ query_vector, dtype=np.float32)
        import torch

        query = torch.as_tensor(query_vector, device="cuda")
        result = self._vectors.mv(query).detach().cpu().numpy()
        return np.asarray(result, dtype=np.float32)


class LexicalDocumentRetriever:
    def __init__(self, index: BM25Index) -> None:
        self.index = index

    def search(
        self,
        query: str,
        *,
        documents: int,
        passages_per_document: int,
    ) -> tuple[RankedDocument, ...]:
        return self.index.search_documents(
            query,
            documents,
            max_passages=passages_per_document,
        )


@dataclass(frozen=True, slots=True)
class FusedDocument:
    docid: str
    score: float
    passages: tuple[ScoredPassage, ...]


def rrf_fuse_documents(
    rankings: Mapping[str, Sequence[RankedDocument]],
    *,
    rank_constant: int,
) -> tuple[FusedDocument, ...]:
    _positive("rank_constant", rank_constant)
    scores: dict[str, float] = {}
    passages: dict[str, dict[str, ScoredPassage]] = {}
    for retriever_name in sorted(rankings):
        seen_documents: set[str] = set()
        for rank, document in enumerate(rankings[retriever_name], 1):
            if document.docid in seen_documents:
                raise ValueError("retriever ranking contains a duplicate document")
            seen_documents.add(document.docid)
            scores[document.docid] = scores.get(document.docid, 0.0) + 1.0 / (
                rank_constant + rank
            )
            retained = passages.setdefault(document.docid, {})
            for scored in document.passages:
                retained.setdefault(scored.passage.passage_id, scored)
    result = [
        FusedDocument(docid, score, tuple(passages[docid].values()))
        for docid, score in scores.items()
    ]
    result.sort(key=lambda item: (-item.score, item.docid))
    return tuple(result)


def select_rerank_pool(
    fused: Sequence[FusedDocument], *, limit: int
) -> tuple[Passage, ...]:
    _positive("limit", limit)
    result: list[Passage] = []
    seen: set[str] = set()
    round_index = 0
    while len(result) < limit:
        added = False
        for document in fused:
            unique = []
            local_seen: set[str] = set()
            for scored in document.passages:
                pid = scored.passage.passage_id
                if pid not in local_seen:
                    local_seen.add(pid)
                    unique.append(scored.passage)
            if round_index >= len(unique):
                continue
            passage = unique[round_index]
            if passage.passage_id not in seen:
                seen.add(passage.passage_id)
                result.append(passage)
                added = True
                if len(result) == limit:
                    return tuple(result)
        if not added:
            break
        round_index += 1
    return tuple(result)


def _positive(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


__all__ = [
    "CachedQueryEncoder",
    "FusedDocument",
    "LexicalDocumentRetriever",
    "ResidentExactRetriever",
    "rrf_fuse_documents",
    "select_rerank_pool",
]
