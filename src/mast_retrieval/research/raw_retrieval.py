"""Full-corpus dense retrieval and fixed-boundary Qwen reranking."""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from mast_retrieval.artifact_store import ArtifactStore, ArtifactStoreRemoteError
from mast_retrieval.embedding import load_validated_passages
from mast_retrieval.models.base import ModelSpec
from mast_retrieval.models.hf_embedding import (
    load_embedding_model,
    load_model_registry,
)
from mast_retrieval.models.qwen_reranker import (
    QwenReranker,
    resolve_reranker_runtime,
)
from mast_retrieval.query_embedding_cache import (
    QueryEmbeddingCache,
    QueryEmbeddingIdentity,
)
from mast_retrieval.quick_screen import rank_exact_manifests
from mast_retrieval.research.config import ResearchConfig
from mast_retrieval.research.contracts import SearchAudit
from mast_retrieval.research.queries import SelectedQuery
from mast_retrieval.types import Passage, ScoredPassage


class PassageReranker(Protocol):
    def score_pairs(self, query: str, passages: Sequence[Passage]) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class RankedEvidence:
    qid: str
    question_sha256: str
    retrieved_docids: tuple[str, ...]
    passages: tuple[ScoredPassage, ...]
    search_audit: SearchAudit


def _positive(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def rank_evidence(
    *,
    query: SelectedQuery,
    dense_candidates: Sequence[ScoredPassage],
    reranker: PassageReranker,
    candidate_documents: int,
    passages_per_document: int,
    candidate_passages: int,
    answer_passages: int,
) -> RankedEvidence:
    """Select the fixed dense pool, rerank once, and expose answer passages."""

    for name, value in (
        ("candidate_documents", candidate_documents),
        ("passages_per_document", passages_per_document),
        ("candidate_passages", candidate_passages),
        ("answer_passages", answer_passages),
    ):
        _positive(name, value)
    if answer_passages > candidate_passages:
        raise ValueError("answer_passages must not exceed candidate_passages")
    if hashlib.sha256(query.text.encode("utf-8")).hexdigest() != query.text_sha256:
        raise ValueError("query text hash mismatch")

    candidates = tuple(dense_candidates)
    if any(not isinstance(row, ScoredPassage) for row in candidates):
        raise TypeError("dense candidates must contain ScoredPassage records")
    passage_ids = tuple(row.passage.passage_id for row in candidates)
    if len(passage_ids) != len(set(passage_ids)):
        raise ValueError("dense candidates contain duplicate passage IDs")
    if any(not np.isfinite(row.score) for row in candidates):
        raise ValueError("dense candidate scores must be finite")

    ordered = tuple(
        sorted(candidates, key=lambda row: (-row.score, row.passage.passage_id))
    )
    selected_docids: list[str] = []
    selected_docid_set: set[str] = set()
    for row in ordered:
        docid = row.passage.docid
        if docid in selected_docid_set:
            continue
        selected_docid_set.add(docid)
        selected_docids.append(docid)
        if len(selected_docids) == candidate_documents:
            break
    if len(selected_docids) < candidate_documents:
        raise ValueError(
            f"dense retrieval returned fewer than {candidate_documents} documents"
        )

    counts: dict[str, int] = {}
    retained: list[ScoredPassage] = []
    for row in ordered:
        docid = row.passage.docid
        count = counts.get(docid, 0)
        if docid not in selected_docid_set or count >= passages_per_document:
            continue
        counts[docid] = count + 1
        retained.append(row)
    retained.sort(key=lambda row: (-row.score, row.passage.passage_id))
    if len(retained) < candidate_passages:
        raise ValueError(
            f"dense retrieval returned fewer than {candidate_passages} passages"
        )

    fixed = tuple(retained[:candidate_passages])
    started = time.perf_counter()
    scores = np.asarray(
        reranker.score_pairs(query.text, tuple(row.passage for row in fixed)),
        dtype=np.float64,
    )
    latency_ms = max(0, round((time.perf_counter() - started) * 1000))
    if scores.shape != (candidate_passages,) or not np.isfinite(scores).all():
        raise ValueError(
            f"reranker must return {candidate_passages} finite passage scores"
        )
    order = sorted(
        range(candidate_passages),
        key=lambda index: (-float(scores[index]), index),
    )
    ranked = tuple(
        ScoredPassage(fixed[index].passage, float(scores[index]))
        for index in order[:answer_passages]
    )
    docids = tuple(selected_docids)
    return RankedEvidence(
        qid=query.qid,
        question_sha256=query.text_sha256,
        retrieved_docids=docids,
        passages=ranked,
        search_audit=SearchAudit(
            query_sha256=query.text_sha256,
            original_query=True,
            candidate_documents=candidate_documents,
            candidate_passages=candidate_passages,
            retrieved_docids=docids,
            latency_ms=latency_ms,
        ),
    )


DenseSource = Callable[[str], Sequence[ScoredPassage]]


class FullCorpusRawRetriever:
    """Lazy full-corpus Qwen retriever hidden behind one typed search call."""

    def __init__(
        self,
        *,
        config: ResearchConfig,
        index_inputs_path: Path | None = None,
        device: str = "auto",
        artifact_store: ArtifactStore | None = None,
    ) -> None:
        self.config = config
        self.index_inputs_path = Path(
            index_inputs_path or config.artifacts.index_inputs
        )
        try:
            index = json.loads(self.index_inputs_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("full-index input manifest is unreadable") from exc
        raw_shards = index.get("shards") if isinstance(index, dict) else None
        if not isinstance(raw_shards, list) or len(raw_shards) != 7:
            raise ValueError("full index must contain exactly seven shards")
        if any(not isinstance(row, Mapping) for row in raw_shards):
            raise ValueError("full-index shard record is invalid")
        self.raw_shards = tuple(raw_shards)
        registry = load_model_registry()
        selected = tuple(
            (key, spec)
            for key, spec in registry.items()
            if spec.model_id == config.models.embedding
            and spec.revision == config.models.embedding_revision
        )
        if len(selected) != 1:
            raise ValueError("configured embedding model is not revision-pinned")
        self.embedding_model_key, self.embedding_spec = selected[0]
        if any(
            not self._index_identity_matches(row, self.embedding_spec)
            for row in self.raw_shards
        ):
            raise ValueError("model/index provenance mismatch")
        self.runtime = resolve_reranker_runtime(device)
        self.dense_device: Literal["cpu", "cuda"] = (
            "cuda" if self.runtime.device == "cuda" else "cpu"
        )
        self.store = artifact_store or ArtifactStore.from_env()
        self.embedding_cache = QueryEmbeddingCache(
            self.store,
            namespace=self.store.namespace,
        )
        self._shards: tuple[tuple[Path, tuple[Passage, ...]], ...] | None = None
        self._embedding_model: Any | None = None
        self._reranker: PassageReranker | None = None
        self._dense_source: DenseSource = self._full_dense_candidates
        self.embedding_cache_hits = 0
        self.embedding_cache_misses = 0

    @classmethod
    def _with_adapters(
        cls,
        *,
        config: ResearchConfig,
        dense_source: DenseSource,
        reranker: PassageReranker,
    ) -> FullCorpusRawRetriever:
        instance = object.__new__(cls)
        instance.config = config
        instance.index_inputs_path = config.artifacts.index_inputs
        instance.raw_shards = ()
        instance._shards = None
        instance._embedding_model = None
        instance._reranker = reranker
        instance._dense_source = dense_source
        instance.embedding_model_key = ""
        instance.embedding_spec = None
        instance.embedding_cache_hits = 0
        instance.embedding_cache_misses = 0
        return instance

    @staticmethod
    def _index_identity_matches(row: Mapping[str, Any], spec: ModelSpec) -> bool:
        identity = row.get("cache_identity")
        return isinstance(identity, Mapping) and (
            identity.get("model_id") == spec.model_id
            and identity.get("model_revision") == spec.revision
            and identity.get("tokenizer_revision")
            == (spec.tokenizer_revision or spec.revision)
            and identity.get("dimension") == spec.dimension
            and identity.get("normalize") == spec.normalize
        )

    @property
    def reranker(self) -> PassageReranker:
        if self._reranker is None:
            self._reranker = QwenReranker.from_registry(
                "qwen3_0_6b",
                max_input_tokens=4096,
                device=self.runtime.device,
            )
        return self._reranker

    def _load_shards(self) -> tuple[tuple[Path, tuple[Passage, ...]], ...]:
        if self._shards is not None:
            return self._shards
        loaded: list[tuple[Path, tuple[Passage, ...]]] = []
        for raw in self.raw_shards:
            manifest = Path(str(raw.get("embedding_manifest_path", "")))
            passage_path = Path(str(raw.get("passage_path", "")))
            if not manifest.is_file() or not passage_path.is_file():
                raise ValueError("full-index shard artifact is unavailable")
            loaded.append((manifest, tuple(load_validated_passages(passage_path))))
        self._shards = tuple(loaded)
        return self._shards

    def _embedding_identity(self, query: str) -> QueryEmbeddingIdentity:
        return self._embedding_identity_for_texts((query,))

    def _embedding_identity_for_texts(
        self, queries: Sequence[str]
    ) -> QueryEmbeddingIdentity:
        spec = self.embedding_spec
        if spec is None:
            raise ValueError(
                "embedding model is unavailable for adapter-only retriever"
            )
        if not queries or any(not isinstance(query, str) for query in queries):
            raise ValueError("query embedding batch must contain text")
        dtype = "float16" if self.runtime.device != "cpu" else "float32"
        if spec.dimension is None:
            raise ValueError("embedding dimension is missing from registry")
        if spec.max_input_tokens is None:
            raise ValueError("embedding token limit is missing from registry")
        return QueryEmbeddingIdentity(
            model_id=spec.model_id,
            model_revision=spec.revision,
            tokenizer_revision=spec.tokenizer_revision or spec.revision,
            query_instruction=spec.query_instruction,
            query_template=spec.query_template
            or "Instruct: {instruction}\nQuery: {text}",
            pooling=spec.pooling,
            max_input_tokens=spec.max_input_tokens,
            normalize=spec.normalize,
            inference_dtype=dtype,
            model_batch_size=spec.batch_size,
            dimension=spec.dimension,
            output_dtype="float32",
            text_sha256=tuple(
                hashlib.sha256(query.encode("utf-8")).hexdigest()
                for query in queries
            ),
        )

    def query_vectors(self, queries: Sequence[str]) -> np.ndarray:
        """Return one cache-addressed matrix for the requested query batch."""

        values = tuple(queries)
        identity = self._embedding_identity_for_texts(values)
        try:
            cached = self.embedding_cache.read(identity)
        except ArtifactStoreRemoteError:
            cached = None
            warnings.warn(
                "remote query-embedding cache unavailable; continuing with L1/model",
                RuntimeWarning,
                stacklevel=2,
            )
        if cached is not None:
            self.embedding_cache_hits += 1
            return cached
        self.embedding_cache_misses += 1
        if self._embedding_model is None:
            import torch  # type: ignore[import-not-found]

            dtype = torch.float16 if self.runtime.device != "cpu" else torch.float32
            inference_dtype = "float16" if self.runtime.device != "cpu" else "float32"
            self._embedding_model = load_embedding_model(
                self.embedding_model_key,
                device=self.runtime.device,
                dtype=dtype,
                inference_dtype=inference_dtype,
                batch_size=4,
            )
        vectors = np.asarray(
            self._embedding_model.embed_queries(values),
            dtype=np.float32,
        )
        self.embedding_cache.write(identity, vectors)
        return vectors

    def _query_vector(self, query: str) -> np.ndarray:
        return self.query_vectors((query,))

    def _full_dense_candidates(self, query: str) -> tuple[ScoredPassage, ...]:
        rankings = rank_exact_manifests(
            self._query_vector(query),
            self._load_shards(),
            top_documents=self.config.retrieval.candidate_documents,
            passages_per_document=self.config.retrieval.passages_per_document,
            device=self.dense_device,
            query_batch_size=1,
            normalized=True,
        )
        if len(rankings) != 1:
            raise ValueError("dense retrieval did not return one query ranking")
        candidates = tuple(
            passage for document in rankings[0] for passage in document.passages
        )
        return tuple(
            sorted(candidates, key=lambda row: (-row.score, row.passage.passage_id))
        )

    def search(self, query: SelectedQuery) -> RankedEvidence:
        """Search the untouched query once and return its fixed answer bundle."""

        return rank_evidence(
            query=query,
            dense_candidates=self._dense_source(query.text),
            reranker=self.reranker,
            candidate_documents=self.config.retrieval.candidate_documents,
            passages_per_document=self.config.retrieval.passages_per_document,
            candidate_passages=self.config.reranking.candidate_passages,
            answer_passages=self.config.reranking.answer_passages,
        )


__all__ = ["FullCorpusRawRetriever", "RankedEvidence", "rank_evidence"]
