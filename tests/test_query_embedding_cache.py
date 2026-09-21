from __future__ import annotations

import numpy as np
import pytest

from mast_retrieval.artifact_store import ArtifactValidationError
from mast_retrieval.query_embedding_cache import (
    QueryEmbeddingCache,
    QueryEmbeddingIdentity,
)


class MemoryStore:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def read(self, object_key: str) -> bytes | None:
        return self.objects.get(object_key)

    def read_validated(self, object_key: str, decoder: object) -> object | None:
        payload = self.objects.get(object_key)
        if payload is None:
            return None
        try:
            return decoder(payload)  # type: ignore[operator]
        except ArtifactValidationError:
            self.objects.pop(object_key, None)
            return None

    def write(self, object_key: str, payload: bytes) -> bool:
        self.objects[object_key] = payload
        return True

    def evict_local(self, object_key: str) -> None:
        self.objects.pop(object_key, None)


def _identity(
    *, text_hashes: tuple[str, ...] = ("a" * 64, "b" * 64)
) -> QueryEmbeddingIdentity:
    return QueryEmbeddingIdentity(
        model_id="Qwen/Qwen3-Embedding-8B",
        model_revision="1" * 40,
        tokenizer_revision="1" * 40,
        query_instruction="instruction",
        query_template="Instruct: {instruction}\\nQuery:{text}",
        pooling="last_token",
        max_input_tokens=2048,
        normalize=True,
        inference_dtype="float16",
        model_batch_size=4,
        dimension=2,
        output_dtype="float32",
        text_sha256=text_hashes,
    )


def test_query_embedding_matrix_round_trips_with_unit_norm_validation() -> None:
    store = MemoryStore()
    cache = QueryEmbeddingCache(store, namespace="mast-v1")
    identity = _identity()
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    assert cache.read(identity) is None
    assert cache.write(identity, vectors)

    restored = cache.read(identity)
    assert restored is not None
    np.testing.assert_array_equal(restored, vectors)


def test_query_embedding_cache_rejects_provenance_and_domain_mismatches() -> None:
    store = MemoryStore()
    cache = QueryEmbeddingCache(store, namespace="mast-v1")
    identity = _identity()
    cache.write(identity, np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    other = _identity(text_hashes=("c" * 64, "d" * 64))
    store.objects[other.object_key("mast-v1")] = store.objects[
        identity.object_key("mast-v1")
    ]

    assert cache.read(other) is None
    with pytest.raises(ArtifactValidationError, match="unit-normalized"):
        cache.write(
            identity,
            np.asarray([[2.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        )


def test_query_embedding_identity_includes_inference_dtype_and_batch_size() -> None:
    common = dict(
        model_id="Qwen/Qwen3-Embedding-8B",
        model_revision="1" * 40,
        tokenizer_revision="1" * 40,
        query_instruction="instruction",
        query_template="Instruct: {instruction}\\nQuery:{text}",
        pooling="last_token",
        max_input_tokens=2048,
        normalize=True,
        dimension=2,
        output_dtype="float32",
        text_sha256=("a" * 64,),
    )

    fp16_batch4 = QueryEmbeddingIdentity(
        **common, inference_dtype="float16", model_batch_size=4
    )
    fp32_batch4 = QueryEmbeddingIdentity(
        **common, inference_dtype="float32", model_batch_size=4
    )
    fp16_batch8 = QueryEmbeddingIdentity(
        **common, inference_dtype="float16", model_batch_size=8
    )

    assert len(
        {
            fp16_batch4.fingerprint(),
            fp32_batch4.fingerprint(),
            fp16_batch8.fingerprint(),
        }
    ) == 3
