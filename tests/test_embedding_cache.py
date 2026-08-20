from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TypeVar

import msgspec
import numpy as np
import pytest

from mast_retrieval.artifact_store import (
    ArtifactStore,
    ArtifactStoreRemoteError,
    ArtifactValidationError,
)
from mast_retrieval.chunking import passage_manifest_hash
from mast_retrieval.embedding import (
    EmbeddingManifest,
    embed_shards,
    exact_search,
)
from mast_retrieval.embedding_cache import (
    EmbeddingArtifactCache,
    EmbeddingCacheIdentity,
)
from mast_retrieval.types import Passage

T = TypeVar("T")


class MemoryStore:
    namespace = "mast-test-v1"

    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}
        self.writes: list[str] = []

    def read(self, object_key: str) -> bytes | None:
        return self.values.get(object_key)

    def read_validated(
        self, object_key: str, decoder: Callable[[bytes], T]
    ) -> T | None:
        payload = self.read(object_key)
        if payload is None:
            return None
        try:
            return decoder(payload)
        except ArtifactValidationError:
            return None

    def write(self, object_key: str, payload: bytes) -> bool:
        self.values[object_key] = payload
        self.writes.append(object_key)
        return True

    def evict_local(self, object_key: str) -> None:
        del object_key


class RepairingMemoryStore(MemoryStore):
    def __init__(self) -> None:
        super().__init__()
        self.remote: dict[str, bytes] = {}

    def write(self, object_key: str, payload: bytes) -> bool:
        self.remote[object_key] = payload
        return super().write(object_key, payload)

    def read_validated(
        self, object_key: str, decoder: Callable[[bytes], T]
    ) -> T | None:
        payload = self.values.get(object_key)
        if payload is not None:
            try:
                return decoder(payload)
            except ArtifactValidationError:
                self.values.pop(object_key, None)
        payload = self.remote.get(object_key)
        if payload is None:
            return None
        try:
            value = decoder(payload)
        except ArtifactValidationError:
            return None
        self.values[object_key] = payload
        return value


class FakeEmbedding:
    dimension = 2
    max_input_tokens = 2048
    model_id = "fake/model"
    model_revision = "a" * 40
    tokenizer_revision = "b" * 40
    query_instruction = "retrieve"
    query_template = "Query: {text}"
    document_prefix = ""
    pooling = "last_token"
    normalize = True
    batch_size = 2
    device = "cpu"

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        values = np.asarray(
            [[float(index + 1), 1.0] for index, _text in enumerate(texts)],
            dtype=np.float32,
        )
        return values / np.linalg.norm(values, axis=1, keepdims=True)


def passage(index: int) -> Passage:
    text = f"passage {index}"
    return Passage(
        passage_id=f"p{index}",
        docid=f"d{index}",
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


def identity(passages: tuple[Passage, ...]) -> EmbeddingCacheIdentity:
    return EmbeddingCacheIdentity(
        corpus_id="mast-benchmark/100k-corpus-2026",
        corpus_revision="c" * 40,
        shard="data/train-00000-of-00007.parquet",
        source_sha256="d" * 64,
        passage_manifest_hash=passage_manifest_hash(passages),
        chunker="semantic-text-splitter",
        chunker_version="0.32.0",
        chunk_tokens=2048,
        chunk_overlap=256,
        model_id="fake/model",
        model_revision="a" * 40,
        tokenizer_revision="b" * 40,
        query_instruction="retrieve",
        query_template="Query: {text}",
        document_prefix="",
        pooling="last_token",
        normalize=True,
        max_input_tokens=2048,
        inference_dtype="model-default",
        output_dtype="float32",
        dimension=2,
        model_batch_size=2,
        artifact_batch_size=2,
    )


def embedded_manifest(
    tmp_path: Path, passages: tuple[Passage, ...]
) -> EmbeddingManifest:
    return embed_shards(
        FakeEmbedding(),
        passages,
        tmp_path / "source",
        batch_size=2,
        passage_manifest_hash=passage_manifest_hash(passages),
    )


def test_complete_cache_round_trip_restores_exact_search_inputs(
    tmp_path: Path,
) -> None:
    passages = tuple(passage(index) for index in range(3))
    manifest = embedded_manifest(tmp_path, passages)
    store = MemoryStore()
    cache = EmbeddingArtifactCache(store, identity(passages))

    assert cache.publish(manifest) is True
    assert store.writes[-1].endswith("/complete.mpk")

    restored = cache.restore(tmp_path / "restored")
    assert restored is not None and restored.complete
    ranked = tuple(
        exact_search(
            np.asarray([1.0, 0.0], dtype=np.float32),
            restored,
            passages,
            top_k=1,
        )
    )
    assert ranked[0].passage.passage_id == "p1"


def test_partial_checkpoint_restores_for_resume_without_completion_marker(
    tmp_path: Path,
) -> None:
    passages = tuple(passage(index) for index in range(3))
    output = tmp_path / "partial"
    checkpoints: list[EmbeddingManifest] = []
    with pytest.raises(RuntimeError, match="interrupt"):
        embed_shards(
            FakeEmbedding(),
            passages,
            output,
            batch_size=2,
            passage_manifest_hash=passage_manifest_hash(passages),
            stop_after_batches=1,
            on_checkpoint=checkpoints.append,
        )
    store = MemoryStore()
    cache = EmbeddingArtifactCache(store, identity(passages))
    assert cache.publish(checkpoints[-1]) is True
    assert not any(key.endswith("/complete.mpk") for key in store.values)

    restored = cache.restore(tmp_path / "resumed")

    assert restored is not None and not restored.complete
    assert len(restored.batches) == 1


def test_incremental_publication_does_not_reupload_prior_batches(
    tmp_path: Path,
) -> None:
    passages = tuple(passage(index) for index in range(3))
    output = tmp_path / "incremental"
    checkpoints: list[EmbeddingManifest] = []
    with pytest.raises(RuntimeError, match="interrupt"):
        embed_shards(
            FakeEmbedding(),
            passages,
            output,
            batch_size=2,
            passage_manifest_hash=passage_manifest_hash(passages),
            stop_after_batches=1,
            on_checkpoint=checkpoints.append,
        )
    complete = embed_shards(
        FakeEmbedding(),
        passages,
        output,
        batch_size=2,
        passage_manifest_hash=passage_manifest_hash(passages),
    )
    store = MemoryStore()
    cache = EmbeddingArtifactCache(store, identity(passages))

    assert cache.publish(checkpoints[-1])
    assert cache.publish(complete)

    first_batch_writes = [
        key
        for key in store.writes
        if key.endswith(f"/batches/{complete.batches[0].sha256}.npy")
    ]
    assert len(first_batch_writes) == 1


def test_corrupt_checkpoint_is_repaired_before_restore(tmp_path: Path) -> None:
    passages = tuple(passage(index) for index in range(2))
    manifest = embedded_manifest(tmp_path, passages)
    store = RepairingMemoryStore()
    cache = EmbeddingArtifactCache(store, identity(passages))
    assert cache.publish(manifest)
    checkpoint_key = next(key for key in store.values if "/checkpoints/" in key)
    store.values[checkpoint_key] = b"corrupt"

    restored = cache.restore(tmp_path / "repaired")

    assert restored is not None and restored.complete
    assert store.values[checkpoint_key] == store.remote[checkpoint_key]


def test_mismatched_identity_or_batch_checksum_is_not_restored(tmp_path: Path) -> None:
    passages = tuple(passage(index) for index in range(2))
    manifest = embedded_manifest(tmp_path, passages)
    store = MemoryStore()
    cache = EmbeddingArtifactCache(store, identity(passages))
    assert cache.publish(manifest)

    changed = identity(passages)
    changed = EmbeddingCacheIdentity(**{**changed.as_dict(), "dimension": 3})
    assert EmbeddingArtifactCache(store, changed).restore(tmp_path / "wrong") is None

    batch_key = next(key for key in store.values if "/batches/" in key)
    store.values[batch_key] = b"corrupt"
    assert cache.restore(tmp_path / "corrupt") is None
    assert not (tmp_path / "corrupt" / "embedding-manifest.json").exists()


def test_embedding_identity_changes_when_result_affecting_input_changes() -> None:
    passages = (passage(0),)
    original = identity(passages)
    changed = EmbeddingCacheIdentity(
        **{**original.as_dict(), "inference_dtype": "float16"}
    )

    assert original.fingerprint() != changed.fingerprint()


def test_publish_rejects_non_contiguous_batch_manifest(tmp_path: Path) -> None:
    passages = tuple(passage(index) for index in range(3))
    manifest = embedded_manifest(tmp_path, passages)
    second = replace(manifest.batches[1], row_start=1)
    malformed = replace(manifest, batches=(manifest.batches[0], second))
    store = MemoryStore()
    cache = EmbeddingArtifactCache(store, identity(passages))

    with pytest.raises(ArtifactValidationError, match="batch layout"):
        cache.publish(malformed)

    assert not store.writes


@pytest.mark.parametrize("batch_path", ("../escape.npy", "/tmp/escape.npy"))
def test_restore_rejects_unsafe_remote_batch_path(
    tmp_path: Path, batch_path: str
) -> None:
    passages = tuple(passage(index) for index in range(2))
    manifest = embedded_manifest(tmp_path, passages)
    store = MemoryStore()
    cache = EmbeddingArtifactCache(store, identity(passages))
    assert cache.publish(manifest)
    checkpoint_key = next(key for key in store.values if "/checkpoints/" in key)
    checkpoint = msgspec.msgpack.decode(store.values[checkpoint_key])
    manifest_payload = json.loads(checkpoint["manifest_json"])
    manifest_payload["batches"][0]["path"] = batch_path
    manifest_json = json.dumps(manifest_payload).encode()
    checkpoint["manifest_json"] = manifest_json
    checkpoint["manifest_sha256"] = hashlib.sha256(manifest_json).hexdigest()
    store.values[checkpoint_key] = msgspec.msgpack.encode(checkpoint)

    assert cache.restore(tmp_path / "unsafe") is None
    assert not (tmp_path / "escape.npy").exists()


def test_malformed_remote_manifest_is_a_cache_miss(tmp_path: Path) -> None:
    passages = tuple(passage(index) for index in range(2))
    manifest = embedded_manifest(tmp_path, passages)
    store = MemoryStore()
    cache = EmbeddingArtifactCache(store, identity(passages))
    assert cache.publish(manifest)
    checkpoint_key = next(key for key in store.values if "/checkpoints/" in key)
    checkpoint = msgspec.msgpack.decode(store.values[checkpoint_key])
    manifest_json = b'{"schema":"mast-embedding-manifest-v2"}'
    checkpoint["manifest_json"] = manifest_json
    checkpoint["manifest_sha256"] = hashlib.sha256(manifest_json).hexdigest()
    store.values[checkpoint_key] = msgspec.msgpack.encode(checkpoint)

    assert cache.restore(tmp_path / "malformed") is None


def test_partial_l1_checkpoint_restores_while_l2_is_offline(tmp_path: Path) -> None:
    passages = tuple(passage(index) for index in range(3))
    checkpoints: list[EmbeddingManifest] = []
    with pytest.raises(RuntimeError, match="interrupt"):
        embed_shards(
            FakeEmbedding(),
            passages,
            tmp_path / "partial-source",
            batch_size=2,
            passage_manifest_hash=passage_manifest_hash(passages),
            stop_after_batches=1,
            on_checkpoint=checkpoints.append,
        )
    memory = MemoryStore()
    cache = EmbeddingArtifactCache(memory, identity(passages))
    assert cache.publish(checkpoints[-1])

    def offline(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("offline")

    local = ArtifactStore(
        "owner/private-bucket",
        tmp_path / "l1",
        prefix="experiment",
        namespace="mast-test-v1",
        api_factory=offline,
        filesystem_factory=offline,
    )
    for key, payload in memory.values.items():
        local.local_candidate(key).write_bytes(payload)

    with pytest.warns(RuntimeWarning, match="usable local checkpoint"):
        restored = EmbeddingArtifactCache(local, identity(passages)).restore(
            tmp_path / "offline-restored"
        )

    assert restored is not None and not restored.complete


def test_lagging_partial_checkpoint_cannot_replace_complete_artifact(
    tmp_path: Path,
) -> None:
    passages = tuple(passage(index) for index in range(3))
    complete = embedded_manifest(tmp_path, passages)
    checkpoints: list[EmbeddingManifest] = []

    class DifferentEmbedding(FakeEmbedding):
        def embed_passages(self, texts: list[str]) -> np.ndarray:
            values = np.asarray(
                [[1.0, float(index + 1)] for index, _text in enumerate(texts)],
                dtype=np.float32,
            )
            return values / np.linalg.norm(values, axis=1, keepdims=True)

    with pytest.raises(RuntimeError, match="interrupt"):
        embed_shards(
            DifferentEmbedding(),
            passages,
            tmp_path / "lagging",
            batch_size=2,
            passage_manifest_hash=passage_manifest_hash(passages),
            stop_after_batches=1,
            on_checkpoint=checkpoints.append,
        )
    store = MemoryStore()
    cache = EmbeddingArtifactCache(store, identity(passages))

    assert cache.publish(complete)
    assert cache.publish(checkpoints[-1])

    restored = EmbeddingArtifactCache(store, identity(passages)).restore(
        tmp_path / "still-complete"
    )
    assert restored is not None and restored.complete


def test_complete_cache_replaces_valid_stale_local_partial(tmp_path: Path) -> None:
    passages = tuple(passage(index) for index in range(3))
    complete = embedded_manifest(tmp_path, passages)
    store = MemoryStore()
    cache = EmbeddingArtifactCache(store, identity(passages))
    assert cache.publish(complete)
    partial_output = tmp_path / "stale-partial"
    with pytest.raises(RuntimeError, match="interrupt"):
        embed_shards(
            FakeEmbedding(),
            passages,
            partial_output,
            batch_size=2,
            passage_manifest_hash=passage_manifest_hash(passages),
            stop_after_batches=1,
        )

    restored = EmbeddingArtifactCache(store, identity(passages)).restore(
        partial_output
    )

    assert restored is not None and restored.complete
    assert len(restored.batches) == 2


def test_invalid_complete_cache_falls_back_to_valid_local_partial(
    tmp_path: Path,
) -> None:
    passages = tuple(passage(index) for index in range(3))
    complete = embedded_manifest(tmp_path, passages)
    store = MemoryStore()
    cache = EmbeddingArtifactCache(store, identity(passages))
    assert cache.publish(complete)
    partial_output = tmp_path / "resumable-partial"
    with pytest.raises(RuntimeError, match="interrupt"):
        embed_shards(
            FakeEmbedding(),
            passages,
            partial_output,
            batch_size=2,
            passage_manifest_hash=passage_manifest_hash(passages),
            stop_after_batches=1,
        )
    second_batch_key = next(
        key
        for key in store.values
        if key.endswith(f"/{complete.batches[1].sha256}.npy")
    )
    del store.values[second_batch_key]

    with pytest.warns(RuntimeWarning, match="using local checkpoint"):
        restored = EmbeddingArtifactCache(store, identity(passages)).restore(
            partial_output
        )

    assert restored is not None and not restored.complete
    assert len(restored.batches) == 1


def test_complete_cache_l2_outage_falls_back_to_valid_local_partial(
    tmp_path: Path,
) -> None:
    passages = tuple(passage(index) for index in range(3))
    complete = embedded_manifest(tmp_path, passages)

    class OfflineOnMissingStore(MemoryStore):
        def read_validated(
            self, object_key: str, decoder: Callable[[bytes], T]
        ) -> T | None:
            if object_key not in self.values:
                raise ArtifactStoreRemoteError("offline")
            return super().read_validated(object_key, decoder)

    store = OfflineOnMissingStore()
    cache = EmbeddingArtifactCache(store, identity(passages))
    assert cache.publish(complete)
    partial_output = tmp_path / "offline-resumable-partial"
    with pytest.raises(RuntimeError, match="interrupt"):
        embed_shards(
            FakeEmbedding(),
            passages,
            partial_output,
            batch_size=2,
            passage_manifest_hash=passage_manifest_hash(passages),
            stop_after_batches=1,
        )
    second_batch_key = next(
        key
        for key in store.values
        if key.endswith(f"/{complete.batches[1].sha256}.npy")
    )
    del store.values[second_batch_key]

    with pytest.warns(RuntimeWarning, match="usable local checkpoint"):
        restored = EmbeddingArtifactCache(store, identity(passages)).restore(
            partial_output
        )

    assert restored is not None and not restored.complete
    assert len(restored.batches) == 1


def test_publish_rejects_non_normalized_vectors_for_normalized_identity(
    tmp_path: Path,
) -> None:
    passages = tuple(passage(index) for index in range(2))

    class NonNormalizedEmbedding(FakeEmbedding):
        def embed_passages(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 2), dtype=np.float32)

    manifest = embed_shards(
        NonNormalizedEmbedding(),
        passages,
        tmp_path / "not-normalized",
        batch_size=2,
        passage_manifest_hash=passage_manifest_hash(passages),
    )

    with pytest.raises(ArtifactValidationError, match="not normalized"):
        EmbeddingArtifactCache(MemoryStore(), identity(passages)).publish(manifest)


def test_cold_l1_does_not_turn_l2_outage_into_cache_miss(tmp_path: Path) -> None:
    passages = (passage(0),)

    class OfflineStore(MemoryStore):
        def read_validated(
            self, object_key: str, decoder: Callable[[bytes], T]
        ) -> T | None:
            del object_key, decoder
            raise ArtifactStoreRemoteError("offline")

    with pytest.raises(ArtifactStoreRemoteError, match="before embedding"):
        EmbeddingArtifactCache(OfflineStore(), identity(passages)).restore(
            tmp_path / "cold"
        )
