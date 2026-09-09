from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import msgspec
import numpy as np
import pytest

import mast_retrieval.full_index as full_index_module
from mast_retrieval.chunking import (
    passage_manifest_hash,
    write_passage_parquet,
)
from mast_retrieval.embedding import embed_shards
from mast_retrieval.embedding_cache import EmbeddingCacheIdentity
from mast_retrieval.full_index import (
    ShardIndexInput,
    build_full_index_manifest,
    read_full_index_manifest,
    write_full_index_manifest,
)
from mast_retrieval.types import Passage


class FakeEmbedding:
    dimension = 2
    max_input_tokens = 2048
    model_id = "fake/model"
    tokenizer_revision = "b" * 40
    query_instruction = "retrieve"
    query_template = "Query:{text}"
    document_prefix = ""
    pooling = "last_token"
    normalize = True
    batch_size = 2
    device = "cpu"
    inference_dtype = "float16"

    def __init__(self, revision: str = "a" * 40) -> None:
        self.model_revision = revision

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        values = np.asarray(
            [[float(index + 1), 1.0] for index, _text in enumerate(texts)],
            dtype=np.float32,
        )
        return values / np.linalg.norm(values, axis=1, keepdims=True)


def _input(
    root: Path,
    shard: str,
    *,
    docid: str | None = None,
    model_revision: str = "a" * 40,
) -> ShardIndexInput:
    text = f"private passage {shard}"
    passage = Passage(
        passage_id=f"passage-{shard}",
        docid=docid or f"doc-{shard}",
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )
    passages = (passage,)
    shard_root = root / shard
    passage_path = shard_root / "passages.parquet"
    write_passage_parquet(passage_path, passages)
    model = FakeEmbedding(model_revision)
    embedding_path = shard_root / "embeddings"
    manifest = embed_shards(
        model,
        passages,
        embedding_path,
        batch_size=2,
        passage_manifest_hash=passage_manifest_hash(passages),
        inference_dtype="float16",
        model_batch_size=2,
    )
    source_sha256 = hashlib.sha256(f"source-{shard}".encode()).hexdigest()
    identity = EmbeddingCacheIdentity(
        corpus_id="mast-benchmark/100k-corpus-2026",
        corpus_revision="c" * 40,
        shard=f"data/train-{int(shard):05d}-of-00007.parquet",
        source_sha256=source_sha256,
        passage_manifest_hash=passage_manifest_hash(passages),
        chunker="semantic-text-splitter",
        chunker_version="0.32.0",
        chunk_tokens=2048,
        chunk_overlap=256,
        model_id="fake/model",
        model_revision=model_revision,
        tokenizer_revision="b" * 40,
        query_instruction="retrieve",
        query_template="Query:{text}",
        document_prefix="",
        pooling="last_token",
        normalize=True,
        max_input_tokens=2048,
        inference_dtype="float16",
        output_dtype="float32",
        dimension=2,
        model_batch_size=2,
        artifact_batch_size=2,
    )
    assert manifest.config_hash == identity.embedding_config_hash()
    return ShardIndexInput(
        shard=shard,
        source_sha256=source_sha256,
        passage_path=passage_path,
        embedding_manifest_path=manifest.path,
        cache_identity=identity,
        passage_uri=(
            "hf://buckets/private/project/artifacts/full/passages/"
            f"shard-{shard}"
        ),
        embedding_cache_uri=(
            "hf://buckets/private/project/cache/" + identity.fingerprint()
        ),
    )


def _all_inputs(root: Path) -> tuple[ShardIndexInput, ...]:
    return tuple(_input(root, f"{index:04d}") for index in range(7))


def _expected_documents() -> dict[str, int]:
    return {f"{index:04d}": 1 for index in range(7)}


def _write_input_manifest(path: Path, inputs: tuple[ShardIndexInput, ...]) -> None:
    path.write_text(
        json.dumps(
            {
                "shards": [
                    {
                        "shard": item.shard,
                        "source_sha256": item.source_sha256,
                        "passage_path": str(item.passage_path),
                        "embedding_manifest_path": str(
                            item.embedding_manifest_path
                        ),
                        "cache_identity": msgspec.to_builtins(item.cache_identity),
                        "passage_uri": item.passage_uri,
                        "embedding_cache_uri": item.embedding_cache_uri,
                    }
                    for item in inputs
                ]
            }
        ),
        encoding="utf-8",
    )


def test_loads_private_shard_index_inputs(tmp_path: Path) -> None:
    inputs = _all_inputs(tmp_path / "private")
    path = tmp_path / "index-inputs.json"
    _write_input_manifest(path, inputs)

    assert full_index_module.load_shard_index_inputs(path) == inputs


@pytest.mark.parametrize(
    "payload",
    [
        {"shards": {}},
        {"shards": [{"shard": "0000"}]},
        {"shards": [{"cache_identity": {"corpus_id": "broken"}}]},
    ],
)
def test_rejects_invalid_private_shard_index_inputs(
    tmp_path: Path, payload: object
) -> None:
    path = tmp_path / "index-inputs.json"
    path.write_bytes(msgspec.json.encode(payload))

    with pytest.raises(
        ValueError, match="private shard input manifest is invalid"
    ):
        full_index_module.load_shard_index_inputs(path)


def test_builds_complete_sanitized_full_index_manifest(tmp_path: Path) -> None:
    inputs = _all_inputs(tmp_path / "private")

    manifest = build_full_index_manifest(
        inputs, expected_documents_by_shard=_expected_documents()
    )
    path = write_full_index_manifest(tmp_path / "global.json", manifest)
    restored = read_full_index_manifest(path)
    serialized = path.read_text(encoding="utf-8")

    assert restored == manifest
    assert restored.total_documents == 7
    assert restored.total_passages == 7
    assert tuple(record.shard for record in restored.shards) == tuple(
        f"{index:04d}" for index in range(7)
    )
    assert all(record.document_count == 1 for record in restored.shards)
    assert all(record.passage_count == 1 for record in restored.shards)
    assert "private passage" not in serialized
    assert str(tmp_path) not in serialized


def test_rejects_duplicate_document_ids_across_shards(tmp_path: Path) -> None:
    inputs = list(_all_inputs(tmp_path / "private"))
    inputs[1] = _input(tmp_path / "duplicate", "0001", docid="doc-0000")

    with pytest.raises(ValueError, match="duplicate document ID"):
        build_full_index_manifest(
            inputs, expected_documents_by_shard=_expected_documents()
        )


def test_rejects_incompatible_embedding_provenance(tmp_path: Path) -> None:
    inputs = list(_all_inputs(tmp_path / "private"))
    inputs[-1] = _input(
        tmp_path / "changed-model", "0006", model_revision="d" * 40
    )

    with pytest.raises(ValueError, match="incompatible embedding provenance"):
        build_full_index_manifest(
            inputs, expected_documents_by_shard=_expected_documents()
        )


def test_rejects_corrupt_embedding_batch(tmp_path: Path) -> None:
    inputs = list(_all_inputs(tmp_path / "private"))
    manifest_path = inputs[3].embedding_manifest_path
    batch_path = manifest_path.parent / "batch-000000.npy"
    batch_path.write_bytes(b"corrupt")

    with pytest.raises(ValueError, match="checksum"):
        build_full_index_manifest(
            inputs, expected_documents_by_shard=_expected_documents()
        )


def test_rejects_cache_identity_mismatch(tmp_path: Path) -> None:
    inputs = list(_all_inputs(tmp_path / "private"))
    inputs[2] = replace(
        inputs[2],
        cache_identity=msgspec.structs.replace(
            inputs[2].cache_identity, source_sha256="f" * 64
        ),
    )

    with pytest.raises(ValueError, match="cache identity"):
        build_full_index_manifest(
            inputs, expected_documents_by_shard=_expected_documents()
        )
