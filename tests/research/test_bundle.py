from __future__ import annotations

import hashlib
import importlib
import io
import json
import shutil
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import msgspec
import numpy as np
import pytest

from mast_retrieval.artifact_store import ArtifactValidationError
from mast_retrieval.chunking import (
    passage_manifest_hash,
    write_passage_manifest,
    write_passage_parquet,
)
from mast_retrieval.embedding import embed_shards
from mast_retrieval.embedding_cache import (
    EmbeddingArtifactCache,
    EmbeddingCacheIdentity,
)
from mast_retrieval.full_index import (
    ShardIndexInput,
    build_full_index_manifest,
    load_shard_index_inputs,
)
from mast_retrieval.types import Passage

T = TypeVar("T")


class MemoryStore:
    namespace = "mast-test-v1"

    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}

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
        return True

    def evict_local(self, object_key: str) -> None:
        del object_key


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
    inference_dtype = "float16"

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        values = np.asarray(
            [[float(index + 1), 1.0] for index, _text in enumerate(texts)],
            dtype=np.float32,
        )
        return values / np.linalg.norm(values, axis=1, keepdims=True)


def _expected_documents() -> dict[str, int]:
    return {f"{index:04d}": 1 for index in range(7)}


def _fixture(
    root: Path,
) -> tuple[Path, tuple[ShardIndexInput, ...], MemoryStore]:
    store = MemoryStore()
    inputs: list[ShardIndexInput] = []
    for index in range(7):
        shard = f"{index:04d}"
        text = f"private passage {shard}"
        passages = (
            Passage(
                passage_id=f"passage-{shard}",
                docid=f"doc-{shard}",
                ordinal=0,
                start_char=0,
                end_char=len(text),
                text=text,
                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            ),
        )
        shard_root = root / "canonical" / f"shard-{shard}"
        passage_path = shard_root / "passages" / "tokens-2048.parquet"
        passage_manifest_path = passage_path.with_suffix(".manifest.json")
        write_passage_parquet(passage_path, passages)
        write_passage_manifest(passage_manifest_path, passages)
        embedding_root = shard_root / "embeddings"
        manifest = embed_shards(
            FakeEmbedding(),
            passages,
            embedding_root,
            batch_size=2,
            passage_manifest_hash=passage_manifest_hash(passages),
            inference_dtype="float16",
            model_batch_size=2,
        )
        source_sha256 = hashlib.sha256(f"source-{shard}".encode()).hexdigest()
        identity = EmbeddingCacheIdentity(
            corpus_id="mast-benchmark/100k-corpus-2026",
            corpus_revision="c" * 40,
            shard=f"data/train-{index:05d}-of-00007.parquet",
            source_sha256=source_sha256,
            passage_manifest_hash=passage_manifest_hash(passages),
            chunker="semantic-text-splitter",
            chunker_version="0.32.0",
            chunk_tokens=2048,
            chunk_overlap=256,
            model_id=FakeEmbedding.model_id,
            model_revision=FakeEmbedding.model_revision,
            tokenizer_revision=FakeEmbedding.tokenizer_revision,
            query_instruction=FakeEmbedding.query_instruction,
            query_template=FakeEmbedding.query_template,
            document_prefix=FakeEmbedding.document_prefix,
            pooling=FakeEmbedding.pooling,
            normalize=FakeEmbedding.normalize,
            max_input_tokens=FakeEmbedding.max_input_tokens,
            inference_dtype=FakeEmbedding.inference_dtype,
            output_dtype="float32",
            dimension=FakeEmbedding.dimension,
            model_batch_size=FakeEmbedding.batch_size,
            artifact_batch_size=2,
        )
        assert EmbeddingArtifactCache(store, identity).publish(manifest)
        inputs.append(
            ShardIndexInput(
                shard=shard,
                source_sha256=source_sha256,
                passage_path=passage_path,
                embedding_manifest_path=manifest.path,
                cache_identity=identity,
                passage_uri=(
                    "hf://buckets/private/project/passages/shard-" + shard
                ),
                embedding_cache_uri=(
                    "hf://buckets/private/project/cache/" + identity.fingerprint()
                ),
            )
        )
    index_inputs_path = root / "index-inputs.json"
    index_inputs_path.write_text(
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
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    for item in inputs:
        shutil.rmtree(item.embedding_manifest_path.parent)
    return index_inputs_path, tuple(inputs), store


def test_builds_seven_cache_only_retrieval_archives(tmp_path: Path) -> None:
    bundle_module = importlib.import_module("mast_retrieval.research.bundle")
    index_inputs_path, _inputs, store = _fixture(tmp_path / "private")

    manifest = bundle_module.build_retrieval_bundle(
        index_inputs_path=index_inputs_path,
        output_dir=tmp_path / "bundle-a",
        artifact_store=store,
        expected_documents_by_shard=_expected_documents(),
    )

    assert manifest.schema == "mast-retrieval-bundle-v1"
    assert len(manifest.shards) == 7
    assert [row.archive for row in manifest.shards] == [
        f"shard-{index:04d}.tar" for index in range(7)
    ]
    assert all(
        (tmp_path / "bundle-a" / row.archive).is_file()
        for row in manifest.shards
    )
    assert not hasattr(store, "load_model")


def test_build_is_byte_deterministic(tmp_path: Path) -> None:
    bundle_module = importlib.import_module("mast_retrieval.research.bundle")
    first_inputs, inputs, store = _fixture(tmp_path / "private")
    first = bundle_module.build_retrieval_bundle(
        index_inputs_path=first_inputs,
        output_dir=tmp_path / "bundle-a",
        artifact_store=store,
        expected_documents_by_shard=_expected_documents(),
    )
    for item in inputs:
        shutil.rmtree(item.embedding_manifest_path.parent)
    second = bundle_module.build_retrieval_bundle(
        index_inputs_path=first_inputs,
        output_dir=tmp_path / "bundle-b",
        artifact_store=store,
        expected_documents_by_shard=_expected_documents(),
    )

    assert first == second
    assert (tmp_path / "bundle-a" / "bundle-manifest.json").read_bytes() == (
        tmp_path / "bundle-b" / "bundle-manifest.json"
    ).read_bytes()
    assert [row.sha256 for row in first.shards] == [
        row.sha256 for row in second.shards
    ]


def test_reads_and_domain_validates_bundle_manifest(tmp_path: Path) -> None:
    bundle_module = importlib.import_module("mast_retrieval.research.bundle")
    index_inputs_path, _inputs, store = _fixture(tmp_path / "private")
    expected = bundle_module.build_retrieval_bundle(
        index_inputs_path=index_inputs_path,
        output_dir=tmp_path / "bundle",
        artifact_store=store,
        expected_documents_by_shard=_expected_documents(),
    )

    assert bundle_module.read_retrieval_bundle_manifest(
        tmp_path / "bundle" / "bundle-manifest.json"
    ) == expected


def test_rejects_domain_invalid_bundle_manifest(tmp_path: Path) -> None:
    bundle_module = importlib.import_module("mast_retrieval.research.bundle")
    path = tmp_path / "bundle-manifest.json"
    path.write_text(
        json.dumps(
            {
                "schema": "mast-retrieval-bundle-v1",
                "bundle_id": "invalid",
                "index_inputs_sha256": "a" * 64,
                "corpus_id": "corpus",
                "corpus_revision": "b" * 40,
                "embedding_model_id": "model",
                "embedding_model_revision": "c" * 40,
                "tokenizer_revision": "d" * 40,
                "embedding_config_sha256": "e" * 64,
                "code_revision": "f" * 40,
                "shards": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="retrieval bundle manifest is invalid"):
        bundle_module.read_retrieval_bundle_manifest(path)


def test_invalid_embedding_cache_does_not_publish_bundle_manifest(
    tmp_path: Path,
) -> None:
    bundle_module = importlib.import_module("mast_retrieval.research.bundle")
    index_inputs_path, _inputs, store = _fixture(tmp_path / "private")
    batch_key = next(key for key in store.values if "/batches/" in key)
    store.values[batch_key] = b"corrupt"
    output_dir = tmp_path / "bundle"

    with pytest.raises(ValueError, match="no complete embedding cache hit"):
        bundle_module.build_retrieval_bundle(
            index_inputs_path=index_inputs_path,
            output_dir=output_dir,
            artifact_store=store,
            expected_documents_by_shard=_expected_documents(),
        )

    assert not (output_dir / "bundle-manifest.json").exists()


def test_builds_from_bulk_synced_read_only_cache_directory(
    tmp_path: Path,
) -> None:
    bundle_module = importlib.import_module("mast_retrieval.research.bundle")
    index_inputs_path, _inputs, store = _fixture(tmp_path / "private")
    cache_root = tmp_path / "bulk-cache"
    for key, payload in store.values.items():
        path = cache_root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    manifest = bundle_module.build_retrieval_bundle_from_cache_directory(
        index_inputs_path=index_inputs_path,
        cache_root=cache_root,
        cache_namespace=store.namespace,
        output_dir=tmp_path / "bundle",
        expected_documents_by_shard=_expected_documents(),
    )

    assert len(manifest.shards) == 7
    assert not hasattr(bundle_module, "load_embedding_model")


def _remove_canonical(inputs: tuple[ShardIndexInput, ...]) -> None:
    for item in inputs:
        shutil.rmtree(item.passage_path.parent)
        shutil.rmtree(item.embedding_manifest_path.parent)


def _rewrite_archive(
    bundle_module: object,
    bundle_dir: Path,
    mutation: str,
) -> None:
    manifest_path = bundle_dir / "bundle-manifest.json"
    manifest = bundle_module.read_retrieval_bundle_manifest(manifest_path)
    shard = manifest.shards[0]
    archive_path = bundle_dir / shard.archive
    with tarfile.open(archive_path, mode="r") as source:
        entries = [
            (member.name, source.extractfile(member).read())
            for member in source.getmembers()
        ]

    with tarfile.open(archive_path, mode="w", format=tarfile.USTAR_FORMAT) as out:
        for index, (name, payload) in enumerate(entries):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mode = 0o600
            if mutation == "symlink" and index == 0:
                info.type = tarfile.SYMTYPE
                info.linkname = "target"
                info.size = 0
                out.addfile(info)
            else:
                if mutation == "modified" and index == 0:
                    payload += b"modified"
                    info.size = len(payload)
                out.addfile(info, io.BytesIO(payload))
        if mutation in {"traversal", "duplicate", "unexpected"}:
            name, payload = entries[0]
            if mutation == "traversal":
                name = "../escape"
            elif mutation == "unexpected":
                name = "shard-0000/unexpected"
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mode = 0o600
            out.addfile(info, io.BytesIO(payload))

    replacement = msgspec.structs.replace(
        shard,
        size=archive_path.stat().st_size,
        sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),
    )
    changed = msgspec.structs.replace(
        manifest, shards=(replacement, *manifest.shards[1:])
    )
    manifest_path.write_bytes(msgspec.json.encode(changed) + b"\n")


def test_restores_complete_bundle_and_reuses_valid_destinations(
    tmp_path: Path,
) -> None:
    bundle_module = importlib.import_module("mast_retrieval.research.bundle")
    index_inputs_path, inputs, store = _fixture(tmp_path / "private")
    expected = bundle_module.build_retrieval_bundle(
        index_inputs_path=index_inputs_path,
        output_dir=tmp_path / "bundle",
        artifact_store=store,
        expected_documents_by_shard=_expected_documents(),
    )
    _remove_canonical(inputs)

    restored = bundle_module.restore_retrieval_bundle(
        bundle_dir=tmp_path / "bundle",
        index_inputs_path=index_inputs_path,
        expected_documents_by_shard=_expected_documents(),
    )
    loaded = load_shard_index_inputs(index_inputs_path)
    validated = build_full_index_manifest(
        loaded, expected_documents_by_shard=_expected_documents()
    )

    assert restored == expected
    assert validated.total_documents == 7
    assert bundle_module.restore_retrieval_bundle(
        bundle_dir=tmp_path / "bundle",
        index_inputs_path=index_inputs_path,
        expected_documents_by_shard=_expected_documents(),
    ) == expected


@pytest.mark.parametrize(
    "mutation",
    ["traversal", "symlink", "duplicate", "unexpected", "modified"],
)
def test_restore_rejects_unsafe_or_modified_archive_without_writing(
    tmp_path: Path, mutation: str
) -> None:
    bundle_module = importlib.import_module("mast_retrieval.research.bundle")
    index_inputs_path, inputs, store = _fixture(tmp_path / "private")
    bundle_dir = tmp_path / "bundle"
    bundle_module.build_retrieval_bundle(
        index_inputs_path=index_inputs_path,
        output_dir=bundle_dir,
        artifact_store=store,
        expected_documents_by_shard=_expected_documents(),
    )
    _remove_canonical(inputs)
    _rewrite_archive(bundle_module, bundle_dir, mutation)

    with pytest.raises(ValueError, match="retrieval bundle archive is invalid"):
        bundle_module.restore_retrieval_bundle(
            bundle_dir=bundle_dir,
            index_inputs_path=index_inputs_path,
            expected_documents_by_shard=_expected_documents(),
        )

    assert not (tmp_path / "escape").exists()
    assert not inputs[0].passage_path.exists()
    assert not inputs[0].embedding_manifest_path.exists()


def test_restore_rejects_archive_checksum_mismatch_before_writing(
    tmp_path: Path,
) -> None:
    bundle_module = importlib.import_module("mast_retrieval.research.bundle")
    index_inputs_path, inputs, store = _fixture(tmp_path / "private")
    bundle_dir = tmp_path / "bundle"
    manifest = bundle_module.build_retrieval_bundle(
        index_inputs_path=index_inputs_path,
        output_dir=bundle_dir,
        artifact_store=store,
        expected_documents_by_shard=_expected_documents(),
    )
    _remove_canonical(inputs)
    with (bundle_dir / manifest.shards[0].archive).open("ab") as handle:
        handle.write(b"corrupt")

    with pytest.raises(ValueError, match="retrieval bundle archive is invalid"):
        bundle_module.restore_retrieval_bundle(
            bundle_dir=bundle_dir,
            index_inputs_path=index_inputs_path,
            expected_documents_by_shard=_expected_documents(),
        )

    assert not inputs[0].passage_path.exists()


def test_restore_rejects_different_index_inputs_before_writing(
    tmp_path: Path,
) -> None:
    bundle_module = importlib.import_module("mast_retrieval.research.bundle")
    index_inputs_path, inputs, store = _fixture(tmp_path / "private")
    bundle_dir = tmp_path / "bundle"
    bundle_module.build_retrieval_bundle(
        index_inputs_path=index_inputs_path,
        output_dir=bundle_dir,
        artifact_store=store,
        expected_documents_by_shard=_expected_documents(),
    )
    _remove_canonical(inputs)
    index_inputs_path.write_text(
        index_inputs_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="index inputs do not match"):
        bundle_module.restore_retrieval_bundle(
            bundle_dir=bundle_dir,
            index_inputs_path=index_inputs_path,
            expected_documents_by_shard=_expected_documents(),
        )

    assert not inputs[0].passage_path.exists()


def test_restore_refuses_to_overwrite_invalid_existing_destination(
    tmp_path: Path,
) -> None:
    bundle_module = importlib.import_module("mast_retrieval.research.bundle")
    index_inputs_path, inputs, store = _fixture(tmp_path / "private")
    bundle_dir = tmp_path / "bundle"
    bundle_module.build_retrieval_bundle(
        index_inputs_path=index_inputs_path,
        output_dir=bundle_dir,
        artifact_store=store,
        expected_documents_by_shard=_expected_documents(),
    )
    _remove_canonical(inputs)
    inputs[0].passage_path.parent.mkdir(parents=True)
    inputs[0].passage_path.write_bytes(b"owned invalid bytes")

    with pytest.raises(
        ValueError, match="existing retrieval destination is incomplete or invalid"
    ):
        bundle_module.restore_retrieval_bundle(
            bundle_dir=bundle_dir,
            index_inputs_path=index_inputs_path,
            expected_documents_by_shard=_expected_documents(),
        )

    assert inputs[0].passage_path.read_bytes() == b"owned invalid bytes"


def test_restore_rejects_valid_but_different_existing_embeddings(
    tmp_path: Path,
) -> None:
    bundle_module = importlib.import_module("mast_retrieval.research.bundle")
    index_inputs_path, inputs, store = _fixture(tmp_path / "private")
    bundle_dir = tmp_path / "bundle"
    bundle_module.build_retrieval_bundle(
        index_inputs_path=index_inputs_path,
        output_dir=bundle_dir,
        artifact_store=store,
        expected_documents_by_shard=_expected_documents(),
    )
    manifest_path = inputs[0].embedding_manifest_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    batch_path = manifest_path.parent / manifest["batches"][0]["path"]
    changed = -np.load(batch_path, allow_pickle=False)
    with batch_path.open("wb") as handle:
        np.save(handle, changed, allow_pickle=False)
    manifest["batches"][0]["sha256"] = hashlib.sha256(
        batch_path.read_bytes()
    ).hexdigest()
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError, match="existing retrieval destination is incomplete or invalid"
    ):
        bundle_module.restore_retrieval_bundle(
            bundle_dir=bundle_dir,
            index_inputs_path=index_inputs_path,
            expected_documents_by_shard=_expected_documents(),
        )
