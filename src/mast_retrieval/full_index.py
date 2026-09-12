"""Typed inventory for the private seven-shard exact-search index."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import msgspec
import numpy as np

from mast_retrieval.chunking import passage_manifest_hash
from mast_retrieval.embedding import (
    EmbeddingManifest,
    iter_embedding_batches,
    load_validated_passages,
    read_embedding_manifest,
)
from mast_retrieval.embedding_cache import EmbeddingCacheIdentity

_SCHEMA = "mast-full-index-v1"
MAST_DOCUMENTS_BY_SHARD = {
    "0000": 14_314,
    "0001": 14_314,
    "0002": 14_314,
    "0003": 14_314,
    "0004": 14_313,
    "0005": 14_313,
    "0006": 14_313,
}


@dataclass(frozen=True, slots=True)
class ShardIndexInput:
    """Private local paths plus durable identities for one physical shard."""

    shard: str
    source_sha256: str
    passage_path: Path
    embedding_manifest_path: Path
    cache_identity: EmbeddingCacheIdentity
    passage_uri: str
    embedding_cache_uri: str


class ShardIndexRecord(msgspec.Struct, frozen=True):
    """Sanitized durable record for one independently reusable shard."""

    shard: str
    source_sha256: str
    document_count: int
    passage_count: int
    passage_file_sha256: str
    passage_manifest_sha256: str
    embedding_manifest_sha256: str
    cache_identity: EmbeddingCacheIdentity
    cache_identity_sha256: str
    passage_uri: str
    embedding_cache_uri: str


class FullIndexManifest(msgspec.Struct, frozen=True):
    """Sanitized global inventory; no local paths or corpus text."""

    schema: str
    corpus_id: str
    corpus_revision: str
    total_documents: int
    total_passages: int
    shards: tuple[ShardIndexRecord, ...]


def load_shard_index_inputs(path: Path) -> tuple[ShardIndexInput, ...]:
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
        ValueError,
        msgspec.ValidationError,
    ) as exc:
        raise ValueError("private shard input manifest is invalid") from exc
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _embedding_provenance(manifest: EmbeddingManifest) -> tuple[object, ...]:
    return (
        manifest.schema,
        manifest.model_id,
        manifest.model_revision,
        manifest.tokenizer_revision,
        manifest.config_hash,
        manifest.inference_dtype,
        manifest.model_batch_size,
        manifest.dimension,
        manifest.dtype,
        manifest.batch_size,
    )


def _validate_uri(value: str, description: str) -> None:
    if (
        not value.startswith("hf://buckets/")
        or value.endswith("/")
        or any(char in value for char in "?#\\")
    ):
        raise ValueError(f"{description} URI is invalid")


def _validate_identity(
    item: ShardIndexInput,
    manifest: EmbeddingManifest,
    actual_passage_hash: str,
) -> None:
    identity = item.cache_identity
    expected_source = f"data/train-{int(item.shard):05d}-of-00007.parquet"
    if (
        identity.shard != expected_source
        or identity.source_sha256 != item.source_sha256
        or identity.passage_manifest_hash != actual_passage_hash
        or manifest.model_id != identity.model_id
        or manifest.model_revision != identity.model_revision
        or manifest.tokenizer_revision != identity.tokenizer_revision
        or manifest.config_hash != identity.embedding_config_hash()
        or manifest.passage_manifest_hash != actual_passage_hash
        or manifest.inference_dtype != identity.inference_dtype
        or manifest.model_batch_size != identity.model_batch_size
        or manifest.dimension != identity.dimension
        or manifest.dtype != identity.output_dtype
        or manifest.batch_size != identity.artifact_batch_size
        or not item.embedding_cache_uri.endswith(identity.fingerprint())
    ):
        raise ValueError(f"shard {item.shard} cache identity mismatch")


def _validate_manifest_domain(manifest: FullIndexManifest) -> None:
    if manifest.schema != _SCHEMA or not manifest.shards:
        raise ValueError("full-index manifest schema is invalid")
    shards = tuple(record.shard for record in manifest.shards)
    if shards != tuple(sorted(shards)) or len(set(shards)) != len(shards):
        raise ValueError("full-index manifest shard layout is invalid")
    if manifest.total_documents != sum(
        record.document_count for record in manifest.shards
    ) or manifest.total_passages != sum(
        record.passage_count for record in manifest.shards
    ):
        raise ValueError("full-index manifest totals are invalid")
    for record in manifest.shards:
        if (
            record.document_count <= 0
            or record.passage_count <= 0
            or record.cache_identity_sha256 != record.cache_identity.fingerprint()
        ):
            raise ValueError("full-index shard record is invalid")
        _validate_uri(record.passage_uri, "passage")
        _validate_uri(record.embedding_cache_uri, "embedding cache")


def build_full_index_manifest(
    inputs: Sequence[ShardIndexInput],
    *,
    expected_documents_by_shard: Mapping[str, int] = MAST_DOCUMENTS_BY_SHARD,
) -> FullIndexManifest:
    """Validate every private shard and return a sanitized global inventory."""

    expected_shards = tuple(sorted(expected_documents_by_shard))
    by_shard = {item.shard: item for item in inputs}
    if len(by_shard) != len(inputs) or tuple(sorted(by_shard)) != expected_shards:
        raise ValueError("full index must contain each expected shard exactly once")
    all_docids: set[str] = set()
    all_passage_ids: set[str] = set()
    provenance: tuple[object, ...] | None = None
    records: list[ShardIndexRecord] = []
    corpus_id: str | None = None
    corpus_revision: str | None = None
    for shard in expected_shards:
        item = by_shard[shard]
        if len(shard) != 4 or not shard.isdigit():
            raise ValueError("shard identifier is invalid")
        _validate_uri(item.passage_uri, "passage")
        _validate_uri(item.embedding_cache_uri, "embedding cache")
        passages = load_validated_passages(item.passage_path)
        document_ids = {passage.docid for passage in passages}
        passage_ids = {passage.passage_id for passage in passages}
        if len(document_ids) != expected_documents_by_shard[shard]:
            raise ValueError(f"shard {shard} document count mismatch")
        if len(passage_ids) != len(passages):
            raise ValueError(f"shard {shard} contains duplicate passage IDs")
        if all_docids & document_ids:
            raise ValueError("full index contains a duplicate document ID")
        if all_passage_ids & passage_ids:
            raise ValueError("full index contains a duplicate passage ID")
        all_docids.update(document_ids)
        all_passage_ids.update(passage_ids)
        actual_passage_hash = passage_manifest_hash(passages)
        manifest = read_embedding_manifest(item.embedding_manifest_path)
        if not manifest.complete or manifest.total_rows != len(passages):
            raise ValueError(f"shard {shard} embedding rows are incomplete")
        _validate_identity(item, manifest, actual_passage_hash)
        current_provenance = _embedding_provenance(manifest)
        if provenance is None:
            provenance = current_provenance
            corpus_id = item.cache_identity.corpus_id
            corpus_revision = item.cache_identity.corpus_revision
        elif current_provenance != provenance:
            raise ValueError("full index has incompatible embedding provenance")
        if (
            item.cache_identity.corpus_id != corpus_id
            or item.cache_identity.corpus_revision != corpus_revision
        ):
            raise ValueError("full index has incompatible corpus provenance")
        row_count = 0
        for vectors in iter_embedding_batches(manifest):
            if item.cache_identity.normalize:
                norms = np.linalg.norm(vectors, axis=1)
                if not np.allclose(norms, 1.0, rtol=0.0, atol=1e-4):
                    raise ValueError(f"shard {shard} vectors are not normalized")
            row_count += len(vectors)
        if row_count != len(passages):
            raise ValueError(f"shard {shard} vector row count mismatch")
        records.append(
            ShardIndexRecord(
                shard=shard,
                source_sha256=item.source_sha256,
                document_count=len(document_ids),
                passage_count=len(passages),
                passage_file_sha256=_sha256_file(item.passage_path),
                passage_manifest_sha256=actual_passage_hash,
                embedding_manifest_sha256=_sha256_file(
                    item.embedding_manifest_path
                ),
                cache_identity=item.cache_identity,
                cache_identity_sha256=item.cache_identity.fingerprint(),
                passage_uri=item.passage_uri,
                embedding_cache_uri=item.embedding_cache_uri,
            )
        )
    assert corpus_id is not None and corpus_revision is not None
    result = FullIndexManifest(
        schema=_SCHEMA,
        corpus_id=corpus_id,
        corpus_revision=corpus_revision,
        total_documents=len(all_docids),
        total_passages=len(all_passage_ids),
        shards=tuple(records),
    )
    _validate_manifest_domain(result)
    return result


def write_full_index_manifest(path: Path, manifest: FullIndexManifest) -> Path:
    """Atomically write one sanitized full-index manifest."""

    _validate_manifest_domain(manifest)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        payload = msgspec.json.encode(manifest) + b"\n"
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def read_full_index_manifest(path: Path) -> FullIndexManifest:
    """Read and domain-validate one sanitized full-index manifest."""

    try:
        payload = Path(path).read_bytes()
        manifest = msgspec.json.decode(payload, type=FullIndexManifest)
    except (OSError, msgspec.DecodeError) as exc:
        raise ValueError("full-index manifest is unreadable") from exc
    _validate_manifest_domain(manifest)
    return manifest


__all__ = [
    "FullIndexManifest",
    "MAST_DOCUMENTS_BY_SHARD",
    "ShardIndexInput",
    "ShardIndexRecord",
    "build_full_index_manifest",
    "load_shard_index_inputs",
    "read_full_index_manifest",
    "write_full_index_manifest",
]
