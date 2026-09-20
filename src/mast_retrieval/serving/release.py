"""Build and load one immutable, checksum-verified serving release."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import msgspec
import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as parquet  # type: ignore[import-untyped]

from mast_retrieval.chunking import passage_manifest_hash
from mast_retrieval.embedding import (
    iter_embedding_batches,
    load_validated_passages,
    read_embedding_manifest,
)
from mast_retrieval.full_index import ShardIndexInput, build_full_index_manifest
from mast_retrieval.lexical import BM25Index
from mast_retrieval.models.base import ModelSpec
from mast_retrieval.models.hf_embedding import load_model_registry
from mast_retrieval.models.qwen_reranker import (
    OFFICIAL_INSTRUCTION,
    OFFICIAL_PREFIX,
    OFFICIAL_SUFFIX,
    RerankerSpec,
    load_reranker_registry,
)
from mast_retrieval.serving.config import RetrieverConfig, ServingConfig
from mast_retrieval.types import Document, Passage

_SCHEMA = "mast-serving-release-v1"


class ReleaseFile(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    path: str
    size: int
    sha256: str


class ServingReleaseManifest(
    msgspec.Struct, frozen=True, forbid_unknown_fields=True
):
    schema: str
    release_sha256: str
    corpus_id: str
    corpus_revision: str
    embedding_model_id: str
    embedding_model_revision: str
    embedding_config_sha256: str
    embedding_artifact_batch_size: int
    reranker_model_id: str
    reranker_model_revision: str
    reranker_tokenizer_revision: str
    reranker_config_sha256: str
    lexical_config_sha256: str
    tokenizer_revision: str
    passage_manifest_sha256: str
    total_documents: int
    total_passages: int
    vector_dimension: int
    files: tuple[ReleaseFile, ...]


@dataclass(frozen=True, slots=True)
class StoredDocument:
    docid: str
    text: str
    url: str
    text_sha256: str
    title: str | None = None


@dataclass(frozen=True, slots=True)
class LoadedServingRelease:
    root: Path
    manifest: ServingReleaseManifest
    documents: Mapping[str, StoredDocument]
    passages: tuple[Passage, ...]
    vectors: np.ndarray
    bm25: BM25Index


def build_serving_release(
    *,
    config: ServingConfig,
    index_inputs: Sequence[ShardIndexInput],
    documents: Iterable[Document],
    output_dir: Path,
    expected_documents_by_shard: Mapping[str, int],
) -> ServingReleaseManifest:
    """Validate existing artifacts and atomically promote a serving release."""

    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.{uuid.uuid4().hex}.tmp"
    try:
        full = build_full_index_manifest(
            index_inputs,
            expected_documents_by_shard=expected_documents_by_shard,
        )
        if (
            full.corpus_id != config.corpus_id
            or full.corpus_revision != config.corpus_revision
        ):
            raise ValueError("serving config and index corpus identity mismatch")
        ordered_inputs = tuple(sorted(index_inputs, key=lambda item: item.shard))
        passages = tuple(
            passage
            for item in ordered_inputs
            for passage in load_validated_passages(item.passage_path)
        )
        canonical_documents = _validate_documents(documents, passages)
        first_identity = ordered_inputs[0].cache_identity
        embedding_spec = _embedding_spec(config)
        _validate_embedding_identity(embedding_spec, first_identity)
        if embedding_serving_config_sha256(
            embedding_spec,
            artifact_batch_size=first_identity.artifact_batch_size,
        ) != first_identity.embedding_config_hash():
            raise ValueError("serving config and embedding index identity mismatch")
        reranker_spec = _reranker_spec(config)

        staging.mkdir()
        _write_documents(staging / "documents.parquet", canonical_documents)
        _write_passages(staging / "passages.parquet", passages)
        vector_path = staging / "semantic-primary" / "vectors.npy"
        _write_vectors(vector_path, ordered_inputs, full.total_passages)
        lexical = _lexical_config(config)
        BM25Index(passages, k1=lexical.k1, b=lexical.b).save(
            staging / "lexical-primary"
        )

        files = _inventory_files(staging)
        manifest_without_digest = ServingReleaseManifest(
            schema=_SCHEMA,
            release_sha256="",
            corpus_id=full.corpus_id,
            corpus_revision=full.corpus_revision,
            embedding_model_id=first_identity.model_id,
            embedding_model_revision=first_identity.model_revision,
            embedding_config_sha256=first_identity.embedding_config_hash(),
            embedding_artifact_batch_size=first_identity.artifact_batch_size,
            reranker_model_id=reranker_spec.model_id,
            reranker_model_revision=reranker_spec.revision,
            reranker_tokenizer_revision=(
                reranker_spec.tokenizer_revision or reranker_spec.revision
            ),
            reranker_config_sha256=reranker_serving_config_sha256(reranker_spec),
            lexical_config_sha256=lexical.fingerprint(),
            tokenizer_revision=first_identity.tokenizer_revision,
            passage_manifest_sha256=passage_manifest_hash(passages),
            total_documents=len(canonical_documents),
            total_passages=len(passages),
            vector_dimension=first_identity.dimension,
            files=files,
        )
        manifest = msgspec.structs.replace(
            manifest_without_digest,
            release_sha256=_release_digest(manifest_without_digest),
        )
        (staging / "release-manifest.json").write_bytes(
            msgspec.json.encode(manifest) + b"\n"
        )
        os.replace(staging, output)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def load_serving_release(
    root: Path, *, verify_integrity: bool = True
) -> LoadedServingRelease:
    """Load a release, optionally repeating its build-time integrity checks."""

    release_root = Path(root)
    try:
        manifest = msgspec.json.decode(
            (release_root / "release-manifest.json").read_bytes(),
            type=ServingReleaseManifest,
        )
    except (OSError, msgspec.DecodeError, msgspec.ValidationError) as exc:
        raise ValueError("serving release manifest is unreadable") from exc
    _validate_manifest(manifest)
    declared = {item.path for item in manifest.files}
    actual = {
        path.relative_to(release_root).as_posix()
        for path in release_root.rglob("*")
        if path.is_file() and path.name != "release-manifest.json"
    }
    missing = declared - actual
    if missing:
        raise ValueError(f"serving release file is missing: {sorted(missing)[0]}")
    if actual - declared:
        raise ValueError("serving release contains an undeclared file")
    for item in manifest.files:
        path = release_root / item.path
        if path.stat().st_size != item.size or (
            verify_integrity and _sha256_file(path) != item.sha256
        ):
            raise ValueError(f"serving release checksum mismatch: {item.path}")
    documents = _read_documents(release_root / "documents.parquet")
    passages = _read_passages(release_root / "passages.parquet")
    vectors = np.load(
        release_root / "semantic-primary" / "vectors.npy",
        mmap_mode="r",
        allow_pickle=False,
    )
    if (
        len(documents) != manifest.total_documents
        or len(passages) != manifest.total_passages
        or vectors.shape
        != (manifest.total_passages, manifest.vector_dimension)
    ):
        raise ValueError("serving release row identity mismatch")
    if verify_integrity:
        if passage_manifest_hash(passages) != manifest.passage_manifest_sha256:
            raise ValueError("serving release row identity mismatch")
        _validate_documents(documents.values(), passages)
    bm25 = BM25Index.load(
        release_root / "lexical-primary", passages, mmap=True
    )
    return LoadedServingRelease(
        root=release_root,
        manifest=manifest,
        documents=MappingProxyType(documents),
        passages=passages,
        vectors=vectors,
        bm25=bm25,
    )


def _validate_documents(
    documents: Iterable[Document | StoredDocument], passages: Sequence[Passage]
) -> dict[str, StoredDocument]:
    result: dict[str, StoredDocument] = {}
    for document in documents:
        if document.docid in result:
            raise ValueError("duplicate document ID")
        text_sha = hashlib.sha256(document.text.encode()).hexdigest()
        stored_hash = getattr(document, "text_sha256", text_sha)
        if stored_hash != text_sha:
            raise ValueError("document text hash mismatch")
        result[document.docid] = StoredDocument(
            docid=document.docid,
            text=document.text,
            url=document.url,
            text_sha256=text_sha,
            title=getattr(document, "title", None),
        )
    if set(result) != {passage.docid for passage in passages}:
        raise ValueError("document and passage identities do not match")
    for passage in passages:
        document = result[passage.docid]
        if document.text[passage.start_char : passage.end_char] != passage.text:
            raise ValueError("passage text does not match document offsets")
    return dict(sorted(result.items()))


def _write_documents(path: Path, documents: Mapping[str, StoredDocument]) -> None:
    rows = [
        {
            "docid": item.docid,
            "text": item.text,
            "url": item.url,
            "text_sha256": item.text_sha256,
            "title": item.title,
        }
        for item in documents.values()
    ]
    parquet.write_table(pa.Table.from_pylist(rows), path)


def _write_passages(path: Path, passages: Sequence[Passage]) -> None:
    rows = [
        {
            "passage_id": item.passage_id,
            "docid": item.docid,
            "ordinal": item.ordinal,
            "start_char": item.start_char,
            "end_char": item.end_char,
            "text": item.text,
            "text_sha256": item.text_sha256,
        }
        for item in passages
    ]
    parquet.write_table(pa.Table.from_pylist(rows), path)


def _write_vectors(
    path: Path,
    inputs: Sequence[ShardIndexInput],
    total_passages: int,
) -> None:
    first = read_embedding_manifest(inputs[0].embedding_manifest_path)
    path.parent.mkdir()
    target = np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=np.float32,
        shape=(total_passages, first.dimension),
    )
    offset = 0
    for item in inputs:
        manifest = read_embedding_manifest(item.embedding_manifest_path)
        for batch in iter_embedding_batches(manifest):
            end = offset + len(batch)
            target[offset:end] = batch
            offset = end
    target.flush()
    if offset != total_passages:
        raise ValueError("serving vector row count mismatch")


def _read_documents(path: Path) -> dict[str, StoredDocument]:
    rows = parquet.read_table(path).to_pylist()
    documents = [
        StoredDocument(
            docid=str(row["docid"]),
            text=str(row["text"]),
            url=str(row["url"]),
            text_sha256=str(row["text_sha256"]),
            title=str(row["title"]) if row["title"] is not None else None,
        )
        for row in rows
    ]
    return {item.docid: item for item in documents}


def _read_passages(path: Path) -> tuple[Passage, ...]:
    rows = parquet.read_table(path).to_pylist()
    return tuple(
        Passage(
            passage_id=str(row["passage_id"]),
            docid=str(row["docid"]),
            ordinal=int(row["ordinal"]),
            start_char=int(row["start_char"]),
            end_char=int(row["end_char"]),
            text=str(row["text"]),
            text_sha256=str(row["text_sha256"]),
        )
        for row in rows
    )


def _embedding_spec(config: ServingConfig) -> ModelSpec:
    try:
        return load_model_registry(config.model_registry)[config.embedding_model]
    except KeyError:
        raise ValueError("serving embedding model is not in the registry") from None


def _validate_embedding_identity(spec: ModelSpec, identity: object) -> None:
    expected = {
        "model_id": spec.model_id,
        "model_revision": spec.revision,
        "tokenizer_revision": spec.tokenizer_revision or spec.revision,
        "query_instruction": spec.query_instruction,
        "query_template": spec.query_template,
        "document_prefix": spec.document_prefix,
        "pooling": spec.pooling,
        "normalize": spec.normalize,
        "max_input_tokens": spec.max_input_tokens,
        "inference_dtype": spec.inference_dtype,
        "dimension": spec.dimension,
        "model_batch_size": spec.batch_size,
    }
    if any(getattr(identity, name, None) != value for name, value in expected.items()):
        raise ValueError("serving config and embedding index identity mismatch")


def embedding_serving_config_sha256(
    value: object, *, artifact_batch_size: int
) -> str:
    identity = cast(Any, value)
    payload = {
        "batch_size": artifact_batch_size,
        "dtype": "float32",
        "inference_dtype": identity.inference_dtype,
        "model_batch_size": identity.batch_size,
        "query_instruction": identity.query_instruction,
        "query_template": identity.query_template,
        "document_prefix": identity.document_prefix,
        "pooling": identity.pooling,
        "normalize": identity.normalize,
        "max_input_tokens": identity.max_input_tokens,
        "dimension": identity.dimension,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def reranker_serving_config_sha256(value: object) -> str:
    identity = cast(Any, value)
    model_revision = getattr(identity, "model_revision", None) or getattr(
        identity, "revision", None
    )
    payload = {
        "model_id": identity.model_id,
        "model_revision": model_revision,
        "tokenizer_revision": identity.tokenizer_revision,
        "instruction": getattr(identity, "instruction", OFFICIAL_INSTRUCTION),
        "prompt": getattr(identity, "prompt", "model_card"),
        "prefix": OFFICIAL_PREFIX,
        "suffix": OFFICIAL_SUFFIX,
        "max_input_tokens": identity.max_input_tokens,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _reranker_spec(config: ServingConfig) -> RerankerSpec:
    try:
        return load_reranker_registry(config.model_registry)[config.reranker_model]
    except KeyError:
        raise ValueError("serving reranker model is not in the registry") from None


def _lexical_config(config: ServingConfig) -> RetrieverConfig:
    matches = [item for item in config.retrievers.values() if item.kind == "lexical"]
    if len(matches) != 1:
        raise ValueError("serving config must define one lexical retriever")
    return matches[0]


def _inventory_files(root: Path) -> tuple[ReleaseFile, ...]:
    return tuple(
        ReleaseFile(
            path=path.relative_to(root).as_posix(),
            size=path.stat().st_size,
            sha256=_sha256_file(path),
        )
        for path in sorted(item for item in root.rglob("*") if item.is_file())
    )


def _release_digest(manifest: ServingReleaseManifest) -> str:
    payload = msgspec.to_builtins(manifest)
    assert isinstance(payload, dict)
    payload.pop("release_sha256")
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _validate_manifest(manifest: ServingReleaseManifest) -> None:
    if (
        manifest.schema != _SCHEMA
        or manifest.release_sha256 != _release_digest(manifest)
        or manifest.total_documents <= 0
        or manifest.total_passages <= 0
        or manifest.vector_dimension <= 0
        or manifest.embedding_artifact_batch_size <= 0
        or not manifest.files
    ):
        raise ValueError("serving release manifest identity mismatch")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


__all__ = [
    "LoadedServingRelease",
    "ReleaseFile",
    "ServingReleaseManifest",
    "StoredDocument",
    "build_serving_release",
    "embedding_serving_config_sha256",
    "load_serving_release",
    "reranker_serving_config_sha256",
]
