"""Validated, content-addressed artifacts for a complete passage BM25 index."""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import os
import uuid
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

import msgspec

from mast_retrieval.artifact_store import ArtifactStore
from mast_retrieval.embedding import load_validated_passages
from mast_retrieval.full_index import load_shard_index_inputs
from mast_retrieval.lexical import BM25Index
from mast_retrieval.types import Passage

SCHEMA = "mast-bm25-artifact-v1"
TOKENIZATION = "bm25s-unicode-word-casefold-v1"
INDEX_FILES = (
    "data.csc.index.npy",
    "indices.csc.index.npy",
    "indptr.csc.index.npy",
    "params.index.json",
    "vocab.index.json",
)


class BM25ArtifactMember(msgspec.Struct, frozen=True):
    """One checksummed file in a BM25 artifact."""

    path: str
    size: int
    sha256: str


class BM25ArtifactManifest(msgspec.Struct, frozen=True):
    """Identity and integrity record for a complete BM25 passage index."""

    schema: str
    artifact_id: str
    bm25s_version: str
    tokenization: str
    passage_count: int
    passage_order_sha256: str
    k1: float
    b: float
    members: tuple[BM25ArtifactMember, ...]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def passage_order_sha256(passages: Iterable[Passage]) -> str:
    """Hash ordered passage identity without storing source text."""

    digest = hashlib.sha256()
    values = tuple(passages)
    for passage in values:
        for value in (passage.passage_id, passage.docid, passage.text_sha256):
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def load_canonical_passages(index_inputs: Path) -> tuple[Passage, ...]:
    """Load all canonical passages in deterministic shard and row order."""

    passages: list[Passage] = []
    for item in load_shard_index_inputs(Path(index_inputs)):
        passages.extend(load_validated_passages(item.passage_path))
    if not passages:
        raise ValueError("canonical retrieval bundle contains no passages")
    return tuple(passages)


def _artifact_id(
    *,
    bm25s_version: str,
    passage_count: int,
    passage_hash: str,
    k1: float,
    b: float,
) -> str:
    identity = msgspec.json.encode(
        {
            "schema": SCHEMA,
            "bm25s_version": bm25s_version,
            "tokenization": TOKENIZATION,
            "passage_count": passage_count,
            "passage_order_sha256": passage_hash,
            "k1": k1,
            "b": b,
        },
        order="deterministic",
    )
    return f"mast-bm25-{hashlib.sha256(identity).hexdigest()[:20]}"


def _validate_manifest(manifest: BM25ArtifactManifest) -> None:
    expected_names = tuple(sorted(INDEX_FILES))
    names = tuple(member.path for member in manifest.members)
    if (
        manifest.schema != SCHEMA
        or not manifest.artifact_id.startswith("mast-bm25-")
        or len(manifest.artifact_id) != len("mast-bm25-") + 20
        or manifest.bm25s_version != "0.3.11"
        or manifest.tokenization != TOKENIZATION
        or manifest.passage_count <= 0
        or len(manifest.passage_order_sha256) != 64
        or not math.isfinite(manifest.k1)
        or manifest.k1 <= 0
        or not math.isfinite(manifest.b)
        or not 0 <= manifest.b <= 1
        or names != expected_names
    ):
        raise ValueError("BM25 artifact manifest domain is invalid")
    expected_id = _artifact_id(
        bm25s_version=manifest.bm25s_version,
        passage_count=manifest.passage_count,
        passage_hash=manifest.passage_order_sha256,
        k1=manifest.k1,
        b=manifest.b,
    )
    if manifest.artifact_id != expected_id:
        raise ValueError("BM25 artifact identity mismatch")
    for member in manifest.members:
        path = PurePosixPath(member.path)
        if (
            path.is_absolute()
            or len(path.parts) != 1
            or member.size <= 0
            or len(member.sha256) != 64
        ):
            raise ValueError("BM25 artifact member is invalid")


def read_bm25_manifest(path: Path) -> BM25ArtifactManifest:
    """Read and domain-validate a BM25 manifest."""

    try:
        manifest = msgspec.json.decode(
            Path(path).read_bytes(), type=BM25ArtifactManifest
        )
        _validate_manifest(manifest)
    except (OSError, msgspec.DecodeError, msgspec.ValidationError, ValueError) as exc:
        raise ValueError("BM25 artifact manifest is invalid") from exc
    return manifest


def build_bm25_artifact(
    passages: Iterable[Passage],
    output_dir: Path,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> BM25ArtifactManifest:
    """Build, checksum, and atomically publish one local BM25 artifact."""

    values = tuple(passages)
    if not values:
        raise ValueError("BM25 artifact requires passages")
    target = Path(output_dir).resolve(strict=False)
    ArtifactStore.require_ignored_git_location(target)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    version = importlib.metadata.version("bm25s")
    passage_hash = passage_order_sha256(values)
    try:
        BM25Index(values, k1=k1, b=b).save(temporary)
        members = tuple(
            BM25ArtifactMember(
                path=name,
                size=(temporary / name).stat().st_size,
                sha256=_sha256_file(temporary / name),
            )
            for name in sorted(INDEX_FILES)
        )
        manifest = BM25ArtifactManifest(
            schema=SCHEMA,
            artifact_id=_artifact_id(
                bm25s_version=version,
                passage_count=len(values),
                passage_hash=passage_hash,
                k1=k1,
                b=b,
            ),
            bm25s_version=version,
            tokenization=TOKENIZATION,
            passage_count=len(values),
            passage_order_sha256=passage_hash,
            k1=k1,
            b=b,
            members=members,
        )
        _validate_manifest(manifest)
        (temporary / "manifest.json").write_bytes(
            msgspec.json.encode(manifest, order="deterministic") + b"\n"
        )
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            import shutil

            shutil.rmtree(temporary)
    return manifest


def load_bm25_artifact(
    passages: Iterable[Passage], artifact_dir: Path, *, mmap: bool = True
) -> BM25Index:
    """Validate every artifact member, then memory-map the saved index."""

    values = tuple(passages)
    root = Path(artifact_dir).resolve(strict=True)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("BM25 artifact root is invalid")
    manifest = read_bm25_manifest(root / "manifest.json")
    if (
        manifest.passage_count != len(values)
        or manifest.passage_order_sha256 != passage_order_sha256(values)
        or manifest.bm25s_version != importlib.metadata.version("bm25s")
    ):
        raise ValueError("BM25 artifact does not match passages or runtime")
    for member in manifest.members:
        candidate = root / member.path
        if (
            not candidate.is_file()
            or candidate.is_symlink()
            or candidate.stat().st_size != member.size
            or _sha256_file(candidate) != member.sha256
        ):
            raise ValueError("BM25 artifact member integrity failure")
    index = BM25Index.load(root, values, mmap=mmap)
    if index.k1 != manifest.k1 or index.b != manifest.b:
        raise ValueError("BM25 artifact parameters do not match manifest")
    return index


__all__ = [
    "BM25ArtifactManifest",
    "build_bm25_artifact",
    "load_canonical_passages",
    "load_bm25_artifact",
    "passage_order_sha256",
    "read_bm25_manifest",
]
