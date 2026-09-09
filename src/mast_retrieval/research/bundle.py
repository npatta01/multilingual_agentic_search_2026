"""Deterministic private transport bundles for full-corpus retrieval shards."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import uuid
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import TypeVar

import msgspec

from mast_retrieval.artifact_store import (
    ArtifactStore,
    ArtifactStoreLike,
    ArtifactValidationError,
)
from mast_retrieval.chunking import passage_manifest_hash
from mast_retrieval.embedding import (
    load_validated_passages,
    read_embedding_manifest,
)
from mast_retrieval.embedding_cache import EmbeddingArtifactCache
from mast_retrieval.full_index import (
    MAST_DOCUMENTS_BY_SHARD,
    FullIndexManifest,
    ShardIndexInput,
    build_full_index_manifest,
    load_shard_index_inputs,
)

_SCHEMA = "mast-retrieval-bundle-v1"
_BUNDLE_PATTERN = re.compile(r"^mast-full-index-[0-9a-f]{20}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")
T = TypeVar("T")


class BundleMember(msgspec.Struct, frozen=True):
    """One regular file declared by a shard archive."""

    path: str
    size: int
    sha256: str


class BundleShard(msgspec.Struct, frozen=True):
    """One independently transferable retrieval shard."""

    shard: str
    archive: str
    size: int
    sha256: str
    source_sha256: str
    passage_manifest_sha256: str
    embedding_manifest_sha256: str
    cache_identity_sha256: str
    members: tuple[BundleMember, ...]


class RetrievalBundleManifest(msgspec.Struct, frozen=True):
    """Sanitized identity and checksums for a private retrieval bundle."""

    schema: str
    bundle_id: str
    index_inputs_sha256: str
    corpus_id: str
    corpus_revision: str
    embedding_model_id: str
    embedding_model_revision: str
    tokenizer_revision: str
    embedding_config_sha256: str
    code_revision: str
    shards: tuple[BundleShard, ...]


class _ReadOnlyArtifactDirectory:
    """Read cache object keys from an HF-CLI-synced local hierarchy."""

    def __init__(self, root: Path, *, namespace: str) -> None:
        if (
            not namespace
            or namespace != namespace.strip()
            or any(part in {"", ".", ".."} for part in namespace.split("/"))
        ):
            raise ValueError("cache namespace is invalid")
        ArtifactStore.require_ignored_git_location(root)
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("cache root must be a directory")
        self.namespace = namespace

    def _candidate(self, object_key: str) -> Path | None:
        key = PurePosixPath(object_key)
        if (
            key.is_absolute()
            or ".." in key.parts
            or object_key != key.as_posix()
            or not object_key.startswith(f"{self.namespace}/")
        ):
            return None
        candidate = self.root.joinpath(*key.parts)
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(self.root):
            return None
        current = candidate
        while current != self.root:
            if current.is_symlink():
                return None
            current = current.parent
        return candidate

    def read(self, object_key: str) -> bytes | None:
        candidate = self._candidate(object_key)
        if candidate is None or not candidate.is_file():
            return None
        try:
            return candidate.read_bytes()
        except OSError:
            return None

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
        del object_key, payload
        return False

    def evict_local(self, object_key: str) -> None:
        del object_key


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_revision() -> str:
    try:
        value = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "0" * 40
    return value if _REVISION_PATTERN.fullmatch(value) else "0" * 40


def _validate_member(member: BundleMember, shard: str) -> None:
    path = PurePosixPath(member.path)
    if (
        path.is_absolute()
        or ".." in path.parts
        or member.path != path.as_posix()
        or not member.path.startswith(f"shard-{shard}/")
        or member.size < 0
        or _SHA256_PATTERN.fullmatch(member.sha256) is None
    ):
        raise ValueError("retrieval bundle member is invalid")


def _validate_manifest(manifest: RetrievalBundleManifest) -> None:
    if (
        manifest.schema != _SCHEMA
        or _BUNDLE_PATTERN.fullmatch(manifest.bundle_id) is None
        or _SHA256_PATTERN.fullmatch(manifest.index_inputs_sha256) is None
        or not manifest.corpus_id
        or _REVISION_PATTERN.fullmatch(manifest.corpus_revision) is None
        or not manifest.embedding_model_id
        or _REVISION_PATTERN.fullmatch(manifest.embedding_model_revision) is None
        or _REVISION_PATTERN.fullmatch(manifest.tokenizer_revision) is None
        or _SHA256_PATTERN.fullmatch(manifest.embedding_config_sha256) is None
        or _REVISION_PATTERN.fullmatch(manifest.code_revision) is None
        or not manifest.shards
    ):
        raise ValueError("retrieval bundle manifest domain is invalid")
    shard_ids = tuple(row.shard for row in manifest.shards)
    if shard_ids != tuple(sorted(shard_ids)) or len(set(shard_ids)) != len(
        shard_ids
    ):
        raise ValueError("retrieval bundle shard layout is invalid")
    for shard in manifest.shards:
        if (
            len(shard.shard) != 4
            or not shard.shard.isdigit()
            or shard.archive != f"shard-{shard.shard}.tar"
            or shard.size <= 0
            or _SHA256_PATTERN.fullmatch(shard.sha256) is None
            or _SHA256_PATTERN.fullmatch(shard.source_sha256) is None
            or _SHA256_PATTERN.fullmatch(shard.passage_manifest_sha256) is None
            or _SHA256_PATTERN.fullmatch(shard.embedding_manifest_sha256) is None
            or _SHA256_PATTERN.fullmatch(shard.cache_identity_sha256) is None
            or not shard.members
        ):
            raise ValueError("retrieval bundle shard is invalid")
        names = tuple(member.path for member in shard.members)
        if names != tuple(sorted(names)) or len(set(names)) != len(names):
            raise ValueError("retrieval bundle member layout is invalid")
        for member in shard.members:
            _validate_member(member, shard.shard)


def read_retrieval_bundle_manifest(path: Path) -> RetrievalBundleManifest:
    """Read and domain-validate one sanitized bundle manifest."""

    try:
        manifest = msgspec.json.decode(
            Path(path).read_bytes(), type=RetrievalBundleManifest
        )
        _validate_manifest(manifest)
    except (OSError, msgspec.DecodeError, msgspec.ValidationError, ValueError) as exc:
        raise ValueError("retrieval bundle manifest is invalid") from exc
    return manifest


def _validate_passage_artifact(item: ShardIndexInput) -> Path:
    manifest_path = item.passage_path.with_suffix(".manifest.json")
    try:
        passages = load_validated_passages(item.passage_path)
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_hash = passage_manifest_hash(passages)
        if (
            not isinstance(metadata, dict)
            or metadata.get("schema") != "mast-passage-manifest-v1"
            or metadata.get("passage_count") != len(passages)
            or metadata.get("document_count")
            != len({passage.docid for passage in passages})
            or metadata.get("manifest_sha256") != actual_hash
            or item.cache_identity.passage_manifest_hash != actual_hash
        ):
            raise ValueError("passage manifest mismatch")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"shard {item.shard} passage artifact is invalid") from exc
    return manifest_path


def _materialize_embeddings(
    item: ShardIndexInput, artifact_store: ArtifactStoreLike
) -> None:
    if item.embedding_manifest_path.is_file():
        return
    restored = EmbeddingArtifactCache(
        artifact_store, item.cache_identity
    ).restore(item.embedding_manifest_path.parent)
    if restored is None or not restored.complete:
        raise ValueError(f"shard {item.shard} has no complete embedding cache hit")


def _archive_sources(
    item: ShardIndexInput, passage_manifest_path: Path
) -> tuple[tuple[str, Path], ...]:
    embedding = read_embedding_manifest(item.embedding_manifest_path)
    values = [
        (
            f"shard-{item.shard}/passages/{item.passage_path.name}",
            item.passage_path,
        ),
        (
            f"shard-{item.shard}/passages/{passage_manifest_path.name}",
            passage_manifest_path,
        ),
        (
            f"shard-{item.shard}/embeddings/{item.embedding_manifest_path.name}",
            item.embedding_manifest_path,
        ),
    ]
    values.extend(
        (
            f"shard-{item.shard}/embeddings/{batch.path}",
            item.embedding_manifest_path.parent / batch.path,
        )
        for batch in embedding.batches
    )
    result = tuple(sorted(values))
    if len({name for name, _path in result}) != len(result):
        raise ValueError(f"shard {item.shard} has duplicate bundle members")
    return result


def _write_tar_member(
    archive: tarfile.TarFile, member_name: str, source: Path
) -> BundleMember:
    size = source.stat().st_size
    info = tarfile.TarInfo(member_name)
    info.size = size
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mode = 0o600
    with source.open("rb") as handle:
        archive.addfile(info, handle)
    return BundleMember(path=member_name, size=size, sha256=_sha256_file(source))


def _write_shard_archive(
    output_dir: Path,
    item: ShardIndexInput,
    passage_manifest_path: Path,
    full_index: FullIndexManifest,
) -> BundleShard:
    filename = f"shard-{item.shard}.tar"
    target = output_dir / filename
    temporary = output_dir / f".{filename}.{uuid.uuid4().hex}.tmp"
    try:
        members: list[BundleMember] = []
        with tarfile.open(
            temporary, mode="w", format=tarfile.USTAR_FORMAT
        ) as archive:
            for name, source in _archive_sources(item, passage_manifest_path):
                members.append(_write_tar_member(archive, name, source))
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    record = next(row for row in full_index.shards if row.shard == item.shard)
    return BundleShard(
        shard=item.shard,
        archive=filename,
        size=target.stat().st_size,
        sha256=_sha256_file(target),
        source_sha256=record.source_sha256,
        passage_manifest_sha256=record.passage_manifest_sha256,
        embedding_manifest_sha256=record.embedding_manifest_sha256,
        cache_identity_sha256=record.cache_identity_sha256,
        members=tuple(members),
    )


def _write_manifest(path: Path, manifest: RetrievalBundleManifest) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        payload = msgspec.json.encode(manifest) + b"\n"
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _embedding_provenance(
    full_index: FullIndexManifest,
) -> tuple[str, str, str, str]:
    identity = full_index.shards[0].cache_identity
    return (
        identity.model_id,
        identity.model_revision,
        identity.tokenizer_revision,
        identity.embedding_config_hash(),
    )


def _validate_bundle_identity(
    manifest: RetrievalBundleManifest,
    inputs: tuple[ShardIndexInput, ...],
) -> None:
    by_shard = {item.shard: item for item in inputs}
    if tuple(by_shard) != tuple(row.shard for row in manifest.shards):
        raise ValueError("retrieval bundle index inputs do not match")
    first = inputs[0].cache_identity
    if (
        first.corpus_id != manifest.corpus_id
        or first.corpus_revision != manifest.corpus_revision
        or first.model_id != manifest.embedding_model_id
        or first.model_revision != manifest.embedding_model_revision
        or first.tokenizer_revision != manifest.tokenizer_revision
        or first.embedding_config_hash() != manifest.embedding_config_sha256
    ):
        raise ValueError("retrieval bundle index inputs do not match")
    for shard in manifest.shards:
        item = by_shard[shard.shard]
        if (
            item.source_sha256 != shard.source_sha256
            or item.cache_identity.fingerprint() != shard.cache_identity_sha256
            or item.cache_identity.passage_manifest_hash
            != shard.passage_manifest_sha256
        ):
            raise ValueError("retrieval bundle index inputs do not match")


def _read_member_hash(handle: object) -> tuple[int, str]:
    if not hasattr(handle, "read"):
        raise ValueError("archive member is unreadable")
    digest = hashlib.sha256()
    size = 0
    while True:
        block = handle.read(1024 * 1024)
        if not block:
            break
        size += len(block)
        digest.update(block)
    return size, digest.hexdigest()


def _validate_shard_archive(bundle_dir: Path, shard: BundleShard) -> None:
    archive_path = bundle_dir / shard.archive
    try:
        if (
            archive_path.stat().st_size != shard.size
            or _sha256_file(archive_path) != shard.sha256
        ):
            raise ValueError("archive checksum mismatch")
        expected = {member.path: member for member in shard.members}
        observed: set[str] = set()
        with tarfile.open(archive_path, mode="r:") as archive:
            for info in archive:
                path = PurePosixPath(info.name)
                if (
                    not info.isfile()
                    or path.is_absolute()
                    or ".." in path.parts
                    or info.name != path.as_posix()
                    or info.name in observed
                    or info.name not in expected
                ):
                    raise ValueError("unsafe archive member")
                observed.add(info.name)
                member = expected[info.name]
                if info.size != member.size:
                    raise ValueError("archive member size mismatch")
                handle = archive.extractfile(info)
                if handle is None:
                    raise ValueError("archive member is unreadable")
                with handle:
                    size, sha256 = _read_member_hash(handle)
                if size != member.size or sha256 != member.sha256:
                    raise ValueError("archive member checksum mismatch")
        if observed != set(expected):
            raise ValueError("archive member set mismatch")
    except (OSError, tarfile.TarError, ValueError) as exc:
        raise ValueError("retrieval bundle archive is invalid") from exc


def _destination_has_content(item: ShardIndexInput) -> bool:
    directories = (
        item.passage_path.parent,
        item.embedding_manifest_path.parent,
    )
    for directory in directories:
        if not directory.exists():
            continue
        if not directory.is_dir() or any(directory.iterdir()):
            return True
    return False


def _all_destinations_validate(
    inputs: tuple[ShardIndexInput, ...],
    expected_documents_by_shard: Mapping[str, int],
    manifest: RetrievalBundleManifest,
) -> bool:
    try:
        for item in inputs:
            _validate_passage_artifact(item)
        full_index = build_full_index_manifest(
            inputs, expected_documents_by_shard=expected_documents_by_shard
        )
    except (OSError, ValueError):
        return False
    return _full_index_matches_bundle(full_index, manifest)


def _full_index_matches_bundle(
    full_index: FullIndexManifest, manifest: RetrievalBundleManifest
) -> bool:
    if len(full_index.shards) != len(manifest.shards):
        return False
    return all(
        restored.shard == expected.shard
        and restored.source_sha256 == expected.source_sha256
        and restored.passage_manifest_sha256
        == expected.passage_manifest_sha256
        and restored.embedding_manifest_sha256
        == expected.embedding_manifest_sha256
        and restored.cache_identity_sha256 == expected.cache_identity_sha256
        for restored, expected in zip(
            full_index.shards, manifest.shards, strict=True
        )
    )


def _staging_inputs(
    inputs: tuple[ShardIndexInput, ...], token: str
) -> tuple[tuple[ShardIndexInput, ...], dict[Path, Path]]:
    staged: list[ShardIndexInput] = []
    destinations: dict[Path, Path] = {}
    for item in inputs:
        passage_target = item.passage_path.parent
        embedding_target = item.embedding_manifest_path.parent
        passage_stage = passage_target.parent / (
            f".{passage_target.name}.bundle-{token}"
        )
        embedding_stage = embedding_target.parent / (
            f".{embedding_target.name}.bundle-{token}"
        )
        if passage_stage in destinations or embedding_stage in destinations:
            raise ValueError("retrieval bundle destinations are not unique")
        destinations[passage_stage] = passage_target
        destinations[embedding_stage] = embedding_target
        staged.append(
            replace(
                item,
                passage_path=passage_stage / item.passage_path.name,
                embedding_manifest_path=(
                    embedding_stage / item.embedding_manifest_path.name
                ),
            )
        )
    targets = tuple(destinations.values())
    if len(set(targets)) != len(targets) or any(
        left != right
        and (left.is_relative_to(right) or right.is_relative_to(left))
        for index, left in enumerate(targets)
        for right in targets[index + 1 :]
    ):
        raise ValueError("retrieval bundle destinations are not independent")
    return tuple(staged), destinations


def _extract_shard_archive(
    bundle_dir: Path,
    shard: BundleShard,
    item: ShardIndexInput,
) -> None:
    passage_root = item.passage_path.parent
    embedding_root = item.embedding_manifest_path.parent
    roots = {
        f"shard-{shard.shard}/passages/": passage_root,
        f"shard-{shard.shard}/embeddings/": embedding_root,
    }
    expected = {member.path: member for member in shard.members}
    try:
        with tarfile.open(bundle_dir / shard.archive, mode="r:") as archive:
            for info in archive:
                member = expected[info.name]
                matches = [
                    (prefix, root)
                    for prefix, root in roots.items()
                    if info.name.startswith(prefix)
                ]
                if len(matches) != 1:
                    raise ValueError("archive member destination is invalid")
                prefix, root = matches[0]
                relative = PurePosixPath(info.name.removeprefix(prefix))
                if len(relative.parts) != 1:
                    raise ValueError("archive member destination is invalid")
                root.mkdir(parents=True, exist_ok=True)
                target = root / relative.name
                handle = archive.extractfile(info)
                if handle is None:
                    raise ValueError("archive member is unreadable")
                digest = hashlib.sha256()
                size = 0
                with handle, target.open("xb") as output:
                    while True:
                        block = handle.read(1024 * 1024)
                        if not block:
                            break
                        output.write(block)
                        digest.update(block)
                        size += len(block)
                    output.flush()
                    os.fsync(output.fileno())
                if size != member.size or digest.hexdigest() != member.sha256:
                    raise ValueError("archive member checksum mismatch")
    except (OSError, KeyError, tarfile.TarError, ValueError) as exc:
        raise ValueError("retrieval bundle archive is invalid") from exc


def _promote_staging(destinations: Mapping[Path, Path]) -> None:
    promoted: list[tuple[Path, Path, bool]] = []
    try:
        for stage, target in destinations.items():
            existed_empty = target.is_dir()
            if existed_empty:
                target.rmdir()
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage, target)
            promoted.append((stage, target, existed_empty))
    except OSError:
        for stage, target, existed_empty in reversed(promoted):
            if target.exists() and not stage.exists():
                os.replace(target, stage)
            if existed_empty:
                target.mkdir(parents=True, exist_ok=True)
        raise


def restore_retrieval_bundle(
    *,
    bundle_dir: Path,
    index_inputs_path: Path,
    expected_documents_by_shard: Mapping[str, int] = MAST_DOCUMENTS_BY_SHARD,
) -> RetrievalBundleManifest:
    """Restore a verified bundle without remote access or model loading."""

    bundle_dir = Path(bundle_dir)
    index_inputs_path = Path(index_inputs_path)
    manifest = read_retrieval_bundle_manifest(
        bundle_dir / "bundle-manifest.json"
    )
    if _sha256_file(index_inputs_path) != manifest.index_inputs_sha256:
        raise ValueError("retrieval bundle index inputs do not match")
    inputs = load_shard_index_inputs(index_inputs_path)
    _validate_bundle_identity(manifest, inputs)
    if _all_destinations_validate(
        inputs, expected_documents_by_shard, manifest
    ):
        return manifest
    if any(_destination_has_content(item) for item in inputs):
        raise ValueError(
            "existing retrieval destination is incomplete or invalid"
        )
    for shard in manifest.shards:
        _validate_shard_archive(bundle_dir, shard)

    token = uuid.uuid4().hex
    staged_inputs, destinations = _staging_inputs(inputs, token)
    try:
        by_shard = {item.shard: item for item in staged_inputs}
        for shard in manifest.shards:
            _extract_shard_archive(
                bundle_dir, shard, by_shard[shard.shard]
            )
        for item in staged_inputs:
            _validate_passage_artifact(item)
        restored_index = build_full_index_manifest(
            staged_inputs,
            expected_documents_by_shard=expected_documents_by_shard,
        )
        if not _full_index_matches_bundle(restored_index, manifest):
            raise ValueError("restored retrieval shard identity mismatch")
        _promote_staging(destinations)
        build_full_index_manifest(
            inputs, expected_documents_by_shard=expected_documents_by_shard
        )
        return manifest
    finally:
        for stage in destinations:
            if stage.exists():
                shutil.rmtree(stage)


def build_retrieval_bundle(
    *,
    index_inputs_path: Path,
    output_dir: Path,
    artifact_store: ArtifactStoreLike,
    expected_documents_by_shard: Mapping[str, int] = MAST_DOCUMENTS_BY_SHARD,
) -> RetrievalBundleManifest:
    """Build one deterministic cache-only full-index transport bundle."""

    index_inputs_path = Path(index_inputs_path)
    output_dir = Path(output_dir)
    ArtifactStore.require_ignored_git_location(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("retrieval bundle output directory must be empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        inputs = load_shard_index_inputs(index_inputs_path)
        passage_manifests: dict[str, Path] = {}
        for item in inputs:
            passage_manifests[item.shard] = _validate_passage_artifact(item)
            _materialize_embeddings(item, artifact_store)
        full_index = build_full_index_manifest(
            inputs, expected_documents_by_shard=expected_documents_by_shard
        )
        shards = tuple(
            _write_shard_archive(
                output_dir,
                item,
                passage_manifests[item.shard],
                full_index,
            )
            for item in sorted(inputs, key=lambda value: value.shard)
        )
        index_inputs_sha256 = _sha256_file(index_inputs_path)
        digest = hashlib.sha256(
            _SCHEMA.encode() + b"\0" + index_inputs_path.read_bytes()
        ).hexdigest()
        model_id, model_revision, tokenizer_revision, config_hash = (
            _embedding_provenance(full_index)
        )
        manifest = RetrievalBundleManifest(
            schema=_SCHEMA,
            bundle_id=f"mast-full-index-{digest[:20]}",
            index_inputs_sha256=index_inputs_sha256,
            corpus_id=full_index.corpus_id,
            corpus_revision=full_index.corpus_revision,
            embedding_model_id=model_id,
            embedding_model_revision=model_revision,
            tokenizer_revision=tokenizer_revision,
            embedding_config_sha256=config_hash,
            code_revision=_git_revision(),
            shards=shards,
        )
        _validate_manifest(manifest)
        _write_manifest(output_dir / "bundle-manifest.json", manifest)
        return manifest
    except Exception:
        for path in output_dir.glob(".*.tmp"):
            path.unlink(missing_ok=True)
        raise


def build_retrieval_bundle_from_cache_directory(
    *,
    index_inputs_path: Path,
    cache_root: Path,
    cache_namespace: str,
    output_dir: Path,
    expected_documents_by_shard: Mapping[str, int] = MAST_DOCUMENTS_BY_SHARD,
) -> RetrievalBundleManifest:
    """Build from a complete local mirror without constructing remote clients."""

    return build_retrieval_bundle(
        index_inputs_path=index_inputs_path,
        output_dir=output_dir,
        artifact_store=_ReadOnlyArtifactDirectory(
            Path(cache_root), namespace=cache_namespace
        ),
        expected_documents_by_shard=expected_documents_by_shard,
    )


__all__ = [
    "BundleMember",
    "BundleShard",
    "RetrievalBundleManifest",
    "build_retrieval_bundle",
    "build_retrieval_bundle_from_cache_directory",
    "read_retrieval_bundle_manifest",
    "restore_retrieval_bundle",
]
