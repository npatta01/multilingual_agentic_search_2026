"""Typed cache adapter for resumable embedding directories."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import uuid
import warnings
from pathlib import Path
from typing import Any, cast

import msgspec
import numpy as np

from mast_retrieval.artifact_store import (
    ArtifactStoreLike,
    ArtifactStoreRemoteError,
    ArtifactValidationError,
)
from mast_retrieval.embedding import (
    EmbeddingManifest,
    decode_embedding_manifest,
    iter_embedding_batches,
    read_embedding_manifest,
    validate_embedding_manifest_layout,
)

_SCHEMA = "mast-embedding-cache-v1"


class EmbeddingCacheIdentity(msgspec.Struct, frozen=True):
    """Every declared input that can change one embedding artifact."""

    corpus_id: str
    corpus_revision: str
    shard: str
    source_sha256: str
    passage_manifest_hash: str
    chunker: str
    chunker_version: str
    chunk_tokens: int
    chunk_overlap: int
    model_id: str
    model_revision: str
    tokenizer_revision: str
    query_instruction: str
    query_template: str | None
    document_prefix: str
    pooling: str
    normalize: bool
    max_input_tokens: int
    inference_dtype: str
    output_dtype: str
    dimension: int
    model_batch_size: int
    artifact_batch_size: int

    def as_dict(self) -> dict[str, Any]:
        return cast(dict[str, Any], msgspec.to_builtins(self))

    def fingerprint(self) -> str:
        return hashlib.sha256(msgspec.json.encode(self)).hexdigest()

    def embedding_config_hash(self) -> str:
        payload = {
            "batch_size": self.artifact_batch_size,
            "dtype": self.output_dtype,
            "inference_dtype": self.inference_dtype,
            "model_batch_size": self.model_batch_size,
            "query_instruction": self.query_instruction,
            "query_template": self.query_template,
            "document_prefix": self.document_prefix,
            "pooling": self.pooling,
            "normalize": self.normalize,
            "max_input_tokens": self.max_input_tokens,
            "dimension": self.dimension,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


class _Checkpoint(msgspec.Struct, frozen=True):
    schema: str
    identity_sha256: str
    manifest_json: bytes
    manifest_sha256: str
    batch_keys: tuple[str, ...]


class _Completion(msgspec.Struct, frozen=True):
    schema: str
    identity_sha256: str
    checkpoint_sha256: str


class EmbeddingArtifactCache:
    """Publish or restore one identity-addressed embedding directory."""

    def __init__(
        self, store: ArtifactStoreLike, identity: EmbeddingCacheIdentity
    ) -> None:
        self.store = store
        self.identity = identity
        namespace = str(getattr(store, "namespace", "mast-v1"))
        self.root = f"{namespace}/embeddings/{_SCHEMA}/{identity.fingerprint()}"
        self._published_batch_keys: set[str] = set()

    def _key(self, name: str) -> str:
        return f"{self.root}/{name}"

    def _validate_manifest(
        self, manifest: EmbeddingManifest, *, validate_batches: bool = True
    ) -> None:
        try:
            validate_embedding_manifest_layout(manifest)
        except ValueError as exc:
            raise ArtifactValidationError(
                "embedding manifest batch layout is invalid"
            ) from exc
        expected = self.identity
        if (
            manifest.model_id != expected.model_id
            or manifest.model_revision != expected.model_revision
            or manifest.tokenizer_revision != expected.tokenizer_revision
            or manifest.passage_manifest_hash != expected.passage_manifest_hash
            or manifest.inference_dtype != expected.inference_dtype
            or manifest.model_batch_size != expected.model_batch_size
            or manifest.config_hash != expected.embedding_config_hash()
            or manifest.dimension != expected.dimension
            or manifest.dtype != expected.output_dtype
            or manifest.batch_size != expected.artifact_batch_size
        ):
            raise ArtifactValidationError(
                "embedding manifest does not match the cache identity"
            )
        if validate_batches:
            try:
                for values in iter_embedding_batches(manifest):
                    self._validate_normalization(values)
            except (OSError, ValueError) as exc:
                raise ArtifactValidationError("embedding batches are invalid") from exc

    @staticmethod
    def _manifest_bytes(manifest: EmbeddingManifest) -> bytes:
        return (
            json.dumps(manifest.as_dict(), sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode()

    def publish(self, manifest: EmbeddingManifest) -> bool:
        """Publish verified batches, then checkpoint, then completion."""

        self._validate_manifest(manifest, validate_batches=False)
        durable = True
        batch_keys: list[str] = []
        for batch in manifest.batches:
            key = self._key(f"batches/{batch.sha256}.npy")
            batch_keys.append(key)
            if key not in self._published_batch_keys:
                payload = (manifest.path.parent / batch.path).read_bytes()
                self._validate_batch(
                    payload,
                    batch.sha256,
                    batch.shape,
                    batch.dtype,
                    self.identity.normalize,
                )
                durable = self.store.write(key, payload) and durable
                self._published_batch_keys.add(key)
        manifest_json = self._manifest_bytes(manifest)
        checkpoint = _Checkpoint(
            schema=_SCHEMA,
            identity_sha256=self.identity.fingerprint(),
            manifest_json=manifest_json,
            manifest_sha256=hashlib.sha256(manifest_json).hexdigest(),
            batch_keys=tuple(batch_keys),
        )
        checkpoint_payload = msgspec.msgpack.encode(checkpoint)
        checkpoint_sha256 = hashlib.sha256(checkpoint_payload).hexdigest()
        if manifest.complete:
            durable = self.store.write(
                self._key(f"checkpoints/{checkpoint_sha256}.mpk"),
                checkpoint_payload,
            ) and durable
            completion = _Completion(
                schema=_SCHEMA,
                identity_sha256=self.identity.fingerprint(),
                checkpoint_sha256=checkpoint_sha256,
            )
            durable = self.store.write(
                self._key("complete.mpk"), msgspec.msgpack.encode(completion)
            ) and durable
        else:
            durable = self.store.write(
                self._key("checkpoint.mpk"), checkpoint_payload
            ) and durable
        return durable

    def _decode_checkpoint(self, payload: bytes) -> _Checkpoint:
        try:
            value = msgspec.msgpack.decode(payload, type=_Checkpoint)
        except msgspec.DecodeError as exc:
            raise ArtifactValidationError("invalid embedding checkpoint") from exc
        if (
            value.schema != _SCHEMA
            or value.identity_sha256 != self.identity.fingerprint()
            or value.manifest_sha256
            != hashlib.sha256(value.manifest_json).hexdigest()
        ):
            raise ArtifactValidationError("invalid embedding checkpoint")
        try:
            manifest = decode_embedding_manifest(
                value.manifest_json, Path("embedding-manifest.json")
            )
            self._validate_manifest(manifest, validate_batches=False)
        except (ValueError, ArtifactValidationError) as exc:
            raise ArtifactValidationError("invalid embedding checkpoint") from exc
        expected_keys = tuple(
            self._key(f"batches/{batch.sha256}.npy") for batch in manifest.batches
        )
        if value.batch_keys != expected_keys:
            raise ArtifactValidationError("invalid embedding checkpoint")
        return value

    def _decode_completion(self, payload: bytes) -> _Completion:
        try:
            value = msgspec.msgpack.decode(payload, type=_Completion)
        except msgspec.DecodeError as exc:
            raise ArtifactValidationError("invalid embedding completion") from exc
        if (
            value.schema != _SCHEMA
            or value.identity_sha256 != self.identity.fingerprint()
            or len(value.checkpoint_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in value.checkpoint_sha256
            )
        ):
            raise ArtifactValidationError("invalid embedding completion")
        return value

    @staticmethod
    def _atomic_write(path: Path, payload: bytes) -> None:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(payload)
        os.replace(temporary, path)

    def restore(self, output_dir: Path) -> EmbeddingManifest | None:
        """Restore a verified complete hit or an incomplete resume checkpoint."""

        local_manifest = output_dir / "embedding-manifest.json"
        local_partial: EmbeddingManifest | None = None
        if local_manifest.is_file():
            try:
                manifest = read_embedding_manifest(local_manifest)
                self._validate_manifest(manifest)
                if manifest.complete:
                    return manifest
                local_partial = manifest
            except (OSError, ValueError, ArtifactValidationError):
                return None

        completion: _Completion | None = None
        remote_unavailable = False
        try:
            completion = self.store.read_validated(
                self._key("complete.mpk"), self._decode_completion
            )
        except ArtifactStoreRemoteError:
            remote_unavailable = True
        checkpoint: _Checkpoint | None = None
        if completion is not None:
            try:
                checkpoint = self.store.read_validated(
                    self._key(
                        f"checkpoints/{completion.checkpoint_sha256}.mpk"
                    ),
                    self._decode_checkpoint,
                )
            except ArtifactStoreRemoteError:
                remote_unavailable = True
                checkpoint = None
            checkpoint_matches = checkpoint is not None and (
                completion.checkpoint_sha256
                == hashlib.sha256(msgspec.msgpack.encode(checkpoint)).hexdigest()
            )
            if not checkpoint_matches:
                checkpoint = None
        if checkpoint is None and completion is not None:
            completion = None
            if local_partial is not None:
                self._warn_local_fallback(remote_unavailable)
                return local_partial
        if completion is None and local_partial is not None:
            self._warn_local_fallback(remote_unavailable)
            return local_partial
        if checkpoint is None:
            completion = None
            try:
                checkpoint = self.store.read_validated(
                    self._key("checkpoint.mpk"), self._decode_checkpoint
                )
            except ArtifactStoreRemoteError:
                remote_unavailable = True
                checkpoint = None
        if checkpoint is None:
            if remote_unavailable:
                raise ArtifactStoreRemoteError(
                    "remote artifact cache unavailable before embedding"
                )
            return None

        temporary = output_dir.parent / f".{output_dir.name}.restore-{uuid.uuid4().hex}"
        temporary.mkdir(parents=True)
        try:
            manifest_path = temporary / "embedding-manifest.json"
            self._atomic_write(manifest_path, checkpoint.manifest_json)
            manifest = read_embedding_manifest(manifest_path)
            if manifest.complete != (completion is not None):
                return None
            if len(checkpoint.batch_keys) != len(manifest.batches):
                return None
            for batch, key in zip(
                manifest.batches, checkpoint.batch_keys, strict=True
            ):
                def decode_batch(
                    value: bytes,
                    expected_sha256: str = batch.sha256,
                    expected_shape: tuple[int, int] = batch.shape,
                    expected_dtype: str = batch.dtype,
                    expected_normalized: bool = self.identity.normalize,
                ) -> bytes:
                    return self._validate_batch(
                        value,
                        expected_sha256,
                        expected_shape,
                        expected_dtype,
                        expected_normalized,
                    )

                try:
                    payload = self.store.read_validated(key, decode_batch)
                except ArtifactStoreRemoteError:
                    if local_partial is not None:
                        self._warn_local_fallback(True)
                        return local_partial
                    raise ArtifactStoreRemoteError(
                        "remote artifact cache unavailable during restore"
                    ) from None
                if payload is None:
                    if local_partial is not None:
                        warnings.warn(
                            "complete cache artifact is invalid; "
                            "using local checkpoint",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        return local_partial
                    return None
                self._atomic_write(temporary / batch.path, payload)
            manifest = read_embedding_manifest(manifest_path)
            self._validate_manifest(manifest)
            backup: Path | None = None
            if output_dir.exists():
                if local_partial is None:
                    if any(output_dir.iterdir()):
                        return None
                    output_dir.rmdir()
                else:
                    backup = output_dir.parent / (
                        f".{output_dir.name}.partial-{uuid.uuid4().hex}"
                    )
                    os.replace(output_dir, backup)
            try:
                os.replace(temporary, output_dir)
            except OSError:
                if backup is not None and backup.exists() and not output_dir.exists():
                    os.replace(backup, output_dir)
                raise
            restored = read_embedding_manifest(
                output_dir / "embedding-manifest.json"
            )
            if backup is not None:
                shutil.rmtree(backup)
            if remote_unavailable:
                self._warn_local_fallback(True)
            return restored
        except (OSError, ValueError, ArtifactValidationError):
            return None
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    @staticmethod
    def _warn_local_fallback(remote_unavailable: bool) -> None:
        if remote_unavailable:
            warnings.warn(
                "remote artifact read failed; "
                "a usable local checkpoint was restored",
                RuntimeWarning,
                stacklevel=3,
            )

    @staticmethod
    def _validate_batch(
        payload: bytes,
        expected_sha256: str,
        expected_shape: tuple[int, int],
        expected_dtype: str,
        expected_normalized: bool,
    ) -> bytes:
        if hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise ArtifactValidationError("embedding batch checksum mismatch")
        try:
            values = np.load(io.BytesIO(payload), allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise ArtifactValidationError(
                "embedding batch is not a valid array"
            ) from exc
        if (
            values.shape != expected_shape
            or str(values.dtype) != expected_dtype
            or not np.isfinite(values).all()
        ):
            raise ArtifactValidationError("embedding batch metadata mismatch")
        if expected_normalized:
            norms = np.linalg.norm(values.astype(np.float32), axis=1)
            if not np.allclose(norms, 1.0, rtol=0.0, atol=1e-4):
                raise ArtifactValidationError("embedding batch is not normalized")
        return payload

    def _validate_normalization(self, values: np.ndarray) -> None:
        if not self.identity.normalize:
            return
        norms = np.linalg.norm(values.astype(np.float32), axis=1)
        if not np.allclose(norms, 1.0, rtol=0.0, atol=1e-4):
            raise ArtifactValidationError("embedding batch is not normalized")


__all__ = ["EmbeddingArtifactCache", "EmbeddingCacheIdentity"]
