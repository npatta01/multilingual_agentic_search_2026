"""Small byte store backed by a private Hugging Face Bucket."""

from __future__ import annotations

import hashlib
import os
import subprocess
import uuid
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, TypeVar

import fsspec  # type: ignore[import-untyped]
from huggingface_hub import HfApi

T = TypeVar("T")


class ArtifactStoreError(Exception):
    """Base artifact-store failure."""


class ArtifactStoreConfigurationError(ArtifactStoreError, ValueError):
    """Artifact-store configuration is invalid."""


class ArtifactStoreRemoteError(ArtifactStoreError):
    """The remote artifact store could not be used safely."""


class ArtifactValidationError(ArtifactStoreError):
    """Stored bytes failed domain validation."""


class ArtifactStoreLike(Protocol):
    """Minimal interface used by typed artifact adapters."""

    def read(self, object_key: str) -> bytes | None: ...

    def read_validated(
        self, object_key: str, decoder: Callable[[bytes], T]
    ) -> T | None: ...

    def write(self, object_key: str, payload: bytes) -> bool: ...

    def evict_local(self, object_key: str) -> None: ...


class ArtifactStore:
    """Read local simplecache objects before constructing remote clients."""

    def __init__(
        self,
        bucket_id: str,
        local_dir: str | os.PathLike[str],
        *,
        prefix: str = "",
        token: str | bool | None = None,
        namespace: str = "mast-2026-v1",
        api_factory: Callable[..., Any] | None = None,
        filesystem_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.bucket_id = self._validate_path(bucket_id, pair=True)
        self.prefix = self._validate_path(prefix) if prefix else ""
        configured_local_dir = Path(local_dir)
        if not configured_local_dir.is_absolute():
            raise ArtifactStoreConfigurationError(
                "artifact cache directory must be absolute"
            )
        self.local_dir = configured_local_dir.resolve(strict=False)
        self.require_ignored_git_location(self.local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.local_dir, 0o700)
        self.token = token
        self.namespace = self._validate_path(namespace)
        self._api_factory = api_factory or HfApi
        self._filesystem_factory = filesystem_factory or fsspec.filesystem
        self._api: Any | None = None
        self._filesystem: Any | None = None
        self._private_verified = False
        self._remote_write_disabled = False

    @classmethod
    def from_env(cls) -> ArtifactStore:
        """Build the project store from the four locked MAST settings."""

        bucket_id = os.getenv("MAST_HF_BUCKET_ID", "").strip()
        if not bucket_id:
            raise ArtifactStoreConfigurationError(
                "MAST_HF_BUCKET_ID is required for embedding work"
            )
        local_value = os.getenv("MAST_ARTIFACT_CACHE_DIR", "").strip()
        local_dir = (
            Path(local_value).expanduser()
            if local_value
            else Path.home() / ".cache" / "mast-retrieval" / "artifacts"
        )
        return cls(
            bucket_id,
            local_dir,
            prefix=os.getenv("MAST_ARTIFACT_PREFIX", "").strip(),
            namespace=os.getenv("MAST_CACHE_NAMESPACE", "mast-2026-v1").strip(),
            token=os.getenv("HF_TOKEN") or None,
        )

    @staticmethod
    def _validate_path(value: str, *, pair: bool = False) -> str:
        if not isinstance(value, str) or value != value.strip() or not value:
            raise ArtifactStoreConfigurationError("artifact path is invalid")
        parts = value.split("/")
        if (pair and len(parts) != 2) or any(
            not part or part in {".", ".."} for part in parts
        ):
            raise ArtifactStoreConfigurationError("artifact path is invalid")
        if value.startswith("/") or value.endswith("/") or any(
            char in value for char in "?#\\"
        ):
            raise ArtifactStoreConfigurationError("artifact path is invalid")
        return value

    @staticmethod
    def require_ignored_git_location(local_dir: Path) -> None:
        """Require a resolved local artifact path to be Git-ignored."""

        local_dir = Path(local_dir).resolve(strict=False)
        repository = next(
            (
                parent
                for parent in (local_dir, *local_dir.parents)
                if (parent / ".git").exists()
            ),
            None,
        )
        if repository is None:
            return
        try:
            result = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repository),
                    "check-ignore",
                    "--quiet",
                    "--no-index",
                    str(local_dir),
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            result = None
        if result is None or result.returncode != 0:
            raise ArtifactStoreConfigurationError(
                "artifact cache directory inside a Git worktree must be ignored"
            )

    def _remote_path(self, object_key: str) -> str:
        key = self._validate_path(object_key)
        path = f"{self.prefix}/{key}" if self.prefix else key
        return f"hf://buckets/{self.bucket_id}/{path}"

    def local_candidate(self, object_key: str) -> Path:
        """Return the simplecache file mapped to one remote object."""

        cache_path = self._remote_path(object_key).removeprefix("hf://")
        return self.local_dir / hashlib.sha256(cache_path.encode()).hexdigest()

    def _get_api(self) -> Any:
        if self._api is None:
            try:
                self._api = self._api_factory(token=self.token)
            except Exception:
                raise ArtifactStoreRemoteError(
                    "failed to construct the Hugging Face API client"
                ) from None
        return self._api

    def _get_filesystem(self) -> Any:
        if self._filesystem is None:
            try:
                self._filesystem = self._filesystem_factory(
                    "simplecache",
                    target_protocol="hf",
                    cache_storage=str(self.local_dir),
                    target_options={"token": self.token},
                    skip_instance_cache=True,
                )
            except Exception:
                raise ArtifactStoreRemoteError(
                    "failed to construct the Hugging Face artifact filesystem"
                ) from None
        return self._filesystem

    def _verify_private_bucket(self) -> None:
        if self._private_verified:
            return
        try:
            info = self._get_api().bucket_info(self.bucket_id)
        except Exception:
            raise ArtifactStoreRemoteError(
                "failed to inspect the configured Hugging Face bucket"
            ) from None
        if getattr(info, "private", None) is not True:
            raise ArtifactStoreRemoteError(
                "configured Hugging Face bucket is not private"
            )
        self._private_verified = True

    @staticmethod
    def _atomic_local_write(path: Path, payload: bytes) -> None:
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _read_remote(self, object_key: str) -> bytes | None:
        self._verify_private_bucket()
        filesystem = self._get_filesystem()
        remote_path = self._remote_path(object_key)
        try:
            filesystem.info(remote_path)
        except FileNotFoundError:
            self.evict_local(object_key)
            return None
        except Exception:
            raise ArtifactStoreRemoteError(
                "failed to inspect a remote artifact object"
            ) from None
        try:
            with filesystem.open(remote_path, "rb") as handle:
                payload = handle.read()
            if not isinstance(payload, bytes):
                raise TypeError("remote payload is not bytes")
            self._atomic_local_write(self.local_candidate(object_key), payload)
            return payload
        except Exception:
            self.evict_local(object_key)
            raise ArtifactStoreRemoteError(
                "failed to read a remote artifact object"
            ) from None

    def read(self, object_key: str) -> bytes | None:
        """Return local bytes before consulting the private bucket."""

        candidate = self.local_candidate(object_key)
        try:
            return candidate.read_bytes()
        except FileNotFoundError:
            return self._read_remote(object_key)

    def read_validated(
        self, object_key: str, decoder: Callable[[bytes], T]
    ) -> T | None:
        candidate = self.local_candidate(object_key)
        try:
            local_payload = candidate.read_bytes()
        except FileNotFoundError:
            local_payload = None
        if local_payload is not None:
            try:
                return decoder(local_payload)
            except ArtifactValidationError:
                self.evict_local(object_key)
        payload = self._read_remote(object_key)
        if payload is None:
            return None
        try:
            return decoder(payload)
        except ArtifactValidationError:
            self.evict_local(object_key)
            return None

    def write(self, object_key: str, payload: bytes) -> bool:
        """Write L1 first and return whether the private L2 write succeeded."""

        if not isinstance(payload, bytes):
            raise ArtifactStoreConfigurationError("artifact payload must be bytes")
        candidate = self.local_candidate(object_key)
        self._atomic_local_write(candidate, payload)
        if self._remote_write_disabled:
            return False
        try:
            self._verify_private_bucket()
            with self._get_filesystem().open(
                self._remote_path(object_key), "wb"
            ) as handle:
                handle.write(payload)
        except Exception:
            # simplecache may have replaced its candidate before an upload
            # failed. Restore the complete local bytes and keep the run usable.
            self._atomic_local_write(candidate, payload)
            self._remote_write_disabled = True
            warnings.warn(
                "remote artifact write failed; complete local bytes were retained",
                RuntimeWarning,
                stacklevel=2,
            )
            return False
        self._atomic_local_write(candidate, payload)
        return True

    def evict_local(self, object_key: str) -> None:
        self.local_candidate(object_key).unlink(missing_ok=True)


__all__ = [
    "ArtifactStore",
    "ArtifactStoreConfigurationError",
    "ArtifactStoreError",
    "ArtifactStoreLike",
    "ArtifactStoreRemoteError",
    "ArtifactValidationError",
]
