from __future__ import annotations

import io
import warnings
from pathlib import Path

import pytest

from mast_retrieval.artifact_store import (
    ArtifactStore,
    ArtifactStoreConfigurationError,
    ArtifactValidationError,
)


class FakeApi:
    def bucket_info(self, bucket_id: str) -> object:
        assert bucket_id == "owner/private-bucket"
        return type("BucketInfo", (), {"private": True})()


class PublicFakeApi:
    def bucket_info(self, bucket_id: str) -> object:
        assert bucket_id == "owner/public-bucket"
        return type("BucketInfo", (), {"private": False})()


class RemoteWriter(io.BytesIO):
    def __init__(self, remote: dict[str, bytes], key: str, error: Exception | None):
        super().__init__()
        self.remote = remote
        self.key = key
        self.error = error

    def close(self) -> None:
        if not self.closed:
            if self.error is not None:
                raise self.error
            self.remote[self.key] = self.getvalue()
        super().close()


class FakeFilesystem:
    def __init__(
        self,
        remote: dict[str, bytes],
        *,
        upload_error: Exception | None = None,
    ) -> None:
        self.remote = remote
        self.upload_error = upload_error
        self.open_calls = 0

    @staticmethod
    def key(path: str) -> str:
        return path.removeprefix("hf://buckets/")

    def info(self, path: str) -> dict[str, object]:
        key = self.key(path)
        if key not in self.remote:
            raise FileNotFoundError(key)
        return {"name": key, "size": len(self.remote[key]), "type": "file"}

    def open(self, path: str, mode: str) -> io.BytesIO:
        self.open_calls += 1
        key = self.key(path)
        if mode == "rb":
            return io.BytesIO(self.remote[key])
        return RemoteWriter(self.remote, key, self.upload_error)


def make_remote_store(
    tmp_path: Path,
    remote: dict[str, bytes],
    *,
    upload_error: Exception | None = None,
) -> tuple[ArtifactStore, FakeFilesystem]:
    filesystem = FakeFilesystem(remote, upload_error=upload_error)
    store = ArtifactStore(
        "owner/private-bucket",
        tmp_path / "cache",
        prefix="experiment",
        token="secret-token",
        api_factory=lambda **_kwargs: FakeApi(),
        filesystem_factory=lambda *_args, **_kwargs: filesystem,
    )
    return store, filesystem


def test_valid_l1_hit_does_not_construct_hugging_face_clients(tmp_path: Path) -> None:
    def unexpected_factory(*args: object, **kwargs: object) -> object:
        raise AssertionError("a valid L1 hit must not construct a remote client")

    store = ArtifactStore(
        "owner/private-bucket",
        tmp_path / "cache",
        prefix="experiment",
        api_factory=unexpected_factory,
        filesystem_factory=unexpected_factory,
    )
    store.local_candidate("embedding/object.bin").write_bytes(b"valid")

    assert store.read("embedding/object.bin") == b"valid"


def test_corrupt_l1_is_repaired_once_from_valid_l2(tmp_path: Path) -> None:
    key = "embedding/object.bin"
    remote = {f"owner/private-bucket/experiment/{key}": b"valid"}
    store, filesystem = make_remote_store(tmp_path, remote)
    store.local_candidate(key).write_bytes(b"corrupt")

    def decode(payload: bytes) -> bytes:
        if payload != b"valid":
            raise ArtifactValidationError("invalid artifact")
        return payload

    assert store.read_validated(key, decode) == b"valid"
    assert store.local_candidate(key).read_bytes() == b"valid"
    assert filesystem.open_calls == 1


def test_public_bucket_can_supply_remote_artifacts(tmp_path: Path) -> None:
    key = "embedding/object.bin"
    remote = {f"owner/public-bucket/experiment/{key}": b"public"}
    filesystem = FakeFilesystem(remote)
    store = ArtifactStore(
        "owner/public-bucket",
        tmp_path / "cache",
        prefix="experiment",
        bucket_visibility="public",
        api_factory=lambda **_kwargs: PublicFakeApi(),
        filesystem_factory=lambda *_args, **_kwargs: filesystem,
    )

    assert store.read(key) == b"public"
    assert store.local_candidate(key).read_bytes() == b"public"


def test_invalid_l2_is_a_miss_and_is_not_left_in_l1(tmp_path: Path) -> None:
    key = "embedding/object.bin"
    remote = {f"owner/private-bucket/experiment/{key}": b"corrupt"}
    store, _filesystem = make_remote_store(tmp_path, remote)

    def reject(_payload: bytes) -> bytes:
        raise ArtifactValidationError("invalid artifact")

    assert store.read_validated(key, reject) is None
    assert not store.local_candidate(key).exists()


def test_failed_remote_write_keeps_complete_l1_and_returns_false(
    tmp_path: Path,
) -> None:
    key = "embedding/object.bin"
    store, _filesystem = make_remote_store(
        tmp_path,
        {},
        upload_error=RuntimeError("Authorization: Bearer secret-token"),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert store.write(key, b"complete") is False

    assert store.local_candidate(key).read_bytes() == b"complete"
    assert len(caught) == 1
    assert "secret-token" not in str(caught[0].message)


def test_unignored_cache_directory_inside_worktree_is_rejected() -> None:
    local_dir = Path.cwd() / "unsafe-artifact-cache"

    with pytest.raises(ArtifactStoreConfigurationError, match="must be ignored"):
        ArtifactStore("owner/private-bucket", local_dir)

    assert not local_dir.exists()
