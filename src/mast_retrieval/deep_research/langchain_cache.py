"""LangChain cache adapter over the project ArtifactStore."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
import warnings
from pathlib import Path
from typing import Any, Protocol

from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.load import dumps, loads
from langchain_core.outputs import Generation

from mast_retrieval.artifact_store import ArtifactStore, ArtifactStoreError

_SCHEMA = "mast-deep-agent-langchain-v1"


class CacheByteStore(Protocol):
    def read(self, object_key: str) -> bytes | None: ...

    def write(self, object_key: str, payload: bytes) -> bool: ...


class LocalCacheStore:
    """Private machine-local byte store used when remote publication is disabled."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory.expanduser().resolve(strict=False)
        ArtifactStore.require_ignored_git_location(self.directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.directory, 0o700)

    def _path(self, object_key: str) -> Path:
        return self.directory / hashlib.sha256(object_key.encode()).hexdigest()

    def read(self, object_key: str) -> bytes | None:
        try:
            return self._path(object_key).read_bytes()
        except FileNotFoundError:
            return None

    def write(self, object_key: str, payload: bytes) -> bool:
        destination = self._path(object_key)
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return True


class ArtifactLangChainCache(BaseCache):
    """Cache only complete LangChain generations under content-addressed keys."""

    def __init__(
        self,
        store: CacheByteStore,
        *,
        namespace: str = "mast-2026-v1",
    ) -> None:
        self.store = store
        self.namespace = namespace

    def _key(self, prompt: str, llm_string: str) -> str:
        identity = hashlib.sha256(
            json.dumps(
                {"schema": _SCHEMA, "prompt": prompt, "llm": llm_string},
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return f"{self.namespace}/llm-responses/{_SCHEMA}/{identity}.json"

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        try:
            payload = self.store.read(self._key(prompt, llm_string))
        except ArtifactStoreError:
            warnings.warn(
                "Deep Agents cache read failed; treating it as a miss",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
        if payload is None:
            return None
        try:
            raw = json.loads(payload)
            if raw.get("schema") != _SCHEMA:
                return None
            value = loads(raw["generations"], allowed_objects="core")
            if not isinstance(value, list) or not value:
                return None
            if not all(isinstance(item, Generation) for item in value):
                return None
            return value
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None

    def update(
        self,
        prompt: str,
        llm_string: str,
        return_val: RETURN_VAL_TYPE,
    ) -> None:
        if not return_val or not all(
            isinstance(item, Generation) for item in return_val
        ):
            return
        payload = json.dumps(
            {"schema": _SCHEMA, "generations": dumps(return_val)},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        try:
            self.store.write(self._key(prompt, llm_string), payload)
        except ArtifactStoreError:
            warnings.warn(
                "Deep Agents cache write failed; continuing with the valid response",
                RuntimeWarning,
                stacklevel=2,
            )

    def clear(self, **kwargs: Any) -> None:
        del kwargs
        raise NotImplementedError("content-addressed experiment cache is immutable")


__all__ = ["ArtifactLangChainCache", "LocalCacheStore"]
