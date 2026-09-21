"""Typed cache-aside envelopes for complete non-streaming LLM responses."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

import msgspec

from mast_retrieval.artifact_store import ArtifactStoreLike, ArtifactValidationError

T = TypeVar("T")
_PATH_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SECRET_KEYS = {
    "api_key",
    "authorization",
    "authorization_header",
    "bearer",
    "bearer_token",
    "hf_token",
    "token",
}


def _canonical_json(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("LLM cache request must be canonical JSON") from exc


def _reject_secrets(value: object) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).strip().casefold().replace("-", "_")
            if normalized in _SECRET_KEYS:
                raise ValueError("LLM cache identity must not contain credentials")
            _reject_secrets(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_secrets(item)


@dataclass(frozen=True, slots=True)
class LLMCacheIdentity:
    """Every result-affecting input for one non-streaming LLM request."""

    schema: str
    provider: str
    base_url: str
    model: str
    request: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not _PATH_PART.fullmatch(self.schema):
            raise ValueError("LLM cache schema must be a safe path segment")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (self.provider, self.base_url, self.model)
        ):
            raise ValueError("LLM cache identity strings must be non-empty")
        _reject_secrets(self.request)
        _canonical_json(self.request)

    def fingerprint(self) -> str:
        payload = {
            "schema": self.schema,
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "request": self.request,
        }
        return hashlib.sha256(_canonical_json(payload)).hexdigest()

    def object_key(self, namespace: str) -> str:
        if not _PATH_PART.fullmatch(namespace):
            raise ValueError("LLM cache namespace must be a safe path segment")
        return f"{namespace}/llm-responses/{self.schema}/{self.fingerprint()}.mpk"


class _Envelope(msgspec.Struct, frozen=True):
    schema: str
    identity_sha256: str
    payload_sha256: str
    payload_json: bytes


class LLMResponseCache:
    """Store only typed, complete responses under content-addressed keys."""

    def __init__(self, store: ArtifactStoreLike, *, namespace: str) -> None:
        if not _PATH_PART.fullmatch(namespace):
            raise ValueError("LLM cache namespace must be a safe path segment")
        self.store = store
        self.namespace = namespace

    @staticmethod
    def _decode(
        payload: bytes, identity: LLMCacheIdentity, response_type: type[T]
    ) -> T:
        try:
            envelope = msgspec.msgpack.decode(payload, type=_Envelope)
            if (
                envelope.schema != identity.schema
                or envelope.identity_sha256 != identity.fingerprint()
                or envelope.payload_sha256
                != hashlib.sha256(envelope.payload_json).hexdigest()
            ):
                raise ValueError("LLM response cache provenance mismatch")
            return msgspec.json.decode(envelope.payload_json, type=response_type)
        except (msgspec.DecodeError, msgspec.ValidationError, ValueError, TypeError):
            raise ArtifactValidationError(
                "LLM response cache object failed validation"
            ) from None

    def read(self, identity: LLMCacheIdentity, response_type: type[T]) -> T | None:
        """Return one fully validated response or a cache miss."""

        return self.store.read_validated(
            identity.object_key(self.namespace),
            lambda payload: self._decode(payload, identity, response_type),
        )

    def read_local(
        self, identity: LLMCacheIdentity, response_type: type[T]
    ) -> T | None:
        """Return a validated L1 response without consulting the remote store."""

        reader = getattr(self.store, "read_local_validated", None)
        if not callable(reader):
            return None
        return reader(
            identity.object_key(self.namespace),
            lambda payload: self._decode(payload, identity, response_type),
        )

    def write(
        self, identity: LLMCacheIdentity, response: T, response_type: type[T]
    ) -> bool:
        """Validate locally, then write one complete typed response."""

        payload = self._encode(identity, response, response_type)
        return self.store.write(identity.object_key(self.namespace), payload)

    @staticmethod
    def _encode(
        identity: LLMCacheIdentity, response: T, response_type: type[T]
    ) -> bytes:
        try:
            response_json = msgspec.json.encode(response)
            msgspec.json.decode(response_json, type=response_type)
        except (msgspec.DecodeError, msgspec.ValidationError, TypeError, ValueError):
            raise ArtifactValidationError("LLM response is not schema-valid") from None
        envelope = _Envelope(
            schema=identity.schema,
            identity_sha256=identity.fingerprint(),
            payload_sha256=hashlib.sha256(response_json).hexdigest(),
            payload_json=response_json,
        )
        return msgspec.msgpack.encode(envelope)

    def write_deferred(
        self, identity: LLMCacheIdentity, response: T, response_type: type[T]
    ) -> None:
        """Write a validated typed response to L1 and publish L2 off-path."""

        payload = self._encode(identity, response, response_type)
        writer = getattr(self.store, "write_deferred", None)
        if callable(writer):
            writer(identity.object_key(self.namespace), payload)
            return
        self.store.write(identity.object_key(self.namespace), payload)


__all__ = ["LLMCacheIdentity", "LLMResponseCache"]
