from __future__ import annotations

import msgspec

from mast_retrieval.artifact_store import ArtifactValidationError
from mast_retrieval.llm_cache import LLMCacheIdentity, LLMResponseCache


class MemoryStore:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.reads: list[str] = []
        self.writes: list[str] = []

    def read(self, object_key: str) -> bytes | None:
        self.reads.append(object_key)
        return self.objects.get(object_key)

    def read_validated(self, object_key: str, decoder: object) -> object | None:
        self.reads.append(object_key)
        payload = self.objects.get(object_key)
        if payload is None:
            return None
        try:
            return decoder(payload)  # type: ignore[operator]
        except ArtifactValidationError:
            self.objects.pop(object_key, None)
            return None

    def write(self, object_key: str, payload: bytes) -> bool:
        self.writes.append(object_key)
        self.objects[object_key] = payload
        return True

    def evict_local(self, object_key: str) -> None:
        self.objects.pop(object_key, None)


class Plan(msgspec.Struct, frozen=True):
    searches: tuple[str, ...]


def _identity(body: dict[str, object]) -> LLMCacheIdentity:
    return LLMCacheIdentity(
        schema="planner-v1",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1/chat/completions",
        model="provider/model",
        request=body,
    )


def test_identity_is_canonical_and_does_not_accept_transport_secrets() -> None:
    first = _identity({"model": "provider/model", "seed": 42})
    second = _identity({"seed": 42, "model": "provider/model"})

    assert first.fingerprint() == second.fingerprint()
    assert "secret" not in first.object_key("mast-v1")


def test_validated_response_round_trips_through_one_typed_object() -> None:
    store = MemoryStore()
    cache = LLMResponseCache(store, namespace="mast-v1")
    identity = _identity({"model": "provider/model", "seed": 42})

    assert cache.read(identity, Plan) is None
    assert cache.write(identity, Plan(("one search",)), Plan)

    assert cache.read(identity, Plan) == Plan(("one search",))
    assert len(store.writes) == 1
    assert store.reads[-1] == identity.object_key("mast-v1")


def test_checksum_mismatch_is_an_invalid_cache_miss() -> None:
    store = MemoryStore()
    cache = LLMResponseCache(store, namespace="mast-v1")
    identity = _identity({"model": "provider/model"})
    cache.write(identity, Plan(("valid",)), Plan)
    key = identity.object_key("mast-v1")
    envelope = bytearray(store.objects[key])
    envelope[-1] ^= 1
    store.objects[key] = bytes(envelope)

    assert cache.read(identity, Plan) is None
    assert key not in store.objects


def test_provenance_mismatch_is_rejected() -> None:
    store = MemoryStore()
    cache = LLMResponseCache(store, namespace="mast-v1")
    first = _identity({"model": "provider/model", "seed": 1})
    second = _identity({"model": "provider/model", "seed": 2})
    cache.write(first, Plan(("valid",)), Plan)
    store.objects[second.object_key("mast-v1")] = store.objects[
        first.object_key("mast-v1")
    ]

    assert cache.read(second, Plan) is None


def test_deferred_write_serializes_typed_envelope() -> None:
    class DeferredStore:
        def __init__(self) -> None:
            self.item: tuple[str, bytes] | None = None

        def write_deferred(self, key: str, payload: bytes) -> None:
            self.item = (key, payload)

        def read_validated(self, _key: str, _decoder: object) -> None:
            return None

        def evict_local(self, _key: str) -> None:
            return None

    store = DeferredStore()
    cache = LLMResponseCache(store, namespace="test")  # type: ignore[arg-type]
    identity = _identity({"messages": []})

    cache.write_deferred(identity, Plan(("one",)), Plan)

    assert store.item is not None
    key, payload = store.item
    assert key == identity.object_key("test")
    assert LLMResponseCache._decode(payload, identity, Plan) == Plan(("one",))
