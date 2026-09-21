from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path

import msgspec
import pytest

from mast_retrieval.artifact_store import ArtifactStore, ArtifactStoreError
from mast_retrieval.llm_cache import LLMCacheIdentity, LLMResponseCache
from mast_retrieval.rag import CostBudget

RUNNER_PATH = Path(__file__).parents[1] / "scripts/run_budgeted_subresearcher_trial.py"
SPEC = importlib.util.spec_from_file_location(
    "structured_call_audit_runner", RUNNER_PATH
)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)


class _MemoryStore:
    namespace = "test-v1"

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def read_validated(self, object_key: str, decoder: object) -> object | None:
        payload = self.objects.get(object_key)
        if payload is None:
            return None
        try:
            return decoder(payload)  # type: ignore[operator]
        except Exception:
            self.objects.pop(object_key, None)
            return None

    def write(self, object_key: str, payload: bytes) -> bool:
        self.objects[object_key] = payload
        return True

    def evict_local(self, object_key: str) -> None:
        self.objects.pop(object_key, None)


class _EvictionErrorStore(_MemoryStore):
    def evict_local(self, _object_key: str) -> None:
        raise ArtifactStoreError("synthetic eviction failure")


class _PermissionErrorStore(_MemoryStore):
    def evict_local(self, _object_key: str) -> None:
        raise PermissionError("synthetic local eviction failure")


class _FakeArtifactApi:
    def bucket_info(self, _bucket_id: str) -> object:
        return type("BucketInfo", (), {"private": True})()


class _FakeArtifactFilesystem:
    def __init__(self) -> None:
        self.info_calls = 0
        self.open_calls = 0

    def info(self, _path: str) -> dict[str, object]:
        self.info_calls += 1
        raise FileNotFoundError("synthetic remote miss")

    def open(self, _path: str, mode: str) -> io.BytesIO:
        self.open_calls += 1
        assert mode == "wb"
        return io.BytesIO()


def _payload(
    *, answer: str = "Moon Award", status: str = "best_effort"
) -> dict[str, object]:
    return {
        "answer": answer,
        "evidence_status": status,
        "cited_fact_ids": [],
        "unresolved": ["Evidence remains incomplete."],
    }


def _response(
    payload: dict[str, object],
    *,
    finish_reason: str = "stop",
    native_finish_reason: str | None = "stop",
    refusal: str | None = None,
) -> dict[str, object]:
    return {
        "model": RUNNER.MODEL_ID,
        "provider": "OpenAI",
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "cost": 0.001,
        },
        "choices": [
            {
                "finish_reason": finish_reason,
                "native_finish_reason": native_finish_reason,
                "message": {
                    "content": json.dumps(payload),
                    "refusal": refusal,
                },
            }
        ],
    }


class _Provider:
    def __init__(self, responses: list[dict[str, object]]) -> None:
        self.responses = list(responses)
        self.calls = 0

    def __call__(self, _body: object) -> tuple[dict[str, object], float]:
        self.calls += 1
        return self.responses.pop(0), 0.01


class _RecordingProvider(_Provider):
    def __init__(self, responses: list[dict[str, object]]) -> None:
        super().__init__(responses)
        self.bodies: list[dict[str, object]] = []

    def __call__(self, body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        self.bodies.append(body)
        return super().__call__(body)


def _call(
    cache: LLMResponseCache,
    provider: object,
    *,
    validator: object = None,
    domain_fallback: object = None,
    schema_fallback: object = None,
) -> object:
    kwargs: dict[str, object] = {
        "response_name": "final_answer",
        "response_type": RUNNER.FinalAnswerPayload,
        "system_prompt": "System prompt.",
        "user_prompt": "User prompt.",
        "max_tokens": 1_000,
        "cache": cache,
        "provider_call": provider,
        "cost_budget": CostBudget(0.10),
    }
    if validator is not None:
        kwargs["payload_validator"] = validator
    if domain_fallback is not None:
        kwargs["domain_fallback"] = domain_fallback
    if schema_fallback is not None:
        kwargs["schema_fallback"] = schema_fallback
    return RUNNER._structured_call(**kwargs)


def _identity(*, max_tokens: int, seed: int) -> LLMCacheIdentity:
    body = RUNNER._build_structured_request(
        response_name="final_answer",
        response_type=RUNNER.FinalAnswerPayload,
        system_prompt="System prompt.",
        user_prompt="User prompt.",
        max_tokens=max_tokens,
    )
    body["seed"] = seed
    return LLMCacheIdentity(
        schema=RUNNER.CACHE_SCHEMA,
        provider="openrouter",
        base_url=RUNNER.OPENROUTER_URL,
        model=RUNNER.MODEL_ID,
        request=body,
    )


def _identity_for_body(body: dict[str, object]) -> LLMCacheIdentity:
    return LLMCacheIdentity(
        schema=RUNNER.CACHE_SCHEMA,
        provider="openrouter",
        base_url=RUNNER.OPENROUTER_URL,
        model=RUNNER.MODEL_ID,
        request=body,
    )


def _record(
    payload: dict[str, object],
    *,
    response_name: str = "final_answer",
    model_returned: str = RUNNER.MODEL_ID,
    provider: str = "OpenAI",
    finish_reason: str | None = "stop",
    native_finish_reason: str | None = "stop",
    refusal: str | None = None,
    fallback_reason: str | None = None,
) -> RUNNER.StructuredCallRecord:
    return RUNNER.StructuredCallRecord(
        response_name=response_name,
        model_requested=RUNNER.MODEL_ID,
        model_returned=model_returned,
        provider=provider,
        latency_seconds=0.01,
        usage={"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001},
        payload_json=json.dumps(payload).encode(),
        finish_reason=finish_reason,
        native_finish_reason=native_finish_reason,
        refusal=refusal,
        fallback_reason=fallback_reason,
    )


@pytest.mark.parametrize(
    "metadata",
    [
        {"finish_reason": "length", "native_finish_reason": "stop"},
        {"finish_reason": "stop", "native_finish_reason": "content_filter"},
        {"finish_reason": "stop", "native_finish_reason": "stop", "refusal": "No."},
    ],
)
def test_incomplete_or_refused_valid_json_retries_and_only_caches_success(
    metadata: dict[str, object],
) -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    provider = _Provider(
        [
            _response(_payload(answer="unsafe first result"), **metadata),
            _response(_payload(answer="Moon Award")),
        ]
    )

    result = _call(cache, provider)

    assert result.payload.answer == "Moon Award"
    assert result.provider_calls == 2
    assert result.record.fallback_reason is None
    assert len(store.objects) == 1


def test_invalid_initial_cache_record_uses_valid_retry_cache_without_provider() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    assert cache.write(
        _identity(max_tokens=1_000, seed=RUNNER.REQUEST_SEED),
        _record(_payload(answer="untrusted"), provider="Untrusted"),
        RUNNER.StructuredCallRecord,
    )
    assert cache.write(
        _identity(
            max_tokens=1_000 * RUNNER.STRUCTURED_RETRY_TOKEN_MULTIPLIER,
            seed=RUNNER.REQUEST_SEED + 1,
        ),
        _record(_payload(answer="retry cache result")),
        RUNNER.StructuredCallRecord,
    )

    provider = _Provider([])
    result = _call(cache, provider)

    assert result.payload.answer == "retry cache result"
    assert result.cache_hit is True
    assert result.provider_calls == 0
    assert provider.calls == 0
    assert len(store.objects) == 1


def test_all_invalid_cache_records_fall_through_to_bounded_provider_success() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    assert cache.write(
        _identity(max_tokens=1_000, seed=RUNNER.REQUEST_SEED),
        _record(_payload(answer="bad initial"), model_returned="wrong-model"),
        RUNNER.StructuredCallRecord,
    )
    assert cache.write(
        _identity(
            max_tokens=1_000 * RUNNER.STRUCTURED_RETRY_TOKEN_MULTIPLIER,
            seed=RUNNER.REQUEST_SEED + 1,
        ),
        _record(_payload(answer="bad retry"), native_finish_reason=" LENGTH "),
        RUNNER.StructuredCallRecord,
    )

    provider = _Provider([_response(_payload(answer="provider recovery"))])
    result = _call(cache, provider)

    assert result.payload.answer == "provider recovery"
    assert result.cache_hit is False
    assert result.provider_calls == 1
    assert provider.calls == 1


def test_invalid_cache_eviction_store_error_is_best_effort() -> None:
    store = _EvictionErrorStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    assert cache.write(
        _identity(max_tokens=1_000, seed=RUNNER.REQUEST_SEED),
        _record(_payload(answer="bad"), provider="Untrusted"),
        RUNNER.StructuredCallRecord,
    )

    provider = _Provider([_response(_payload(answer="provider recovery"))])
    result = _call(cache, provider)

    assert result.payload.answer == "provider recovery"
    assert result.provider_calls == 1
    assert provider.calls == 1


def test_invalid_cache_permission_error_is_best_effort() -> None:
    store = _PermissionErrorStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    assert cache.write(
        _identity(max_tokens=1_000, seed=RUNNER.REQUEST_SEED),
        _record(_payload(answer="bad"), provider="Untrusted"),
        RUNNER.StructuredCallRecord,
    )

    provider = _Provider([_response(_payload(answer="provider recovery"))])
    result = _call(cache, provider)

    assert result.payload.answer == "provider recovery"
    assert result.provider_calls == 1
    assert provider.calls == 1


@pytest.mark.parametrize(
    "native_finish_reason",
    [" LENGTH ", "\tContent_Filter\n", " ERROR "],
)
def test_live_whitespace_native_finish_markers_are_rejected(
    native_finish_reason: str,
) -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    provider = _Provider(
        [
            _response(
                _payload(answer="unsafe first result"),
                native_finish_reason=native_finish_reason,
            ),
            _response(_payload(answer="Moon Award")),
        ]
    )

    result = _call(cache, provider)

    assert result.payload.answer == "Moon Award"
    assert result.provider_calls == 2
    assert provider.calls == 2


def test_cached_whitespace_native_finish_marker_is_rejected() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    assert cache.write(
        _identity(max_tokens=1_000, seed=RUNNER.REQUEST_SEED),
        _record(
            _payload(answer="unsafe cached result"),
            native_finish_reason=" length ",
        ),
        RUNNER.StructuredCallRecord,
    )

    provider = _Provider([_response(_payload(answer="provider recovery"))])
    result = _call(cache, provider)

    assert result.payload.answer == "provider recovery"
    assert result.cache_hit is False
    assert result.provider_calls == 1
    assert provider.calls == 1


def test_domain_fallback_has_provenance_and_is_not_sticky() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    provider = _Provider([_response(_payload(status="supported"))] * 3)

    def reject(payload: object) -> None:
        if payload.evidence_status == "supported":  # type: ignore[union-attr]
            raise ValueError("domain rejected payload")

    fallback = RUNNER.FinalAnswerPayload(
        answer="A conservative answer",
        evidence_status="best_effort",
        cited_fact_ids=(),
        unresolved=("The provider result was domain-invalid.",),
    )

    result = _call(
        cache,
        provider,
        validator=reject,
        domain_fallback=lambda _payload: fallback,
    )

    assert result.payload == fallback
    assert result.record.fallback_reason == "domain_fallback"
    assert store.objects == {}

    def accept(_payload: object) -> None:
        return None

    replay = _call(cache, provider, validator=accept)

    assert replay.payload.answer == "Moon Award"
    assert replay.cache_hit is False
    assert replay.provider_calls == 1
    assert provider.calls == 3
    assert len(store.objects) == 1


def test_domain_repair_prompt_contains_allowlisted_reason_and_changes_identity() -> (
    None
):
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    provider = _RecordingProvider(
        [_response(_payload()), _response(_payload(answer="repaired"))]
    )
    calls = 0

    def reject_once(payload: object) -> None:
        nonlocal calls
        if calls == 0:
            calls += 1
            raise ValueError("focused query must contain 3 to 24 words")

    result = _call(cache, provider, validator=reject_once)

    assert result.payload.answer == "repaired"
    assert len(provider.bodies) == 2
    first_prompt = provider.bodies[0]["messages"][1]["content"]
    retry_prompt = provider.bodies[1]["messages"][1]["content"]
    assert isinstance(first_prompt, str) and isinstance(retry_prompt, str)
    assert "focused query must contain 3 to 24 words" not in first_prompt
    assert "focused query must contain 3 to 24 words" in retry_prompt
    assert provider.bodies[0] != provider.bodies[1]
    informed_key = _identity_for_body(provider.bodies[1]).object_key(store.namespace)
    generic_key = _identity_for_body(
        {
            **provider.bodies[1],
            "messages": provider.bodies[0]["messages"],
        }
    ).object_key(store.namespace)
    assert informed_key in store.objects
    assert generic_key not in store.objects
    assert result.record.attempt_diagnostics[0].reason_code == (
        "focused_query_word_count"
    )
    assert result.record.attempt_diagnostics[0].stage == "domain_validation"
    assert result.record.attempt_diagnostics[0].finish_reason == "stop"
    assert result.record.attempt_diagnostics[0].native_finish_reason == "stop"
    assert result.record.attempt_diagnostics[1].reason_code == "accepted"


def test_informed_repair_cache_replays_without_a_provider_call() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    provider = _RecordingProvider(
        [
            _response(_payload(status="supported")),
            _response(_payload(answer="repaired")),
        ]
    )

    def reject_supported(payload: object) -> None:
        if payload.evidence_status == "supported":  # type: ignore[union-attr]
            raise ValueError("focused query must contain 3 to 24 words")

    first = _call(cache, provider, validator=reject_supported)
    assert first.payload.answer == "repaired"
    assert provider.calls == 2

    replay_provider = _Provider([])
    replay = _call(cache, replay_provider, validator=reject_supported)

    assert replay.payload.answer == "repaired"
    assert replay.cache_hit is True
    assert replay.provider_calls == 0
    assert replay_provider.calls == 0


def test_repaired_l1_hit_does_not_consult_hugging_face_when_initial_is_absent(
    tmp_path: Path,
) -> None:
    filesystem = _FakeArtifactFilesystem()
    store = ArtifactStore(
        "owner/private-bucket",
        tmp_path / "cache",
        prefix="experiment",
        api_factory=lambda **_kwargs: _FakeArtifactApi(),
        filesystem_factory=lambda *_args, **_kwargs: filesystem,
    )
    cache = LLMResponseCache(store, namespace="test-v1")
    provider = _RecordingProvider(
        [
            _response(_payload(status="supported")),
            _response(_payload(answer="repaired")),
        ]
    )

    def reject_supported(payload: object) -> None:
        if payload.evidence_status == "supported":  # type: ignore[union-attr]
            raise ValueError("focused query must contain 3 to 24 words")

    first = _call(cache, provider, validator=reject_supported)
    assert first.payload.answer == "repaired"
    assert provider.calls == 2
    initial_key = _identity(
        max_tokens=1_000,
        seed=RUNNER.REQUEST_SEED,
    ).object_key(store.namespace)
    assert not store.local_candidate(initial_key).exists()

    filesystem.info_calls = 0
    filesystem.open_calls = 0
    replay = _call(cache, _Provider([]), validator=reject_supported)

    assert replay.payload.answer == "repaired"
    assert replay.cache_hit is True
    assert replay.provider_calls == 0
    assert filesystem.info_calls == 0
    assert filesystem.open_calls == 0


def test_domain_failure_diagnostics_are_sanitized_on_fallback() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    secret = "provider-secret-should-never-be-replayed"
    provider = _RecordingProvider(
        [
            _response(_payload(status="supported")),
            _response(_payload(status="supported")),
        ]
    )

    def reject(payload: object) -> None:
        if payload.evidence_status == "supported":  # type: ignore[union-attr]
            raise ValueError(secret)

    result = _call(
        cache,
        provider,
        validator=reject,
        domain_fallback=lambda _payload: RUNNER.FinalAnswerPayload(
            answer="Conservative answer",
            evidence_status="best_effort",
            cited_fact_ids=(),
            unresolved=("The domain result was invalid.",),
        ),
    )

    assert result.record.fallback_reason == "domain_fallback"
    assert len(result.record.attempt_diagnostics) == 2
    assert all(
        diagnostic.reason_code == "domain_validation_failed"
        for diagnostic in result.record.attempt_diagnostics
    )
    assert all(
        secret not in repr(diagnostic)
        for diagnostic in result.record.attempt_diagnostics
    )
    assert all(secret not in str(body) for body in provider.bodies)
    assert secret not in str(result.record)


def test_exhausted_domain_failure_exposes_diagnostics_on_typed_error() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    secret = "raw-invalid-provider-payload"
    provider = _Provider([_response(_payload()), _response(_payload())])

    def reject(_payload: object) -> None:
        raise ValueError(secret)

    with pytest.raises(RUNNER.ProviderResponseError) as raised:
        _call(cache, provider, validator=reject)

    error = raised.value
    assert len(error.diagnostics) == 2
    assert all(
        diagnostic.reason_code == "domain_validation_failed"
        for diagnostic in error.diagnostics
    )
    assert secret not in str(error)
    assert secret not in repr(error.diagnostics)
    assert store.objects == {}


def test_provider_exception_is_replaced_by_sanitized_transport_diagnostic() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    secret = "provider-transport-secret"

    def fail(_body: object) -> tuple[dict[str, object], float]:
        raise RuntimeError(secret)

    with pytest.raises(RUNNER.ProviderTransportError) as raised:
        _call(cache, fail)

    error = raised.value
    assert len(error.diagnostics) == 1
    assert error.diagnostics[0].stage == "provider_transport"
    assert error.diagnostics[0].reason_code == "transport_error"
    assert secret not in str(error)
    assert secret not in repr(error.diagnostics)


def test_unknown_finish_metadata_uses_fixed_diagnostic_markers() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    secret = "provider-finish-metadata-secret"
    provider = _Provider(
        [
            _response(
                _payload(answer="unsafe first result"),
                finish_reason=secret,
                native_finish_reason=secret,
            ),
            _response(_payload(answer="repaired")),
        ]
    )

    result = _call(cache, provider)

    diagnostic = result.record.attempt_diagnostics[0]
    assert diagnostic.reason_code == "incomplete_finish"
    assert diagnostic.finish_reason == "unknown"
    assert diagnostic.native_finish_reason == "unknown"
    assert secret not in repr(result.record)


def test_cached_diagnostic_metadata_is_sanitized_before_replay() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    secret = "cached-diagnostic-secret"
    record = msgspec.structs.replace(
        _record(_payload()),
        attempt_diagnostics=(
            RUNNER.StructuredCallDiagnostic(
                attempt=1,
                stage=secret,
                reason_code=secret,
                finish_reason=secret,
                native_finish_reason=secret,
            ),
        ),
    )
    assert cache.write(
        _identity(max_tokens=1_000, seed=RUNNER.REQUEST_SEED),
        record,
        RUNNER.StructuredCallRecord,
    )

    replay = _call(cache, _Provider([]))

    diagnostic = replay.record.attempt_diagnostics[0]
    assert diagnostic.stage == "unknown"
    assert diagnostic.reason_code == "unknown"
    assert diagnostic.finish_reason == "unknown"
    assert diagnostic.native_finish_reason == "unknown"
    assert secret not in repr(replay.record)


def test_schema_fallback_has_provenance_and_is_not_cached() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    invalid = {
        "finish_reason": "length",
        "native_finish_reason": "length",
    }
    provider = _Provider(
        [
            _response(_payload(answer="partial json"), **invalid),
            _response(_payload(answer="partial json"), **invalid),
            _response(_payload(answer="Moon Award")),
        ]
    )
    fallback = RUNNER.FinalAnswerPayload(
        answer="No validated structured answer was returned.",
        evidence_status="best_effort",
        cited_fact_ids=(),
        unresolved=("The provider completion was incomplete.",),
    )

    result = _call(cache, provider, schema_fallback=lambda: fallback)

    assert result.payload == fallback
    assert result.record.fallback_reason == "schema_fallback"
    assert store.objects == {}

    replay = _call(cache, provider)

    assert replay.payload.answer == "Moon Award"
    assert replay.cache_hit is False
    assert replay.provider_calls == 1
    assert len(store.objects) == 1


def test_cached_fallback_record_is_evicted_before_replay() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    body = RUNNER._build_structured_request(
        response_name="final_answer",
        response_type=RUNNER.FinalAnswerPayload,
        system_prompt="System prompt.",
        user_prompt="User prompt.",
        max_tokens=1_000,
    )
    identity = LLMCacheIdentity(
        schema=RUNNER.CACHE_SCHEMA,
        provider="openrouter",
        base_url=RUNNER.OPENROUTER_URL,
        model=RUNNER.MODEL_ID,
        request=body,
    )
    fallback = RUNNER.StructuredCallRecord(
        response_name="final_answer",
        model_requested=RUNNER.MODEL_ID,
        model_returned=RUNNER.MODEL_ID,
        provider="OpenAI",
        latency_seconds=0.01,
        usage={"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001},
        payload_json=json.dumps(_payload()).encode(),
        finish_reason="stop",
        native_finish_reason="stop",
        refusal=None,
        fallback_reason="domain_fallback",
    )
    assert cache.write(identity, fallback, RUNNER.StructuredCallRecord)

    provider = _Provider([_response(_payload(answer="fresh result"))])
    result = _call(cache, provider)

    assert result.payload.answer == "fresh result"
    assert result.cache_hit is False
    assert result.provider_calls == 1
    assert provider.calls == 1


def test_success_record_keeps_completion_provenance_and_replays_it() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    provider = _Provider([_response(_payload())])

    result = _call(cache, provider)

    assert result.record.model_requested == RUNNER.MODEL_ID
    assert result.record.model_returned == RUNNER.MODEL_ID
    assert result.record.provider == "OpenAI"
    assert result.record.finish_reason == "stop"
    assert result.record.native_finish_reason == "stop"
    assert result.record.refusal is None

    replay = _call(cache, provider)

    assert replay.cache_hit is True
    assert replay.provider_calls == 0
    assert replay.record == result.record


def test_cache_schema_version_invalidates_legacy_structured_results() -> None:
    assert RUNNER.CACHE_SCHEMA != "mast-budgeted-subresearcher-v2"

    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace=store.namespace)
    body = RUNNER._build_structured_request(
        response_name="final_answer",
        response_type=RUNNER.FinalAnswerPayload,
        system_prompt="System prompt.",
        user_prompt="User prompt.",
        max_tokens=1_000,
    )
    legacy_identity = LLMCacheIdentity(
        schema="mast-budgeted-subresearcher-v2",
        provider="openrouter",
        base_url=RUNNER.OPENROUTER_URL,
        model=RUNNER.MODEL_ID,
        request=body,
    )
    legacy_record = RUNNER.StructuredCallRecord(
        response_name="final_answer",
        model_requested=RUNNER.MODEL_ID,
        model_returned=RUNNER.MODEL_ID,
        provider="OpenAI",
        finish_reason="stop",
        native_finish_reason="stop",
        refusal=None,
        latency_seconds=0.01,
        usage={"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001},
        payload_json=json.dumps(_payload()).encode(),
        fallback_reason=None,
    )
    assert cache.write(legacy_identity, legacy_record, RUNNER.StructuredCallRecord)

    provider = _Provider([_response(_payload(answer="fresh result"))])
    result = _call(cache, provider)

    assert result.payload.answer == "fresh result"
    assert result.cache_hit is False
    assert provider.calls == 1
