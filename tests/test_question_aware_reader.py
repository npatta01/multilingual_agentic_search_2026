from __future__ import annotations

import hashlib
import json

import msgspec
import pytest

from mast_retrieval.artifact_store import ArtifactValidationError
from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.question_aware_reader import (
    READER_MODEL,
    READER_PROVIDER,
    READER_RECORD_SCHEMA,
    ReaderOutputInvalid,
    _materialize_reader_facts,
    _ReaderFactPayload,
    _ReaderSpanPayload,
    _result_identity,
    _source_locations,
    build_reader_request,
    cache_validated_reader_result,
    generate_cached_reader,
    validate_evidence_bundle,
)
from mast_retrieval.rag import EvidenceBundle, EvidencePassage


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class MemoryStore:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def read_validated(self, key: str, decoder: object) -> object | None:
        payload = self.objects.get(key)
        if payload is None:
            return None
        try:
            return decoder(payload)  # type: ignore[operator]
        except ArtifactValidationError:
            self.objects.pop(key, None)
            return None

    def write(self, key: str, payload: bytes) -> bool:
        self.objects[key] = payload
        return True

    def evict_local(self, key: str) -> None:
        self.objects.pop(key, None)


def source_bundle() -> EvidenceBundle:
    question = "Who supplied the answer, when, and with what limitation?"
    passages = tuple(
        EvidencePassage(
            handle=f"P_{index:03d}",
            docid=f"doc-{index // 50}",
            passage_id=f"passage-{index:03d}",
            text=(
                f"Passage {index} says Ada supplied {index} kg in 1843, "
                "excluding the battery."
            ),
            text_sha256=_sha(
                f"Passage {index} says Ada supplied {index} kg in 1843, "
                "excluding the battery."
            ),
            reranker_score=1.0 - index / 1000,
        )
        for index in range(100)
    )
    return EvidenceBundle(
        schema="mast-evidence-bundle-v1",
        qid="q-1",
        language="en",
        question=question,
        question_sha256=_sha(question),
        retrieved_docids=("doc-0", "doc-1"),
        passages=passages,
    )


def provider_response(content: dict[str, object]) -> dict[str, object]:
    return {
        "model": "openai/gpt-5.6-luna",
        "provider": READER_PROVIDER,
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.01},
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": json.dumps(content)},
            }
        ],
    }


def valid_payload() -> dict[str, object]:
    location_id = _source_locations(source_bundle())[1].location_id
    return {
        "status": "ok",
        "facts": [
            {
                "text": "Ada supplied 1 kg in 1843, excluding the battery.",
                "uncertainty": "",
                "spans": [{"location_id": location_id}],
            }
        ],
        "unresolved_needs": [],
    }


def mixed_valid_invalid_payload() -> dict[str, object]:
    locations = _source_locations(source_bundle())
    return {
        "status": "ok",
        "facts": [
            {
                "text": "Ada supplied 1 kg in 1843, excluding the battery.",
                "uncertainty": "",
                "spans": [{"location_id": locations[1].location_id}],
            },
            {
                "text": "This fact has an invalid source quote.",
                "uncertainty": "",
                "spans": [{"location_id": "L_invalid_000001"}],
            },
            {
                "text": "Ada supplied 2 kg in 1843, excluding the battery.",
                "uncertainty": "",
                "spans": [{"location_id": locations[2].location_id}],
            },
        ],
        "unresolved_needs": [],
    }


def test_packet_request_contains_full_question_and_all_100_passages() -> None:
    source = source_bundle()

    request = build_reader_request(source, reading_scope="packet")
    user_content = request["messages"][1]["content"]
    schema = request["response_format"]["json_schema"]["schema"]

    assert source.question in user_content
    assert all(row.text in user_content for row in source.passages)
    assert request["model"] == "openai/gpt-5.6-luna-20260709"
    assert request["provider"]["only"] == ["OpenAI"]
    assert READER_MODEL == request["model"]
    assert READER_PROVIDER == request["provider"]["only"][0]
    assert schema["required"] == ["status", "facts", "unresolved_needs"]
    assert schema["properties"]["facts"]["items"]["properties"]["spans"][
        "items"
    ]["required"] == ["location_id"]


def test_packet_reader_selects_source_locations_without_copying_quotes() -> None:
    request = build_reader_request(source_bundle(), reading_scope="packet")
    span_schema = request["response_format"]["json_schema"]["schema"][
        "properties"
    ]["facts"]["items"]["properties"]["spans"]["items"]

    assert span_schema["required"] == ["location_id"]
    assert "exact_quote" not in span_schema["properties"]
    assert "[L" in request["messages"][1]["content"]
    assert request["max_tokens"] == 65536


def test_source_and_model_quotes_are_validated_against_exact_packet_bytes() -> None:
    source = source_bundle()
    validate_evidence_bundle(source)

    with pytest.raises(ValueError, match="question hash mismatch"):
        validate_evidence_bundle(
            msgspec.structs.replace(source, question_sha256="0" * 64)
        )

    with pytest.raises(ValueError, match="exact quote"):
        _materialize_reader_facts(
            (
                _ReaderFactPayload(
                    "Ada supplied 1 kg.",
                    (_ReaderSpanPayload("P_001", "Ada  supplied 1 kg", 0),),
                ),
            ),
            source,
        )


def test_materialized_fact_preserves_source_hash_and_offsets() -> None:
    source = source_bundle()
    quote = "Passage 1 says Ada supplied 1 kg in 1843, excluding the battery."

    facts = _materialize_reader_facts(
        (
            _ReaderFactPayload(
                "Ada supplied 1 kg in 1843, excluding the battery.",
                (_ReaderSpanPayload("P_001", quote, 0),),
            ),
        ),
        source,
    )

    span = facts[0].spans[0]
    assert span.source_text_sha256 == source.passages[1].text_sha256
    assert source.passages[1].text[span.start_char : span.end_char] == quote


def test_unique_exact_quote_ignores_one_based_occurrence_label() -> None:
    source = source_bundle()
    quote = "Passage 1 says Ada supplied 1 kg in 1843, excluding the battery."

    facts = _materialize_reader_facts(
        (
            _ReaderFactPayload(
                "Ada supplied 1 kg in 1843, excluding the battery.",
                (_ReaderSpanPayload("P_001", quote, 1),),
            ),
        ),
        source,
    )

    assert facts[0].spans[0].start_char == 0


def test_cached_generation_calls_openai_once_then_reads_validated_record() -> None:
    source = source_bundle()
    cache = LLMResponseCache(MemoryStore(), namespace="reader-v1-test")
    calls = 0

    def provider(_: object) -> tuple[dict[str, object], float]:
        nonlocal calls
        calls += 1
        return provider_response(valid_payload()), 0.1

    first = generate_cached_reader(
        source, cache=cache, provider_call=provider, reading_scope="packet"
    )

    def unexpected(_: object) -> tuple[dict[str, object], float]:
        raise AssertionError("valid reader cache hit called provider")

    second = generate_cached_reader(
        source,
        cache=cache,
        provider_call=unexpected,
        reading_scope="packet",
    )

    assert first.record.schema == READER_RECORD_SCHEMA
    assert first.provider_calls == 1
    assert not first.cache_hit
    assert second.cache_hit
    assert second.provider_calls == 0
    assert second.record == first.record
    assert calls == 1


def test_mixed_reader_facts_preserve_valid_facts_and_report_withheld_provenance(
) -> None:
    source = source_bundle()
    cache = LLMResponseCache(MemoryStore(), namespace="reader-partial-test")
    responses = iter(
        (
            provider_response(mixed_valid_invalid_payload()),
            provider_response(mixed_valid_invalid_payload()),
        )
    )

    result = generate_cached_reader(
        source,
        cache=cache,
        provider_call=lambda _: (next(responses), 0.1),
        reading_scope="packet",
    )

    assert result.record.status == "partial"
    assert result.record.facts[0].text == valid_payload()["facts"][0]["text"]
    assert result.record.facts[1].text == (
        "Ada supplied 2 kg in 1843, excluding the battery."
    )
    assert result.record.withheld_fact_count == 1
    assert len(result.record.withheld_fact_provenance) == 1
    assert "fact[2]" in result.record.withheld_fact_provenance[0]
    assert "reader source location is not in the packet" in (
        result.record.withheld_fact_provenance[0]
    )
    assert result.provider_calls == 2
    assert result.cache_hit is False


def test_partial_reader_result_is_not_replayed_as_a_complete_cache_hit() -> None:
    source = source_bundle()
    cache = LLMResponseCache(MemoryStore(), namespace="reader-partial-replay-test")
    responses = iter(
        (
            provider_response(mixed_valid_invalid_payload()),
            provider_response(mixed_valid_invalid_payload()),
            provider_response(valid_payload()),
        )
    )

    first = generate_cached_reader(
        source,
        cache=cache,
        provider_call=lambda _: (next(responses), 0.1),
        reading_scope="packet",
    )
    second = generate_cached_reader(
        source,
        cache=cache,
        provider_call=lambda _: (next(responses), 0.1),
        reading_scope="packet",
    )

    assert first.record.status == "partial"
    assert first.cache_hit is False
    assert second.record.status == "ok"
    assert second.cache_hit is False
    assert second.provider_calls == 1


def test_unsafe_reader_model_provenance_fails_closed_before_fact_salvage() -> None:
    source = source_bundle()
    cache = LLMResponseCache(MemoryStore(), namespace="reader-unsafe-provenance-test")

    def unsafe_provider(_: object) -> tuple[dict[str, object], float]:
        raw = provider_response(mixed_valid_invalid_payload())
        raw["model"] = "untrusted/model"
        return raw, 0.1

    with pytest.raises(ReaderOutputInvalid, match="unexpected provenance"):
        generate_cached_reader(
            source,
            cache=cache,
            provider_call=unsafe_provider,
            reading_scope="packet",
        )


def test_repaired_generation_replays_without_repeating_invalid_provider_call() -> None:
    source = source_bundle()
    cache = LLMResponseCache(MemoryStore(), namespace="reader-repair-replay-test")
    responses = iter(
        (
            provider_response({"status": "ok", "facts": []}),
            provider_response(valid_payload()),
        )
    )

    first = generate_cached_reader(
        source,
        cache=cache,
        provider_call=lambda _: (next(responses), 0.1),
        reading_scope="packet",
    )

    def unexpected(_: object) -> tuple[dict[str, object], float]:
        raise AssertionError("repaired reader replay called provider")

    replay = generate_cached_reader(
        source,
        cache=cache,
        provider_call=unexpected,
        reading_scope="packet",
    )

    assert first.repair_used
    assert first.provider_calls == 2
    assert replay.cache_hit
    assert replay.repair_used
    assert replay.provider_calls == 0
    assert replay.record == first.record


def test_truncated_reader_generation_repairs_with_maximum_output() -> None:
    source = source_bundle()
    cache = LLMResponseCache(MemoryStore(), namespace="reader-truncated-repair-test")
    requests: list[dict[str, object]] = []

    def provider(body: dict[str, object]) -> tuple[dict[str, object], float]:
        requests.append(body)
        if len(requests) == 1:
            raw = provider_response(valid_payload())
            raw["choices"][0]["finish_reason"] = "length"  # type: ignore[index]
            return raw, 0.1
        return provider_response(valid_payload()), 0.1

    result = generate_cached_reader(
        source,
        cache=cache,
        provider_call=provider,
        reading_scope="packet",
    )

    assert result.repair_used
    assert result.provider_calls == 2
    assert result.record.status == "ok"
    assert [request["max_tokens"] for request in requests] == [65536, 65536]


def test_legacy_repair_attempt_cache_backfills_direct_result_cache() -> None:
    source = source_bundle()
    store = MemoryStore()
    cache = LLMResponseCache(store, namespace="reader-repair-backfill-test")
    responses = iter(
        (
            provider_response({"status": "ok", "facts": []}),
            provider_response(valid_payload()),
        )
    )
    first = generate_cached_reader(
        source,
        cache=cache,
        provider_call=lambda _: (next(responses), 0.1),
        reading_scope="packet",
    )
    initial = build_reader_request(source, reading_scope="packet")
    store.evict_local(
        _result_identity(initial, READER_MODEL).object_key(cache.namespace)
    )
    calls = 0

    def invalid_initial(_: object) -> tuple[dict[str, object], float]:
        nonlocal calls
        calls += 1
        return provider_response({"status": "ok", "facts": []}), 0.1

    migrated = generate_cached_reader(
        source,
        cache=cache,
        provider_call=invalid_initial,
        reading_scope="packet",
    )
    replay = generate_cached_reader(
        source,
        cache=cache,
        provider_call=lambda _: (_ for _ in ()).throw(
            AssertionError("backfilled reader cache called provider")
        ),
        reading_scope="packet",
    )

    assert first.repair_used
    assert migrated.cache_hit is False
    assert migrated.repair_used
    assert migrated.provider_calls == 1
    assert replay.cache_hit
    assert replay.provider_calls == 0
    assert calls == 1


def test_audited_reader_record_can_be_migrated_without_provider_replay() -> None:
    source = source_bundle()
    source_cache = LLMResponseCache(MemoryStore(), namespace="reader-source-test")
    generated = generate_cached_reader(
        source,
        cache=source_cache,
        provider_call=lambda _: (provider_response(valid_payload()), 0.1),
        reading_scope="packet",
    )
    migrated_cache = LLMResponseCache(
        MemoryStore(), namespace="reader-offline-migration-test"
    )

    assert cache_validated_reader_result(
        source,
        generated.record,
        cache=migrated_cache,
        repair_used=True,
        reading_scope="packet",
    )

    replay = generate_cached_reader(
        source,
        cache=migrated_cache,
        provider_call=lambda _: (_ for _ in ()).throw(
            AssertionError("offline migrated cache called provider")
        ),
        reading_scope="packet",
    )
    assert replay.cache_hit
    assert replay.repair_used
    assert replay.record == generated.record


def test_reader_migration_rejects_record_from_different_requested_model() -> None:
    source = source_bundle()
    generated = generate_cached_reader(
        source,
        cache=LLMResponseCache(MemoryStore(), namespace="reader-model-source-test"),
        provider_call=lambda _: (provider_response(valid_payload()), 0.1),
        reading_scope="packet",
    )
    foreign = msgspec.structs.replace(
        generated.record,
        model_requested="openai/gpt-5.6-sol-20260709",
        model_returned="openai/gpt-5.6-sol-20260709",
    )

    with pytest.raises(ValueError, match="requested model"):
        cache_validated_reader_result(
            source,
            foreign,
            cache=LLMResponseCache(
                MemoryStore(), namespace="reader-model-mismatch-test"
            ),
            repair_used=True,
            reading_scope="packet",
        )
