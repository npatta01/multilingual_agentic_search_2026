from __future__ import annotations

import hashlib
import json
from typing import Any

import msgspec
import pytest

from mast_retrieval.rag import (
    GENERATION_MODEL,
    Answer,
    CostBudget,
    CostCapExceeded,
    GenerationRecord,
    InvalidProviderResponseError,
    build_evidence_bundle,
    build_generation_request,
    build_submission_record,
    generate_cached_answer,
    safe_max_request_cost_usd,
    validate_answer,
    validate_submission_record,
)
from mast_retrieval.types import Passage, ScoredPassage


class MemoryStore:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def read(self, object_key: str) -> bytes | None:
        return self.objects.get(object_key)

    def read_validated(self, object_key: str, decoder: Any) -> object | None:
        payload = self.objects.get(object_key)
        if payload is None:
            return None
        return decoder(payload)

    def write(self, object_key: str, payload: bytes) -> bool:
        self.objects[object_key] = payload
        return True

    def evict_local(self, object_key: str) -> None:
        self.objects.pop(object_key, None)


def _passage(index: int, score: float | None = None) -> ScoredPassage:
    text = f"Evidence passage {index}."
    return ScoredPassage(
        Passage(
            passage_id=f"p{index}",
            docid=f"d{index}",
            ordinal=0,
            start_char=0,
            end_char=len(text),
            text=text,
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        ),
        float(score if score is not None else 1 - index / 100),
    )


def _bundle(limit: int = 2) -> Any:
    return build_evidence_bundle(
        qid="de-1",
        language="de",
        question="Welche Person war beteiligt?",
        retrieved_docids=("d1", "d2", "d3"),
        reranked_passages=(_passage(1), _passage(2), _passage(3)),
        passage_limit=limit,
    )


def _raw(answer: str, citations: list[str]) -> dict[str, Any]:
    content = msgspec.json.encode(
        {
            "exact_answer": answer,
            "explanation": "The cited evidence directly identifies the answer.",
            "cited_handles": citations,
        }
    ).decode()
    return {
        "model": GENERATION_MODEL,
        "provider": "OpenAI",
        "choices": [{"message": {"content": content}}],
        "usage": {"cost": 0.02, "prompt_tokens": 200, "completion_tokens": 30},
    }


def _raw_text(content: str) -> dict[str, Any]:
    return {
        "model": GENERATION_MODEL,
        "provider": "OpenAI",
        "choices": [{"message": {"content": content}}],
        "usage": {"cost": 0.02, "prompt_tokens": 200, "completion_tokens": 30},
    }


def test_evidence_bundle_assigns_deterministic_opaque_handles_without_deduping() -> (
    None
):
    bundle = _bundle()

    assert [row.handle for row in bundle.passages] == ["DOC_001", "DOC_002"]
    assert [row.docid for row in bundle.passages] == ["d1", "d2"]
    assert bundle.retrieved_docids == ("d1", "d2", "d3")
    assert (
        bundle.question_sha256 == hashlib.sha256(bundle.question.encode()).hexdigest()
    )


def test_evidence_bundle_allows_up_to_one_hundred_passages() -> None:
    passages = tuple(_passage(index) for index in range(1, 101))

    bundle = build_evidence_bundle(
        qid="en-1",
        language="en",
        question="question",
        retrieved_docids=tuple(f"d{index}" for index in range(1, 101)),
        reranked_passages=passages,
        passage_limit=100,
    )

    assert len(bundle.passages) == 100
    assert bundle.passages[-1].handle == "DOC_100"


def test_evidence_bundle_rejects_tampered_passage_text() -> None:
    row = _passage(1)
    tampered = ScoredPassage(
        Passage(
            passage_id=row.passage.passage_id,
            docid=row.passage.docid,
            ordinal=row.passage.ordinal,
            start_char=row.passage.start_char,
            end_char=row.passage.end_char,
            text="tampered",
            text_sha256=row.passage.text_sha256,
        ),
        row.score,
    )

    with pytest.raises(ValueError, match="checksum"):
        build_evidence_bundle(
            qid="en-1",
            language="en",
            question="question",
            retrieved_docids=("d1",),
            reranked_passages=(tampered,),
            passage_limit=1,
        )


def test_generation_request_pins_revision_and_omits_unsupported_temperature() -> None:
    body = build_generation_request(_bundle())

    assert GENERATION_MODEL == "openai/gpt-5.6-sol-20260709"
    assert body["model"] == GENERATION_MODEL
    assert body["provider"]["order"] == ["OpenAI"]
    assert body["provider"]["require_parameters"] is True
    assert body["seed"] == 42
    assert body["max_tokens"] == 1500
    assert "temperature" not in body
    schema = body["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["cited_handles"]["items"]["enum"] == [
        "DOC_001",
        "DOC_002",
    ]
    assert "minLength" not in json.dumps(schema)
    assert "uniqueItems" not in json.dumps(schema)


def test_repair_request_names_bare_allowed_handles() -> None:
    body = build_generation_request(_bundle(), repair=True)
    system_prompt = body["messages"][0]["content"]

    assert "DOC_001, DOC_002" in system_prompt
    assert "bare handle strings" in system_prompt


def test_answer_rejects_unknown_or_duplicate_handles() -> None:
    bundle = _bundle()

    with pytest.raises(ValueError, match="unknown evidence handle"):
        validate_answer(bundle, Answer("answer", "explanation", ("DOC_999",)))
    with pytest.raises(ValueError, match="duplicate evidence handle"):
        validate_answer(
            bundle,
            Answer("answer", "explanation", ("DOC_001", "DOC_001")),
        )


def test_answer_canonicalizes_only_bracket_and_whitespace_presentation() -> None:
    bundle = _bundle()

    answer = validate_answer(
        bundle,
        Answer("answer", "explanation", (" [DOC_001] ", "DOC_002 ")),
    )

    assert answer.cited_handles == ("DOC_001", "DOC_002")
    with pytest.raises(ValueError, match="unknown evidence handle"):
        validate_answer(bundle, Answer("answer", "explanation", ("p1",)))


def test_answer_allows_uncited_abstention_but_not_uncited_substantive_answer() -> None:
    bundle = _bundle()

    assert validate_answer(
        bundle,
        Answer("Insufficient evidence", "The required fact is absent.", ()),
    ).cited_handles == ()
    with pytest.raises(ValueError, match="must cite"):
        validate_answer(bundle, Answer("Ada Lovelace", "A substantive answer.", ()))


def test_answer_enforces_local_length_and_citation_bounds() -> None:
    bundle = _bundle()

    with pytest.raises(ValueError, match="exact_answer exceeds"):
        validate_answer(bundle, Answer("a" * 301, "explanation", ("DOC_001",)))
    with pytest.raises(ValueError, match="explanation exceeds"):
        validate_answer(bundle, Answer("answer", "a" * 1201, ("DOC_001",)))


def test_valid_l1_hit_makes_zero_provider_calls() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    bundle = _bundle()
    cache = LLMResponseCache(MemoryStore(), namespace="test")
    calls: list[object] = []

    first = generate_cached_answer(
        bundle,
        cache=cache,
        provider_call=lambda body: (
            calls.append(body) or _raw("Ada", ["DOC_001"]),
            0.1,
        ),
    )
    second = generate_cached_answer(
        bundle,
        cache=cache,
        provider_call=lambda body: (_ for _ in ()).throw(
            AssertionError("provider called on cache hit")
        ),
    )

    assert first.provider_calls == 1
    assert not first.cache_hit
    assert second.cache_hit
    assert second.provider_calls == 0
    assert second.new_reported_cost_usd == 0.0
    assert second.record.answer.exact_answer == "Ada"
    assert len(calls) == 1


def test_revision_pinned_request_accepts_openrouter_stable_returned_alias() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    raw = _raw("Ada", ["DOC_001"])
    raw["model"] = "openai/gpt-5.6-sol"

    result = generate_cached_answer(
        _bundle(),
        cache=LLMResponseCache(MemoryStore(), namespace="test"),
        provider_call=lambda body: (raw, 0.1),
    )

    assert result.record.model_requested == GENERATION_MODEL
    assert result.record.model_returned == "openai/gpt-5.6-sol"


def test_explicit_luna_answer_model_is_accepted_with_separate_cache_identity() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    luna = "openai/gpt-5.6-luna-20260709"
    raw = _raw("Ada", ["DOC_001"])
    raw["model"] = luna

    result = generate_cached_answer(
        _bundle(),
        cache=LLMResponseCache(MemoryStore(), namespace="test"),
        provider_call=lambda body: (raw, 0.1),
        model=luna,
        max_tokens=64_000,
        input_price_usd_per_million=0.3,
        output_price_usd_per_million=0.5,
    )

    assert result.record.model_requested == luna
    assert result.record.model_returned == luna
    assert build_generation_request(
        _bundle(), model=luna, max_tokens=64_000
    )["max_tokens"] == 64_000


def test_explicit_luna_revision_accepts_openrouter_stable_alias() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    luna_revision = "openai/gpt-5.6-luna-20260709"
    raw = _raw("Ada", ["DOC_001"])
    raw["model"] = "openai/gpt-5.6-luna"

    result = generate_cached_answer(
        _bundle(),
        cache=LLMResponseCache(MemoryStore(), namespace="test"),
        provider_call=lambda body: (raw, 0.1),
        model=luna_revision,
        input_price_usd_per_million=0.3,
        output_price_usd_per_million=0.5,
    )

    assert result.record.model_requested == luna_revision
    assert result.record.model_returned == "openai/gpt-5.6-luna"


def test_foreign_handle_uses_at_most_one_repair() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    responses = iter(
        (
            (_raw("wrong", ["DOC_999"]), 0.1),
            (_raw("Ada", ["DOC_001"]), 0.1),
        )
    )

    result = generate_cached_answer(
        _bundle(),
        cache=LLMResponseCache(MemoryStore(), namespace="test"),
        provider_call=lambda body: next(responses),
    )

    assert result.provider_calls == 2
    assert result.repair_used
    assert result.record.answer.exact_answer == "Ada"


def test_two_foreign_handle_responses_preserve_specific_failure_reason() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    with pytest.raises(InvalidProviderResponseError) as raised:
        generate_cached_answer(
            _bundle(),
            cache=LLMResponseCache(MemoryStore(), namespace="test"),
            provider_call=lambda body: (_raw("wrong", ["DOC_999"]), 0.1),
        )

    assert raised.value.validation_reason == "unknown_citation_handle"


def test_forced_answer_salvages_two_domain_invalid_responses() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    result = generate_cached_answer(
        _bundle(),
        cache=LLMResponseCache(MemoryStore(), namespace="test"),
        provider_call=lambda body: (_raw("Ada", ["DOC_999"]), 0.1),
        allow_abstention=False,
    )

    assert result.provider_calls == 2
    assert result.repair_used
    assert result.fallback_reason == "unknown_citation_handle"
    assert result.record.answer == Answer(
        exact_answer="Ada",
        explanation="The cited evidence directly identifies the answer.",
        cited_handles=(),
    )


def test_cached_forced_answer_preserves_fallback_provenance_without_call() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    cache = LLMResponseCache(MemoryStore(), namespace="forced-replay-test")
    first = generate_cached_answer(
        _bundle(),
        cache=cache,
        provider_call=lambda body: (_raw("Ada", ["DOC_999"]), 0.1),
        allow_abstention=False,
    )

    def unexpected(_: object) -> tuple[dict[str, Any], float]:
        raise AssertionError("cached forced answer called provider")

    replay = generate_cached_answer(
        _bundle(),
        cache=cache,
        provider_call=unexpected,
        allow_abstention=False,
    )

    assert replay.cache_hit
    assert replay.provider_calls == 0
    assert replay.repair_used
    assert replay.fallback_reason == first.fallback_reason
    assert replay.record == first.record


def test_forced_fallback_uses_model_text_instead_of_inventing_passage_answer() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    result = generate_cached_answer(
        _bundle(),
        cache=LLMResponseCache(MemoryStore(), namespace="forced-text-test"),
        provider_call=lambda body: (_raw_text("Ada"), 0.1),
        allow_abstention=False,
    )

    assert result.fallback_reason == "invalid_json"
    assert result.record.answer.exact_answer == "Ada"
    assert result.record.answer.cited_handles == ()


def test_forced_fallback_does_not_turn_repeated_abstention_into_passage_text() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    cache = LLMResponseCache(MemoryStore(), namespace="forced-abstention-test")
    result = generate_cached_answer(
        _bundle(),
        cache=cache,
        provider_call=lambda body: (_raw("Insufficient evidence", []), 0.1),
        allow_abstention=False,
    )

    assert result.fallback_reason == "abstention_not_allowed"
    assert result.record.answer.exact_answer == "Insufficient evidence"
    assert result.record.answer.cited_handles == ()

    replay = generate_cached_answer(
        _bundle(),
        cache=cache,
        provider_call=lambda body: (_raw("unexpected", ["DOC_001"]), 0.1),
        allow_abstention=False,
    )
    assert replay.cache_hit
    assert replay.record.answer == result.record.answer


def test_legacy_forced_cache_entry_drops_unverified_injected_citation() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache
    from mast_retrieval.rag import _identity

    bundle = _bundle()
    cache = LLMResponseCache(MemoryStore(), namespace="legacy-forced-cache-test")
    record = GenerationRecord(
        model_requested=GENERATION_MODEL,
        model_returned=GENERATION_MODEL,
        provider="OpenAI",
        latency_seconds=0.1,
        usage={"cost": 0.02, "forced_fallback_reason": "unknown_citation_handle"},
        answer=Answer(
            exact_answer="Ada",
            explanation="Legacy forced fallback.",
            cited_handles=("DOC_001",),
        ),
    )
    repair_request = build_generation_request(
        bundle, repair=True, allow_abstention=False
    )
    cache.write(_identity(repair_request, GENERATION_MODEL), record, GenerationRecord)

    result = generate_cached_answer(
        bundle,
        cache=cache,
        provider_call=lambda body: (_raw("unexpected", ["DOC_001"]), 0.1),
        allow_abstention=False,
    )

    assert result.cache_hit
    assert result.fallback_reason == "unknown_citation_handle"
    assert result.record.answer.cited_handles == ()


def test_shared_budget_refuses_repair_before_it_can_exceed_cap() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    bundle = _bundle()
    reservation = safe_max_request_cost_usd(build_generation_request(bundle))
    budget = CostBudget(reservation * 1.5)
    calls = 0

    def invalid_provider(body: object) -> tuple[dict[str, Any], float]:
        nonlocal calls
        calls += 1
        raw = _raw("wrong", ["DOC_999"])
        raw["usage"]["cost"] = reservation * 0.75
        return raw, 0.1

    with pytest.raises(CostCapExceeded, match="refusing call"):
        generate_cached_answer(
            bundle,
            cache=LLMResponseCache(MemoryStore(), namespace="test"),
            provider_call=invalid_provider,
            budget=budget,
        )

    assert calls == 1
    assert budget.spent_usd == pytest.approx(reservation * 0.75)


def test_invalid_usage_is_not_retried_and_consumes_conservative_reservation() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    bundle = _bundle()
    reservation = safe_max_request_cost_usd(build_generation_request(bundle))
    budget = CostBudget(1.0)
    raw = _raw("Ada", ["DOC_001"])
    raw["usage"]["cost"] = float("inf")
    calls = 0

    def invalid_provider(body: object) -> tuple[dict[str, Any], float]:
        nonlocal calls
        calls += 1
        return raw, 0.1

    with pytest.raises(InvalidProviderResponseError, match="invalid usage"):
        generate_cached_answer(
            bundle,
            cache=LLMResponseCache(MemoryStore(), namespace="test"),
            provider_call=invalid_provider,
            budget=budget,
        )

    assert calls == 1
    assert budget.spent_usd == pytest.approx(reservation)


def test_remote_cache_failure_retains_valid_local_answer() -> None:
    from mast_retrieval.artifact_store import ArtifactStoreRemoteError

    class OfflineCache:
        def read(self, identity: object, response_type: object) -> object | None:
            raise ArtifactStoreRemoteError("private diagnostic")

        def write(
            self, identity: object, response: object, response_type: object
        ) -> bool:
            return False

    with pytest.warns(RuntimeWarning, match="cache"):
        result = generate_cached_answer(
            _bundle(),
            cache=OfflineCache(),  # type: ignore[arg-type]
            provider_call=lambda body: (_raw("Ada", ["DOC_001"]), 0.1),
            budget=CostBudget(1.0),
        )

    assert result.record.answer.exact_answer == "Ada"
    assert result.provider_calls == 1
    assert result.l2_published is False


def test_submission_record_maps_handles_to_real_docids_and_validates() -> None:
    bundle = _bundle()
    record = GenerationRecord(
        model_requested=GENERATION_MODEL,
        model_returned=GENERATION_MODEL,
        provider="OpenAI",
        latency_seconds=0.2,
        usage={"cost": 0.02},
        answer=Answer("Ada", "The first passage identifies Ada.", ("DOC_001",)),
    )

    output = build_submission_record(
        bundle,
        record,
        retriever="Qwen/Qwen3-Embedding-8B + Qwen/Qwen3-Reranker-0.6B",
    )

    validate_submission_record(output)
    assert output["query_id"] == "de-1"
    assert output["tool_call_counts"] == {"search": 1}
    assert output["retrieved_docids"] == [["d1", "d2", "d3"]]
    assert output["result"][-1]["output"].endswith("Exact Answer: Ada")
    assert "d1" in output["result"][-1]["arguments"]


def test_submission_validator_rejects_search_count_mismatch() -> None:
    output = build_submission_record(
        _bundle(),
        GenerationRecord(
            model_requested=GENERATION_MODEL,
            model_returned=GENERATION_MODEL,
            provider="OpenAI",
            latency_seconds=0.2,
            usage={"cost": 0.02},
            answer=Answer("Ada", "Explanation", ("DOC_001",)),
        ),
        retriever="retriever",
    )
    output["tool_call_counts"]["search"] = 2

    with pytest.raises(ValueError, match="search count"):
        validate_submission_record(output)


def test_forced_answer_request_forbids_abstention() -> None:
    request = build_generation_request(_bundle(), allow_abstention=False)

    system = request["messages"][0]["content"]
    assert 'use "Insufficient evidence"' not in system
    assert "best-supported exact answer" in system


def test_forced_answer_rejects_abstention_and_uses_repair() -> None:
    from mast_retrieval.llm_cache import LLMResponseCache

    responses = iter(
        (
            _raw("Insufficient evidence", []),
            _raw("Ada", ["DOC_001"]),
        )
    )

    result = generate_cached_answer(
        _bundle(),
        cache=LLMResponseCache(MemoryStore(), namespace="test"),
        provider_call=lambda body: (next(responses), 0.1),
        budget=CostBudget(1.0),
        allow_abstention=False,
    )

    assert result.record.answer.exact_answer == "Ada"
    assert result.repair_used is True
    assert result.provider_calls == 2
