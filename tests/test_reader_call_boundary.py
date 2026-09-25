from __future__ import annotations

import hashlib
import json

import pytest

from mast_retrieval.document_reader import (
    ExcerptGroup,
    ExcerptSelection,
    SourceExcerpt,
    resolve_excerpts,
)
from mast_retrieval.rag import CostBudget, EvidenceBundle, EvidencePassage
from mast_retrieval.thin_live import (
    StructuredCallFailure,
    _structured_call,
    _StructuredCacheRecord,
)

MODEL = "openai/gpt-5.6-luna-20260709"
PROVIDER = "OpenAI"
SOURCE_TEXT = "Ada wrote that the observatory opened in 1842."
QUESTION = "When did the observatory open?"
VALID_EXCERPT = "the observatory opened in 1842."
INVALID_EXCERPT = "the observatory opened in 1841."


class _Store:
    def __init__(self) -> None:
        self.evicted: list[str] = []
        self.writes = 0

    def evict_local(self, key: str) -> None:
        self.evicted.append(key)


class _Cache:
    namespace = "reader-boundary-test"

    def __init__(self, cached: _StructuredCacheRecord | None = None) -> None:
        self.store = _Store()
        self.cached = cached
        self.written: _StructuredCacheRecord | None = None

    def read(self, _identity: object, _type: object) -> _StructuredCacheRecord | None:
        return self.cached

    def write_deferred(self, _identity: object, record: object, _type: object) -> None:
        assert isinstance(record, _StructuredCacheRecord)
        self.store.writes += 1
        self.written = record


def _bundle() -> EvidenceBundle:
    return EvidenceBundle(
        schema="mast-evidence-bundle-v1",
        qid="en-1",
        language="en",
        question=QUESTION,
        question_sha256=hashlib.sha256(QUESTION.encode()).hexdigest(),
        retrieved_docids=("doc-1",),
        passages=(
            EvidencePassage(
                handle="P_001",
                docid="doc-1",
                passage_id="p-1",
                text=SOURCE_TEXT,
                text_sha256=hashlib.sha256(SOURCE_TEXT.encode()).hexdigest(),
                reranker_score=1.0,
            ),
        ),
    )


def _selection(*excerpt_texts: str) -> dict[str, object]:
    return {
        "groups": [
            {
                "excerpts": [
                    {"source_handle": "P_001", "text": text}
                    for text in excerpt_texts
                ]
            }
        ]
    }


def _valid_selection(payload: ExcerptSelection) -> bool:
    passages = {"P_001": SOURCE_TEXT}
    return all(
        excerpt.text.strip()
        and excerpt.source_handle in passages
        and excerpt.text in passages[excerpt.source_handle]
        for group in payload.groups
        for excerpt in group.excerpts
    )


def _provider(
    content: str,
    *,
    model: str = MODEL,
    provider: str = PROVIDER,
    cost: float = 0.0001,
) -> tuple[dict[str, object], float]:
    return (
        {
            "model": model,
            "provider": provider,
            "usage": {"cost": cost, "prompt_tokens": 10, "completion_tokens": 5},
            "choices": [{"message": {"content": content}}],
        },
        0.025,
    )


def _call(
    *,
    cache: _Cache,
    provider_call: object,
    retain_invalid_payload: bool = True,
) -> object:
    return _structured_call(
        {"messages": [{"role": "user", "content": "question and source"}]},
        cache=cache,  # type: ignore[arg-type]
        budget=CostBudget(1.0),
        response_type=ExcerptSelection,
        fallback=ExcerptSelection(groups=()),
        provider_call=provider_call,  # type: ignore[arg-type]
        cache_schema="mast-thin-document-excerpt-selector-v1",
        validate_payload=_valid_selection,
        retain_invalid_payload=retain_invalid_payload,
    )


def test_partial_selector_retains_only_for_host_resolution_and_skips_cache() -> None:
    cache = _Cache()
    provider_calls = 0

    def provider(_body: object) -> tuple[dict[str, object], float]:
        nonlocal provider_calls
        provider_calls += 1
        return _provider(json.dumps(_selection(VALID_EXCERPT, INVALID_EXCERPT)))

    result = _call(cache=cache, provider_call=provider)

    assert result.payload == ExcerptSelection(groups=())
    assert result.validation_failed is True
    assert result.provider_calls == 1
    assert result.unvalidated_payload == ExcerptSelection(
        groups=(
            ExcerptGroup(
                excerpts=(
                    SourceExcerpt("P_001", VALID_EXCERPT),
                    SourceExcerpt("P_001", INVALID_EXCERPT),
                )
            ),
        )
    )
    resolved = resolve_excerpts(_bundle(), result.unvalidated_payload)
    assert resolved.groups == (
        {"group_id": "G001", "excerpts": [{"text": VALID_EXCERPT}]},
    )
    assert resolved.rejected_count == 1
    assert [span.exact_quote for span in resolved.sources["G001"]] == [
        VALID_EXCERPT
    ]
    assert cache.store.writes == 0
    assert provider_calls == 1
    assert result.usage == {
        "cost": 0.0001,
        "prompt_tokens": 10,
        "completion_tokens": 5,
    }
    assert result.latency_seconds == pytest.approx(0.025)


def test_invalid_cached_selector_is_evicted_not_retained_then_recomputed() -> None:
    cached = _StructuredCacheRecord(
        schema="mast-thin-document-excerpt-selector-v1",
        request_sha256="a" * 64,
        model_requested=MODEL,
        model_returned=MODEL,
        provider=PROVIDER,
        usage={"cost": 0.0001},
        latency_seconds=0.01,
        content=json.dumps(_selection(INVALID_EXCERPT)),
    )
    cache = _Cache(cached)
    provider_calls = 0

    def provider(_body: object) -> tuple[dict[str, object], float]:
        nonlocal provider_calls
        provider_calls += 1
        return _provider(json.dumps(_selection(VALID_EXCERPT)))

    result = _call(cache=cache, provider_call=provider)

    assert result.payload == ExcerptSelection(
        groups=(
            ExcerptGroup(excerpts=(SourceExcerpt("P_001", VALID_EXCERPT),)),
        )
    )
    assert result.unvalidated_payload is None
    assert result.validation_failed is False
    assert result.cache_hit is False
    assert provider_calls == 1
    assert len(cache.store.evicted) == 1
    assert cache.store.writes == 1


def test_unpinned_selector_response_is_never_exposed_for_partial_recovery() -> None:
    cache = _Cache()

    def provider(_body: object) -> tuple[dict[str, object], float]:
        return _provider(
            json.dumps(_selection(VALID_EXCERPT, INVALID_EXCERPT)),
            model="untrusted/model",
            provider="Fallback",
        )

    result = _call(cache=cache, provider_call=provider)

    assert result.payload == ExcerptSelection(groups=())
    assert result.unvalidated_payload is None
    assert result.validation_failed is True
    assert cache.store.writes == 0


def test_malformed_selector_json_is_never_exposed_for_partial_recovery() -> None:
    cache = _Cache()

    result = _call(
        cache=cache,
        provider_call=lambda _body: _provider("not JSON"),
    )

    assert result.payload == ExcerptSelection(groups=())
    assert result.unvalidated_payload is None
    assert result.validation_failed is True
    assert cache.store.writes == 0


def test_cache_hits_have_no_fresh_usage_or_latency_metadata() -> None:
    cache = _Cache()
    payload_json = json.dumps(_selection(VALID_EXCERPT))

    first = _call(
        cache=cache,
        provider_call=lambda _body: _provider(payload_json),
    )
    assert first.usage == {
        "cost": 0.0001,
        "prompt_tokens": 10,
        "completion_tokens": 5,
    }
    assert first.latency_seconds == pytest.approx(0.025)
    assert cache.written is not None

    cache.cached = cache.written
    second = _call(
        cache=cache,
        provider_call=lambda _body: (_ for _ in ()).throw(
            AssertionError("cache hit called the provider")
        ),
    )

    assert second.cache_hit is True
    assert second.provider_calls == 0
    assert second.usage is None
    assert second.latency_seconds == 0.0


def test_over_reservation_charge_reports_dispatched_call_and_actual_cost() -> None:
    cache = _Cache()
    budget = CostBudget(2.0)

    with pytest.raises(StructuredCallFailure) as failure:
        _structured_call(
            {
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "brief request"}],
            },
            cache=cache,  # type: ignore[arg-type]
            budget=budget,
            response_type=ExcerptSelection,
            fallback=ExcerptSelection(groups=()),
            provider_call=lambda _body: _provider(
                json.dumps(_selection(VALID_EXCERPT)), cost=1.0
            ),
            cache_schema="mast-thin-reader-over-reservation-v1",
        )

    assert failure.value.provider_calls == 1
    assert failure.value.cost_usd == pytest.approx(1.0)
    assert budget.provider_calls == 1
    assert budget.spent_usd == pytest.approx(1.0)
