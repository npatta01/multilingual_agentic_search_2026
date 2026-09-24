from __future__ import annotations

import hashlib
import json
import re

import msgspec
import pytest

from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.question_aware_reader import (
    assemble_reader_bundle,
    build_reader_request,
    generate_cached_reader,
)
from mast_retrieval.rag import EvidenceBundle, EvidencePassage


class MemoryStore:
    """Small in-memory cache double for offline reader contract tests."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def read_validated(self, key: str, decoder: object) -> object | None:
        payload = self.objects.get(key)
        if payload is None:
            return None
        return decoder(payload)  # type: ignore[operator]

    def write(self, key: str, payload: bytes) -> bool:
        self.objects[key] = payload
        return True

    def evict_local(self, key: str) -> None:
        self.objects.pop(key, None)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _location_ids(request: dict[str, object]) -> tuple[str, ...]:
    prompt = request["messages"][1]["content"]  # type: ignore[index]
    matches = re.findall(r"\bL[0-9a-f]+_\d{6}\b", prompt)
    return tuple(dict.fromkeys(matches))


def source_bundle() -> EvidenceBundle:
    first = "Aster founded the laboratory in 1843."
    second = "The laboratory closed in 1851 after the grant ended."
    question = "When did Aster found and close the laboratory, and why?"
    return EvidenceBundle(
        schema="mast-evidence-bundle-v1",
        qid="reader-location-contract",
        language="en",
        question=question,
        question_sha256=_sha256(question),
        retrieved_docids=("doc-aster",),
        passages=(
            EvidencePassage(
                handle="P_001",
                docid="doc-aster",
                passage_id="aster-sentence-1",
                text=first,
                text_sha256=_sha256(first),
                reranker_score=1.0,
            ),
            EvidencePassage(
                handle="P_002",
                docid="doc-aster",
                passage_id="aster-sentence-2",
                text=second,
                text_sha256=_sha256(second),
                reranker_score=0.9,
            ),
        ),
    )


def _provider_response(
    body: dict[str, object], location_ids: tuple[str, ...]
) -> dict[str, object]:
    return {
        "model": body["model"],
        "provider": body["provider"]["only"][0],  # type: ignore[index]
        "usage": {"prompt_tokens": 40, "completion_tokens": 20, "cost": 0.01},
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps(
                        {
                            "status": "ok",
                            "facts": [
                                {
                                    "text": (
                                        "Aster founded the laboratory in 1843 and it "
                                        "closed in 1851 after the grant ended."
                                    ),
                                    "uncertainty": "",
                                    "spans": [
                                        {"location_id": location_id}
                                        for location_id in location_ids
                                    ],
                                }
                            ],
                            "unresolved_needs": [],
                        }
                    )
                },
            }
        ],
    }


def test_packet_request_numbers_complete_source_locations_and_uses_location_only_spans(
) -> None:
    bundle = source_bundle()

    request = build_reader_request(bundle, reading_scope="packet")
    prompt = request["messages"][1]["content"]
    span_schema = (
        request["response_format"]["json_schema"]["schema"]["properties"]
        ["facts"]["items"]["properties"]["spans"]["items"]
    )

    assert bundle.question in prompt
    assert bundle.passages[0].text in prompt
    assert bundle.passages[1].text in prompt
    location_ids = _location_ids(request)
    assert len(location_ids) == 2
    assert location_ids[0].endswith("_000001")
    assert location_ids[1].endswith("_000002")
    assert request["max_tokens"] == 65_536
    assert span_schema["required"] == ["location_id"]
    assert set(span_schema["properties"]) == {"location_id"}
    assert span_schema["properties"]["location_id"]["type"] == "string"


def test_packet_reader_materializes_separated_locations_without_model_quotes() -> None:
    bundle = source_bundle()
    cache = LLMResponseCache(MemoryStore(), namespace="reader-location-contract")
    calls: list[dict[str, object]] = []

    def provider(body: dict[str, object]) -> tuple[dict[str, object], float]:
        calls.append(body)
        return _provider_response(body, _location_ids(body)), 0.0

    generated = generate_cached_reader(
        bundle,
        cache=cache,
        provider_call=provider,
        reading_scope="packet",
    )

    assert len(calls) == 1
    assert generated.record.status == "ok"
    assert len(generated.record.facts) == 1
    fact = generated.record.facts[0]
    assert fact.evidence_id == "F001"
    assert len(fact.spans) == 2
    assert [
        (
            span.source_docid,
            span.source_passage_id,
            span.exact_quote,
            span.start_char,
            span.end_char,
        )
        for span in fact.spans
    ] == [
        (
            "doc-aster",
            "aster-sentence-1",
            "Aster founded the laboratory in 1843.",
            0,
            len("Aster founded the laboratory in 1843."),
        ),
        (
            "doc-aster",
            "aster-sentence-2",
            "The laboratory closed in 1851 after the grant ended.",
            0,
            len("The laboratory closed in 1851 after the grant ended."),
        ),
    ]


def test_assembled_evidence_retains_reader_uncertainty() -> None:
    bundle = source_bundle()
    cache = LLMResponseCache(MemoryStore(), namespace="reader-uncertainty")

    def provider(body: dict[str, object]) -> tuple[dict[str, object], float]:
        response = _provider_response(body, _location_ids(body))
        content = json.loads(response["choices"][0]["message"]["content"])  # type: ignore[index]
        content["facts"][0]["uncertainty"] = "The closure date is approximate."
        response["choices"][0]["message"]["content"] = json.dumps(content)  # type: ignore[index]
        return response, 0.0

    generated = generate_cached_reader(
        bundle, cache=cache, provider_call=provider, reading_scope="packet"
    )
    assembly = assemble_reader_bundle(bundle, generated.record)
    assert assembly.bundle is not None
    assert "Uncertainty: The closure date is approximate." in (
        assembly.bundle.passages[0].text
    )


def test_full_document_reader_can_cite_distant_sentences_in_one_source() -> None:
    first = "Aster founded the laboratory in 1843."
    second = "The laboratory closed in 1851 after the grant ended."
    full_text = (
        first + "\n" + ("Background with no relevant date. " * 30) + "\n" + second
    )
    base = source_bundle()
    bundle = msgspec.structs.replace(
        base,
        passages=(
            EvidencePassage(
                handle="P_001",
                docid="doc-aster",
                passage_id="full-aster",
                text=full_text,
                text_sha256=_sha256(full_text),
                reranker_score=1.0,
            ),
        ),
    )
    cache = LLMResponseCache(MemoryStore(), namespace="reader-full-document-locations")

    def provider(body: dict[str, object]) -> tuple[dict[str, object], float]:
        ids = _location_ids(body)
        assert len(ids) > 2
        return _provider_response(body, (ids[0], ids[-1])), 0.0

    result = generate_cached_reader(
        bundle, cache=cache, provider_call=provider, reading_scope="packet"
    )
    fact = result.record.facts[0]
    assert len(fact.spans) == 2
    assert fact.spans[0].source_passage_id == "full-aster"
    assert fact.spans[1].source_passage_id == "full-aster"
    assert fact.spans[0].exact_quote.strip() == first
    assert fact.spans[1].exact_quote.strip() == second
    assert fact.spans[1].start_char > fact.spans[0].end_char


@pytest.mark.parametrize("bad_kind", ("stale", "unknown"))
def test_packet_reader_rejects_stale_or_unknown_location_id(bad_kind: str) -> None:
    bundle = source_bundle()
    request = build_reader_request(bundle, reading_scope="packet")
    current_location_id = _location_ids(request)[0]
    prefix = current_location_id.rsplit("_", 1)[0][1:]
    if bad_kind == "stale":
        stale_bundle = msgspec.structs.replace(bundle, qid="stale-reader-location")
        stale_request = build_reader_request(stale_bundle, reading_scope="packet")
        bad_location_id = _location_ids(stale_request)[0]
        assert bad_location_id != current_location_id
    else:
        bad_location_id = f"L{prefix}_999999"
    cache = LLMResponseCache(
        MemoryStore(), namespace=f"reader-bad-location-{bad_location_id}"
    )

    def provider(body: dict[str, object]) -> tuple[dict[str, object], float]:
        return _provider_response(body, (bad_location_id,)), 0.0

    result = generate_cached_reader(
        bundle,
        cache=cache,
        provider_call=provider,
        reading_scope="packet",
    )
    assert result.record.status == "partial"
    assert result.record.facts == ()
    assert result.record.withheld_fact_count > 0
