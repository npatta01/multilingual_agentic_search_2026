from __future__ import annotations

import hashlib
import json

import pytest

from mast_retrieval.document_reader import (
    ExcerptGroup,
    ExcerptSelection,
    SourceExcerpt,
    WrittenFinding,
    WrittenFindings,
    materialize_findings,
    resolve_excerpts,
)
from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget, EvidenceBundle, EvidencePassage
from mast_retrieval.thin_controller import (
    CaseIdentity,
    ExpectedResearchInterruption,
    SearchEvent,
    SearchResult,
    SourcePassage,
)


def _bundle(*passages: tuple[str, str, str, str]) -> EvidenceBundle:
    evidence_passages = tuple(
        EvidencePassage(
            handle=handle,
            docid=docid,
            passage_id=passage_id,
            text=text,
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            reranker_score=1.0 / (index + 1),
        )
        for index, (handle, docid, passage_id, text) in enumerate(passages)
    )
    return EvidenceBundle(
        schema="mast-evidence-bundle-v1",
        qid="en-reader",
        language="en",
        question="What did the observatory publish?",
        question_sha256=hashlib.sha256(
            b"What did the observatory publish?"
        ).hexdigest(),
        retrieved_docids=tuple(dict.fromkeys(row.docid for row in evidence_passages)),
        passages=evidence_passages,
    )


def test_resolves_distant_copied_excerpts_to_exact_spans_in_one_document() -> None:
    first = "The observatory opened in 1842."
    second = "Its first catalog appeared in 1847."
    bundle = _bundle(
        ("DOC_001", "doc-1", "p-1", f"Intro. {first}"),
        ("DOC_002", "doc-1", "p-2", f"Later. {second}"),
    )

    resolved = resolve_excerpts(
        bundle,
        ExcerptSelection(
            groups=(
                ExcerptGroup(
                    excerpts=(
                        SourceExcerpt("DOC_001", first),
                        SourceExcerpt("DOC_002", second),
                    )
                ),
            )
        ),
    )

    assert resolved.rejected_count == 0
    assert resolved.groups == (
        {
            "group_id": "G001",
            "excerpts": [{"text": first}, {"text": second}],
        },
    )
    assert [span.exact_quote for span in resolved.sources["G001"]] == [
        first,
        second,
    ]
    assert [span.start_char for span in resolved.sources["G001"]] == [
        len("Intro. "),
        len("Later. "),
    ]


def test_resolves_valid_siblings_and_counts_only_invalid_copies() -> None:
    valid = "The observatory opened in 1842."
    bundle = _bundle(("DOC_001", "doc-1", "p-1", valid))

    resolved = resolve_excerpts(
        bundle,
        ExcerptSelection(
            groups=(
                ExcerptGroup(
                    excerpts=(
                        SourceExcerpt("DOC_001", valid),
                        SourceExcerpt("DOC_001", "The observatory opened in 1841."),
                        SourceExcerpt("missing", "invented quote"),
                    )
                ),
            )
        ),
    )

    assert resolved.rejected_count == 2
    assert resolved.groups == (
        {"group_id": "G001", "excerpts": [{"text": valid}]},
    )


def test_rejects_ambiguous_bundle_source_handles_before_resolution() -> None:
    bundle = _bundle(
        ("DOC_001", "doc-1", "p-1", "First passage."),
        ("DOC_001", "doc-2", "p-2", "Second passage."),
    )

    with pytest.raises(ValueError, match="handles and passage IDs must be unique"):
        resolve_excerpts(
            bundle,
            ExcerptSelection(
                groups=(
                    ExcerptGroup(
                        excerpts=(SourceExcerpt("DOC_001", "First passage."),)
                    ),
                )
            ),
        )


def test_materializes_finding_with_every_span_in_its_group() -> None:
    quotes = tuple(f"Source assertion number {index}." for index in range(1, 10))
    bundle = _bundle(
        *( (f"DOC_{index:03d}", "doc-1", f"p-{index}", quote)
           for index, quote in enumerate(quotes, 1) )
    )
    resolved = resolve_excerpts(
        bundle,
        ExcerptSelection(
            groups=(
                ExcerptGroup(
                    excerpts=tuple(
                        SourceExcerpt(f"DOC_{index:03d}", quote)
                        for index, quote in enumerate(quotes, 1)
                    )
                ),
            )
        ),
    )

    facts = materialize_findings(
        resolved,
        WrittenFindings(
            findings=(WrittenFinding("The group supports this finding.", "G001"),)
        ),
    )

    assert facts[0].text == "The group supports this finding."
    assert len(facts[0].spans) == 9
    assert [span.exact_quote for span in facts[0].spans] == list(quotes)


def test_materialize_rejects_unknown_evidence_group() -> None:
    quote = "The observatory opened in 1842."
    resolved = resolve_excerpts(
        _bundle(("DOC_001", "doc-1", "p-1", quote)),
        ExcerptSelection(
            groups=(
                ExcerptGroup(excerpts=(SourceExcerpt("DOC_001", quote),)),
            )
        ),
    )

    with pytest.raises(ValueError, match="unknown evidence group"):
        materialize_findings(
            resolved,
            WrittenFindings(
                findings=(WrittenFinding("It opened in 1842.", "G999"),)
            ),
        )


class _MemoryStore:
    namespace = "reader-integration-test"

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.write_keys: list[str] = []

    def read_validated(self, key: str, decoder: object) -> object | None:
        payload = self.objects.get(key)
        return decoder(payload) if payload is not None else None  # type: ignore[operator]

    def write(self, key: str, payload: bytes) -> bool:
        self.objects[key] = payload
        self.write_keys.append(key)
        return True

    def evict_local(self, key: str) -> None:
        self.objects.pop(key, None)


def _case_and_result(
    passages: tuple[SourcePassage, ...],
) -> tuple[CaseIdentity, SearchResult]:
    case = CaseIdentity.from_text(
        qid="en-reader", language="en", question="What did the observatory publish?"
    )
    result = SearchResult(
        SearchEvent(
            qid=case.qid,
            case_question_sha256=case.question_sha256,
            search_query_sha256=case.question_sha256,
            query=case.question,
            worker_id="round-zero",
            wave_index=0,
            original_query=True,
        ),
        passages,
    )
    return case, result


def _provider_response(payload: object) -> tuple[dict[str, object], float]:
    return (
        {
            "model": "openai/gpt-5.6-luna-20260709",
            "provider": "OpenAI",
            "usage": {
                "cost": 0.0002,
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 25},
            },
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(payload)},
                }
            ],
        },
        0.015,
    )


def test_reader_selector_and_writer_preserve_exact_distant_citations() -> None:
    from mast_retrieval.thin_live import OpenRouterReaderBackend

    first = "The observatory opened in 1842."
    second = "Its first catalog appeared in 1847."
    first_source = f"{first} PRIVATE ADJACENT MATERIAL."
    second_source = f"Uncited introduction. {second}"
    case, result = _case_and_result(
        (
            SourcePassage("doc-1", "p-1", first_source),
            SourcePassage("doc-1", "p-2", second_source),
        )
    )
    focus = "Was there a later catalog?"
    joint_statement = "The observatory opened in 1842 and published a catalog in 1847."
    single_statement = "Its first catalog appeared in 1847."
    calls: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []
    store = _MemoryStore()

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        name = body["response_format"]["json_schema"]["name"]
        if name == "mast_document_excerpt_selection":
            payload: object = {
                "groups": [
                    {
                        "excerpts": [
                            {"source_handle": "DOC_001", "text": first},
                            {"source_handle": "DOC_002", "text": second},
                        ]
                    }
                ]
            }
        else:
            payload = {
                "findings": [
                    {
                        "statement": joint_statement,
                        "evidence_group_id": "G001",
                    },
                    {
                        "statement": single_statement,
                        "evidence_group_id": "G001",
                    },
                ]
            }
        return _provider_response(payload)

    budget = CostBudget(1.0)
    reader = OpenRouterReaderBackend(
        cache=LLMResponseCache(store, namespace="reader-integration-test"),
        budget=budget,
        provider_call=provider,
        diagnostic_sink=diagnostics.append,
    )

    quotes, needs, partial = reader._read(case, result, focused_question=focus)

    selection_input = json.loads(calls[0]["messages"][1]["content"])
    writer_input = json.loads(calls[1]["messages"][1]["content"])
    assert [call["response_format"]["json_schema"]["name"] for call in calls] == [
        "mast_document_excerpt_selection",
        "mast_document_findings",
    ]
    assert selection_input["original_question"] == case.question
    assert selection_input["focused_task"] == focus
    assert [row["text"] for row in selection_input["sources"]] == [
        first_source,
        second_source,
    ]
    assert case.question not in json.dumps(writer_input)
    assert focus not in json.dumps(writer_input)
    assert "PRIVATE ADJACENT MATERIAL" not in writer_input
    assert writer_input == {
        "evidence_groups": [
            {"group_id": "G001", "excerpts": [{"text": first}, {"text": second}]}
        ]
    }
    assert len(quotes) == 4
    assert len({quote.quote_id for quote in quotes}) == 4
    assert quotes[0].fact_id == quotes[1].fact_id
    assert quotes[1].fact_id != quotes[2].fact_id
    assert quotes[2].fact_id == quotes[3].fact_id
    assert (quotes[0].observation, quotes[0].exact_quote) == (joint_statement, first)
    assert (quotes[1].observation, quotes[1].exact_quote) == (joint_statement, second)
    assert (quotes[2].observation, quotes[2].exact_quote) == (single_statement, first)
    assert (quotes[3].observation, quotes[3].exact_quote) == (single_statement, second)
    assert all(quote.section_context == "" for quote in quotes)
    assert needs == ()
    assert partial is False
    assert reader.provider_calls == budget.provider_calls == 2
    assert reader.cache_hits == 0
    assert reader.cost_usd == pytest.approx(0.0004)
    assert budget.spent_usd == pytest.approx(0.0004)
    assert diagnostics[0]["prompt_tokens"] == 200
    assert diagnostics[0]["completion_tokens"] == 40
    assert diagnostics[0]["cached_prompt_tokens"] == 50
    assert diagnostics[0]["latency_seconds"] == pytest.approx(0.03)


def test_reader_salvages_valid_sibling_and_does_not_cache_bad_selector() -> None:
    from mast_retrieval.thin_live import OpenRouterReaderBackend

    source = "The catalog appeared in 1847."
    case, result = _case_and_result((SourcePassage("doc-1", "p-1", source),))
    calls: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []
    store = _MemoryStore()

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        name = body["response_format"]["json_schema"]["name"]
        payload = (
            {
                "groups": [
                    {
                        "excerpts": [
                            {"source_handle": "DOC_001", "text": source},
                            {"source_handle": "DOC_001", "text": "Invented date."},
                        ]
                    }
                ]
            }
            if name == "mast_document_excerpt_selection"
            else {
                "findings": [
                    {
                        "statement": "The catalog appeared in 1847.",
                        "evidence_group_id": "G001",
                    }
                ]
            }
        )
        return _provider_response(payload)

    reader = OpenRouterReaderBackend(
        cache=LLMResponseCache(store, namespace="reader-integration-test"),
        budget=CostBudget(1.0),
        provider_call=provider,
        diagnostic_sink=diagnostics.append,
    )

    quotes, _, partial = reader._read(case, result, focused_question=None)

    assert len(calls) == 2
    assert "Invented date." not in calls[1]["messages"][1]["content"]
    assert len(quotes) == 1
    assert quotes[0].exact_quote == source
    assert partial is True
    assert diagnostics[0]["rejected_excerpt_count"] == 1
    assert "mast-document-findings-v2" in store.write_keys[0]
    assert all("selector" not in key for key in store.write_keys)


def test_empty_and_all_invalid_selections_are_distinct() -> None:
    from mast_retrieval.thin_live import OpenRouterReaderBackend

    source = "The catalog appeared in 1847."
    case, result = _case_and_result((SourcePassage("doc-1", "p-1", source),))

    def reader_for(
        payload: object, calls: list[dict[str, object]]
    ) -> OpenRouterReaderBackend:
        def provider(body: object) -> tuple[dict[str, object], float]:
            assert isinstance(body, dict)
            calls.append(body)
            return _provider_response(payload)

        return OpenRouterReaderBackend(
            cache=LLMResponseCache(_MemoryStore(), namespace="reader-integration-test"),
            budget=CostBudget(1.0),
            provider_call=provider,
        )

    empty_calls: list[dict[str, object]] = []
    empty_reader = reader_for({"groups": []}, empty_calls)
    assert empty_reader.read_initial(case, result).quotes == ()
    assert len(empty_calls) == 1

    invalid_calls: list[dict[str, object]] = []
    invalid_reader = reader_for(
        {
            "groups": [
                {
                    "excerpts": [
                        {"source_handle": "DOC_001", "text": "Invented date."}
                    ]
                }
            ]
        },
        invalid_calls,
    )
    with pytest.raises(ExpectedResearchInterruption) as interrupted:
        invalid_reader.read_initial(case, result)
    assert interrupted.value.reason_code == "reader_output_invalid"
    assert len(invalid_calls) == 1


def test_writer_invalid_payload_stops_without_raw_document_fallback() -> None:
    from mast_retrieval.thin_live import OpenRouterReaderBackend

    source = "The catalog appeared in 1847."
    case, result = _case_and_result((SourcePassage("doc-1", "p-1", source),))
    calls: list[dict[str, object]] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        name = body["response_format"]["json_schema"]["name"]
        payload = (
            {"groups": [{"excerpts": [{"source_handle": "DOC_001", "text": source}]}]}
            if name == "mast_document_excerpt_selection"
            else {
                "findings": [
                    {"statement": "Unsupported.", "evidence_group_id": "G999"}
                ]
            }
        )
        return _provider_response(payload)

    reader = OpenRouterReaderBackend(
        cache=LLMResponseCache(_MemoryStore(), namespace="reader-integration-test"),
        budget=CostBudget(1.0),
        provider_call=provider,
    )

    with pytest.raises(ExpectedResearchInterruption) as interrupted:
        reader.read_initial(case, result)

    assert interrupted.value.reason_code == "reader_output_invalid"
    assert len(calls) == 2
    assert source not in str(interrupted.value)
