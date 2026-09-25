from __future__ import annotations

import json
from pathlib import Path

from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget
from mast_retrieval.subresearch import SubresearcherLimits
from test_budgeted_subresearcher_trial import (
    _MemoryStore,
    _runtime_pool,
)

RUNNER = __import__("test_budgeted_subresearcher_trial").RUNNER


def _provider_response(payload: dict[str, object]) -> dict[str, object]:
    return {
        "model": RUNNER.MODEL_ID,
        "provider": "OpenAI",
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "cost": 0.001,
        },
        "choices": [{"message": {"content": json.dumps(payload)}}],
    }


def _search_two_documents(
    pool: object, query: str, *, seen_docids: set[str], limit: int
):
    del query
    passages_by_doc: dict[str, list[object]] = {}
    for passage in pool.passages:
        passages_by_doc.setdefault(passage.docid, []).append(passage)
    selected = []
    for docid in ("D1", "D2", "D3"):
        if docid in seen_docids or docid not in passages_by_doc:
            continue
        passages = tuple(passages_by_doc[docid])
        selected.append(
            RUNNER.CachedDocument(
                docid=docid,
                source_locator=docid,
                score=1.0,
                best_passage_id=passages[0].passage_id,
                passage_ids=tuple(row.passage_id for row in passages),
                passages=passages,
            )
        )
        if len(selected) == limit:
            break
    return tuple(selected)


def _assignment() -> object:
    return RUNNER.AssignmentPlan(
        assignment_id="A1",
        parent_need_ids=("R1",),
        need="Find direct evidence naming the funding award.",
        initial_query="alpha proof funding award",
    )


class _FailAfterProvider:
    def __init__(self, payloads: list[dict[str, object]], fail_on: int) -> None:
        self.payloads = list(payloads)
        self.fail_on = fail_on
        self.calls = 0

    def __call__(self, body: object) -> tuple[dict[str, object], float]:
        self.calls += 1
        if self.calls == self.fail_on:
            raise RUNNER.ProviderTransportError("deterministic transport failure")
        if not self.payloads:
            raise AssertionError("provider received an unexpected call")
        return _provider_response(self.payloads.pop(0)), 0.01


def _extraction_payload() -> dict[str, object]:
    return {
        "facts": [
            {
                "fact_id": "F1",
                "claim": "Alpha proof supports the funding claim.",
                "exact_quote": "Alpha proof",
                "passage_handle": "P1",
                "requirement_ids": ["R1"],
                "candidate_handle": "candidate-a",
                "candidate_disposition": "support",
            }
        ],
        "requirement_updates": [],
    }


def _reflection_payload(*, contradiction: bool = False) -> dict[str, object]:
    return {
        "status": "partial",
        "relevant_fact_ids": ["A1S1D1F1"],
        "candidate_updates": ["Candidate A remains viable."],
        "contradictions": (
            ["A conflicting funding record remains unresolved."]
            if contradiction
            else []
        ),
        "source_conflicts": (
            [
                {
                    "fact_id_a": "A1S1D1F1",
                    "fact_id_b": "D0F1",
                    "description": "A conflicting funding record remains unresolved.",
                }
            ]
            if contradiction
            else []
        ),
        "remaining_gap": "The award name still needs direct support.",
        "next_query": None,
        "closing_search_justification": None,
        "candidate_dispositions": [
            {
                "candidate_handle": "candidate-a",
                "disposition": "support",
                "fact_ids": ["A1S1D1F1"],
                "relationship_ids": [],
            }
        ],
    }


def _run(
    tmp_path: Path,
    provider: object,
    *,
    documents_per_search: int = 1,
    max_documents: int | None = None,
    cost_budget: object | None = None,
) -> object:
    if max_documents is None:
        max_documents = documents_per_search
    if cost_budget is None:
        cost_budget = CostBudget(0.10)
    return RUNNER.run_qid(
        _runtime_pool(),
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="interruption-v1"),
        provider_call=provider,
        cost_budget=cost_budget,
        limits=SubresearcherLimits(
            max_searches=1,
            documents_per_search=documents_per_search,
            max_documents=max_documents,
        ),
        document_search=_search_two_documents,
        assignment_override=_assignment(),
    )


def test_extraction_failure_retains_prior_facts_and_reconciles_counts(
    tmp_path: Path,
) -> None:
    provider = _FailAfterProvider([_extraction_payload()], fail_on=2)

    result = _run(tmp_path, provider, documents_per_search=2, max_documents=2)

    assert result.stop_reason == "ProviderTransportError"
    assert result.answer is None
    assert result.packet.status == "partial"
    assert result.packet.accepted_fact_ids == ("A1S1D1F1",)
    assert [fact["exact_quote"] for fact in result.accepted_facts] == ["Alpha proof"]
    assert result.packet.usage.searches == len(result.packet.attempted_queries) == 1
    assert result.packet.usage.documents == len(result.packet.documents) == 2
    assert result.usage.provider_calls == result.packet.usage.provider_calls == 2
    assert result.usage.cost_usd == result.packet.usage.cost_usd


def test_reflection_failure_retains_extracted_facts_without_answer(
    tmp_path: Path,
) -> None:
    provider = _FailAfterProvider([_extraction_payload()], fail_on=2)

    result = _run(tmp_path, provider)

    assert result.stop_reason == "ProviderTransportError"
    assert result.answer is None
    assert result.packet.status == "partial"
    assert result.packet.accepted_fact_ids == ("A1S1D1F1",)
    assert len(result.accepted_facts) == 1
    assert result.accepted_facts[0]["passage_handle"] == "D1:P1"
    assert result.packet.usage.searches == 1
    assert result.packet.usage.documents == 1


def test_packet_failure_preserves_contradictions_and_fact_provenance(
    tmp_path: Path,
) -> None:
    provider = _FailAfterProvider(
        [_extraction_payload(), _reflection_payload(contradiction=True)], fail_on=3
    )

    result = _run(tmp_path, provider)

    assert result.stop_reason == "ProviderTransportError"
    assert result.answer is None
    assert result.packet.status == "partial"
    assert result.packet.accepted_fact_ids == ("A1S1D1F1",)
    assert result.packet.contradictions == (
        "A conflicting funding record remains unresolved.",
    )
    assert result.accepted_facts[0]["exact_quote"] == "Alpha proof"
    assert result.accepted_facts[0]["source_locator"] == "D1"
    assert result.accepted_facts[0]["passage_handle"] == "D1:P1"
    assert result.packet.usage.provider_calls == 3
    assert result.packet.usage.searches == len(result.packet.attempted_queries) == 1
    assert result.packet.usage.documents == len(result.packet.documents) == 1


def test_research_budget_exhaustion_returns_retained_facts_without_retry(
    tmp_path: Path,
) -> None:
    provider = _FailAfterProvider([_extraction_payload()], fail_on=2)
    # Preserve the original first-call-only margin with the larger output ceiling.
    output_increment = (8_192 - 1_000) * (
        RUNNER.MODEL_OUTPUT_PRICE_USD_PER_MILLION / 1_000_000
    )
    budget = RUNNER._ResearchBudget(
        CostBudget(0.1), reserve=0.1 - (0.0029 + output_increment)
    )

    result = _run(
        tmp_path,
        provider,
        documents_per_search=2,
        max_documents=2,
        cost_budget=budget,
    )

    assert result.stop_reason == "ResearchBudgetExhausted"
    assert result.answer is None
    assert result.packet.status == "partial"
    assert result.packet.accepted_fact_ids == ("A1S1D1F1",)
    assert len(result.accepted_facts) == 1
    assert provider.calls == 1
    assert result.packet.usage.provider_calls == 1
    assert result.packet.usage.searches == 1
    assert result.packet.usage.documents == 2
