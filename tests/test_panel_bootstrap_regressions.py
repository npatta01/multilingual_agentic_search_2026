from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import msgspec
import pytest

from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.question_aware_reader import ReaderNeed
from mast_retrieval.rag import CostBudget
from mast_retrieval.research.contracts import SearchAudit
from mast_retrieval.research.queries import SelectedQuery
from mast_retrieval.research.raw_retrieval import RankedEvidence
from mast_retrieval.types import Passage, ScoredPassage

CANARY_PATH = Path(__file__).parents[1] / "scripts/run_multilingual_team_canary.py"
SPEC = importlib.util.spec_from_file_location("panel_bootstrap_canary", CANARY_PATH)
assert SPEC is not None and SPEC.loader is not None
CANARY = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CANARY
SPEC.loader.exec_module(CANARY)


class MemoryStore:
    namespace = "panel-bootstrap-v1"

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def read(self, key: str) -> bytes | None:
        return self.objects.get(key)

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


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _query() -> SelectedQuery:
    question = "Welche Person erhielt den Preis?"
    return SelectedQuery("de-58", "de", question, _sha(question))


def _passage(passage_id: str, docid: str, text: str) -> Passage:
    return Passage(
        passage_id=passage_id,
        docid=docid,
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=_sha(text),
    )


class FakeRetriever:
    def __init__(self, query: SelectedQuery) -> None:
        self.passages = tuple(
            ScoredPassage(
                _passage(f"P{i}", f"D{i}", f"Evidence window {i}."),
                score=1.0 - i / 100,
            )
            for i in range(1, 6)
        )

    def search(self, query: SelectedQuery) -> RankedEvidence:
        return RankedEvidence(
            qid=query.qid,
            question_sha256=query.text_sha256,
            retrieved_docids=tuple(row.passage.docid for row in self.passages),
            passages=self.passages,
            search_audit=SearchAudit(
                query_sha256=query.text_sha256,
                original_query=True,
                candidate_documents=5,
                candidate_passages=5,
                retrieved_docids=tuple(row.passage.docid for row in self.passages),
                latency_ms=1,
            ),
        )


def _reader_payload() -> dict[str, object]:
    return {
        "status": "ok",
        "facts": [
            {
                "text": "Evidence window one is available.",
                "spans": [
                    {
                        "source_handle": "DOC_001",
                        "exact_quote": "Evidence window 1.",
                        "occurrence": 0,
                    }
                ],
            }
        ],
        "unresolved_needs": [],
    }


def _provider(payloads: list[dict[str, object]], calls: list[dict[str, object]]):
    def call(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        payload = payloads.pop(0)
        return (
            {
                "model": "openai/gpt-5.6-luna",
                "provider": "OpenAI",
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 2,
                    "cost": 0.001,
                },
                "choices": [{"message": {"content": json.dumps(payload)}}],
            },
            0.001,
        )

    return call


def test_validate_lead_rejects_whitespace_aliases_before_materialization() -> None:
    query = _query()
    reader = SimpleNamespace(
        record=SimpleNamespace(
            unresolved_needs=(
                ReaderNeed(
                    "N1",
                    "Identify the award name.",
                    "A quote names the award.",
                    "award name source",
                ),
            ),
            facts=(),
        )
    )
    payload = CANARY.LeadBootstrapPayload(
        requirements=(
            CANARY.LeadRequirementPayload(
                "answer-target",
                "Return the answer.",
                "Person",
                "clear",
            ),
            CANARY.LeadRequirementPayload(
                " answer-target ",
                "Return the answer.",
                "Person",
                "clear",
            ),
            CANARY.LeadRequirementPayload(
                "N1",
                "Identify the award name.",
                "Preis",
                "clear",
            ),
        ),
        rationale="The alias must be rejected before cache insertion.",
        requested_output=CANARY.RequestedOutputPayload("person", "Person"),
    )

    with pytest.raises(ValueError, match="canonical|whitespace|duplicated"):
        CANARY._validate_lead(payload, query=query, reader=reader)

    valid = msgspec.structs.replace(
        payload,
        requirements=(payload.requirements[0], payload.requirements[2]),
    )
    assert CANARY._validate_lead(valid, query=query, reader=reader) == valid


def test_tiny_bootstrap_cap_stops_before_reader_and_lead_attempts(
    tmp_path: Path,
) -> None:
    CANARY._configure_budget_prompts()
    query = _query()
    calls: list[dict[str, object]] = []

    outcome = CANARY.run_case(
        query,
        config=SimpleNamespace(),
        retriever=FakeRetriever(query),
        cache=LLMResponseCache(MemoryStore(), namespace="panel-tiny-cap"),
        provider_call=lambda _body: pytest.fail("tiny cap must deny before transport"),
        budget=CostBudget(0.00000001),
        run_dir=tmp_path,
        document_search=lambda *_args, **_kwargs: (),
    )

    assert not calls
    assert outcome.stop_reason == "CostCapExceeded"
    assert outcome.trace["reader_error"] == "CostCapExceeded"
    assert outcome.trace["lead_error"] is None
    assert outcome.trace["coordinator"] == {"status": "not_dispatched"}
    assert outcome.provider_calls == 0
    assert outcome.cache_hits == 0
    assert outcome.cost_usd == 0


def test_mid_bootstrap_cap_retains_validated_reader_evidence(
    tmp_path: Path, monkeypatch
) -> None:
    CANARY._configure_budget_prompts()
    query = _query()
    calls: list[dict[str, object]] = []
    provider = _provider([_reader_payload()], calls)
    real_reader = CANARY.generate_cached_reader

    def reader_then_cap(*args: object, **kwargs: object):
        result = real_reader(*args, **kwargs)
        budget = kwargs["budget"]
        assert isinstance(getattr(budget, "budget", budget), CostBudget)
        budget.cap_usd = budget.spent_usd + 0.00000001
        return result

    monkeypatch.setattr(CANARY, "generate_cached_reader", reader_then_cap)
    outcome = CANARY.run_case(
        query,
        config=SimpleNamespace(),
        retriever=FakeRetriever(query),
        cache=LLMResponseCache(MemoryStore(), namespace="panel-mid-cap"),
        provider_call=provider,
        budget=CostBudget(CANARY.budgeted._finalization_reserve() + 0.50),
        run_dir=tmp_path,
        document_search=lambda *_args, **_kwargs: (),
    )

    assert len(calls) == 1
    assert calls[0]["response_format"]["json_schema"]["name"] != (
        "multilingual_compact_lead"
    )
    assert outcome.stop_reason == "CostCapExceeded"
    assert outcome.evidence_status == "partial"
    assert outcome.answer == "Insufficient evidence."
    assert outcome.trace["answer"]["answer_kind"] == "insufficient_evidence"
    assert outcome.trace["answer"]["cited_fact_ids"] == []
    assert outcome.provider_calls == 1
    assert outcome.cache_hits == 0
    assert outcome.cost_usd == pytest.approx(0.001)
    assert outcome.trace["reader"]["facts"][0]["evidence_id"] == "F001"
    assert outcome.trace["pool"]["original_fact_ids"] == ["F001"]
    assert outcome.trace["coordinator"] == {"status": "not_dispatched"}


def test_nonbudget_lead_failure_retains_validated_reader_citations(
    tmp_path: Path,
) -> None:
    CANARY._configure_budget_prompts()
    query = _query()
    calls: list[dict[str, object]] = []
    reader_provider = _provider([_reader_payload()], calls)
    lead_attempts: list[object] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        schema = body["response_format"]["json_schema"]["name"]
        if schema == "multilingual_compact_lead":
            lead_attempts.append(body)
            raise RuntimeError("synthetic lead transport failure")
        return reader_provider(body)

    dispatched: list[object] = []

    def forbidden_dispatch(*_args: object, **_kwargs: object) -> None:
        dispatched.append(True)
        raise AssertionError("failed lead must not dispatch coordinator")

    original_dispatch = CANARY.budgeted.run_coordinated_qid
    CANARY.budgeted.run_coordinated_qid = forbidden_dispatch
    try:
        outcome = CANARY.run_case(
            query,
            config=SimpleNamespace(),
            retriever=FakeRetriever(query),
            cache=LLMResponseCache(MemoryStore(), namespace="panel-lead-failure"),
            provider_call=provider,
            budget=CostBudget(CANARY.budgeted._finalization_reserve() + 0.50),
            run_dir=tmp_path,
            document_search=lambda *_args, **_kwargs: (),
        )
    finally:
        CANARY.budgeted.run_coordinated_qid = original_dispatch

    assert not dispatched
    assert len(calls) == 1
    assert len(lead_attempts) == 1
    assert outcome.stop_reason == "ProviderTransportError"
    assert outcome.trace["bootstrap_reason"] == "lead_bootstrap_invalid"
    assert outcome.evidence_status == "partial"
    assert outcome.answer == "Insufficient evidence."
    assert outcome.trace["answer"]["answer_kind"] == "insufficient_evidence"
    assert outcome.trace["reader"]["facts"][0]["evidence_id"] == "F001"
    assert outcome.trace["reader_evidence"] == [
        {
            "fact_id": "F001",
            "claim": "Evidence window one is available.",
            "citations": ["Evidence window 1."],
        }
    ]
    assert outcome.trace["answer"]["cited_fact_ids"] == []
    assert outcome.trace["pool"]["original_fact_ids"] == ["F001"]
    assert outcome.trace["coordinator"] == {"status": "not_dispatched"}
    serialized_trace = json.dumps(outcome.trace)
    assert '"choices"' not in serialized_trace
    assert '"raw_provider"' not in serialized_trace


def test_reader_assembly_failure_quarantines_reader_evidence(
    tmp_path: Path, monkeypatch
) -> None:
    CANARY._configure_budget_prompts()
    query = _query()
    calls: list[dict[str, object]] = []
    provider = _provider([_reader_payload()], calls)

    def rejected_assembly(*args: object, **kwargs: object):
        del args, kwargs
        raise ValueError("synthetic reader assembly rejection")

    monkeypatch.setattr(CANARY, "assemble_reader_bundle", rejected_assembly)
    lead_calls: list[dict[str, object]] = []

    def reject_lead(**kwargs: object):
        lead_calls.append(kwargs)
        raise RuntimeError("stop after quarantine check")

    monkeypatch.setattr(CANARY.budgeted, "_structured_call", reject_lead)
    outcome = CANARY.run_case(
        query,
        config=SimpleNamespace(),
        retriever=FakeRetriever(query),
        cache=LLMResponseCache(MemoryStore(), namespace="panel-assembly"),
        provider_call=provider,
        budget=CostBudget(CANARY.budgeted._finalization_reserve() + 0.50),
        run_dir=tmp_path,
        document_search=lambda *_args, **_kwargs: (),
    )

    assert outcome.stop_reason == "RuntimeError"
    assert outcome.trace["bootstrap_reason"] == "lead_bootstrap_invalid"
    assert outcome.trace["reader_error"] == "ValueError"
    assert outcome.provider_calls == 1
    assert outcome.cost_usd == pytest.approx(0.001)
    assert lead_calls
    prompt = json.loads(lead_calls[0]["user_prompt"])
    assert "validated_compact_facts" not in prompt
    assert "reader_needs" not in prompt
    assert prompt["original_question"] == query.text
    assert "F001" not in lead_calls[0]["user_prompt"]
    assert not (tmp_path / "cases" / query.qid / "initial-reader.json").exists()
