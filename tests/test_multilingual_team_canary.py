from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import msgspec
import pytest

from mast_retrieval.artifact_store import ArtifactValidationError
from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.question_aware_reader import (
    ReaderFact,
    ReaderGenerationResult,
    ReaderRecord,
    ReaderSpan,
    source_packet_sha256,
)
from mast_retrieval.rag import CostBudget, EvidenceBundle
from mast_retrieval.research.contracts import SearchAudit
from mast_retrieval.research.queries import SelectedQuery
from mast_retrieval.research.raw_retrieval import RankedEvidence
from mast_retrieval.types import Passage, ScoredPassage

CANARY_PATH = Path(__file__).parents[1] / "scripts/run_multilingual_team_canary.py"
SPEC = importlib.util.spec_from_file_location(
    "multilingual_team_canary_test", CANARY_PATH
)
assert SPEC is not None and SPEC.loader is not None
CANARY = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CANARY
SPEC.loader.exec_module(CANARY)


class MemoryStore:
    namespace = "test-v1"

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def read(self, key: str) -> bytes | None:
        return self.objects.get(key)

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


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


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
        self.query = query
        self.seen: list[SelectedQuery] = []
        self.passages = tuple(
            ScoredPassage(
                _passage(f"P{i}", f"D{i}", f"Evidence window {i}."),
                score=1.0 - i / 100,
            )
            for i in range(1, 6)
        )

    def search(self, query: SelectedQuery) -> RankedEvidence:
        self.seen.append(query)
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


def _reader_result(source: EvidenceBundle) -> ReaderGenerationResult:
    row = source.passages[0]
    quote = row.text[: len("Evidence window 1.")]
    record = ReaderRecord(
        schema="mast-reader-record-v1",
        qid=source.qid,
        question_sha256=source.question_sha256,
        source_packet_sha256=source_packet_sha256(source),
        model_requested=CANARY.PINNED_MODEL,
        model_returned=CANARY.PINNED_MODEL,
        provider="OpenAI",
        latency_seconds=0.01,
        usage={"prompt_tokens": 2, "completion_tokens": 2, "cost": 0.001},
        reading_scope="packet",
        status="ok",
        facts=(
            ReaderFact(
                evidence_id="F001",
                text="Evidence window one is available.",
                spans=(
                    ReaderSpan(
                        source_docid=row.docid,
                        source_passage_id=row.passage_id,
                        source_text_sha256=row.text_sha256,
                        start_char=0,
                        end_char=len(quote),
                        exact_quote=quote,
                    ),
                ),
            ),
        ),
        unresolved_needs=(),
    )
    return ReaderGenerationResult(
        record=record,
        cache_hit=False,
        repair_used=False,
        provider_calls=1,
        new_reported_cost_usd=0.001,
        l2_published=True,
    )


def _provider(payloads: list[dict[str, object]], calls: list[dict[str, object]]):
    def call(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        calls.append(body)
        payload = payloads.pop(0)
        if (
            body.get("response_format", {}).get("json_schema", {}).get("name")
            == "multilingual_compact_lead"
            and isinstance(payload, dict)
            and "requirements" in payload
        ):
            # Keep older fixture payloads readable while exercising the new
            # query-only bootstrap contract. Reader evidence and judgments are
            # deliberately discarded at this boundary.
            payload = {
                **payload,
                "requirements": [
                    {
                        "requirement_id": row["requirement_id"],
                        "need": row["need"],
                        "source_quote": row.get("source_quote", "Person"),
                        "interpretation_status": row.get(
                            "interpretation_status", "uninterpreted"
                        ),
                        "alternatives": row.get("alternatives", []),
                    }
                    for row in payload["requirements"]
                ],
            }
        if (
            body.get("response_format", {}).get("json_schema", {}).get("name")
            == "multilingual_compact_lead"
            and "requirements" in payload
            and "requested_output" not in payload
        ):
            payload = {
                **payload,
                "requested_output": {
                    "output_type": "person",
                    "source_quote": "Person",
                },
            }
        schema_name = body.get("response_format", {}).get("json_schema", {}).get("name")
        if (
            schema_name
            in {
                "coordinator_plan_v2",
                "coordinated_final_answer_v3",
            }
            and "requirements" in payload
        ):
            payload = {
                **payload,
                "requirements": [
                    {
                        **row,
                        "need": (
                            "Identify the requested person signaled by the "
                            "native-question phrase 'Person'."
                            if row.get("requirement_id") == "answer-target"
                            else row.get("need")
                        ),
                    }
                    for row in payload["requirements"]
                ],
            }
        return (
            {
                "model": "openai/gpt-5.6-luna",
                "provider": "OpenAI",
                "usage": {"prompt_tokens": 2, "completion_tokens": 2, "cost": 0.001},
                "choices": [{"message": {"content": json.dumps(payload)}}],
            },
            0.001,
        )

    return call


def test_preflight_is_sanitized_and_splits_comma_qids(capsys) -> None:
    assert CANARY.main(["--preflight", "--qids", "de-58,hi-354"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["qids"] == ["de-58", "hi-354"]
    assert output["global_search_cap_per_case"] == 40
    assert output["worker_count_cap"] == 39
    assert output["focused_searches_per_worker_cap"] == 3
    assert output["native_initial_searches_per_case"] == 1
    assert output["max_cost_usd"] == 1.0
    assert output["provider_calls"] == 0
    assert output["strict_schema_types"] == len(CANARY._STRICT_PAYLOAD_TYPES)
    assert "question" not in output


def test_all_canary_payload_schemas_are_closed_and_fully_required() -> None:
    assert CANARY._strict_schema_audit() == len(CANARY._STRICT_PAYLOAD_TYPES)


def test_scoped_worker_boundary_preserves_question_and_drops_unrelated_needs() -> None:
    parent = CANARY.budgeted.AssignmentPlan(
        "A0", ("need-a",), "focused award", "focused award evidence"
    )
    pool = CANARY.budgeted.CachedPassagePool(
        qid="de-58",
        question="native full question",
        question_sha256=_sha("native full question"),
        original_query_verified=True,
        passages=(),
        original_requirements=(
            CANARY.budgeted.OriginalRequirement("need-a", "award"),
            CANARY.budgeted.OriginalRequirement("need-b", "date"),
        ),
        original_fact_ids=("a", "b"),
        original_documents=(),
        original_facts=(
            CANARY.budgeted.OriginalFact("a", "award", "award", "p", ("need-a",)),
            CANARY.budgeted.OriginalFact("b", "date", "date", "p", ("need-b",)),
        ),
        prior_searches=1,
    )
    observed: list[object] = []

    def original(scoped: object, **_kwargs: object) -> str:
        observed.append(scoped)
        return "ok"

    wrapped = CANARY._scoped_run_qid(original)
    assert wrapped(pool, assignment_override=parent) == "ok"
    scoped = observed[0]
    assert scoped.question == pool.question
    assert scoped.question_sha256 == pool.question_sha256
    assert scoped.original_requirements[0].requirement_id == "need-a"
    assert tuple(fact.fact_id for fact in scoped.original_facts) == ("a",)
    assert scoped.question == pool.question
    for field in ("need", "initial_query"):
        leaked = msgspec.structs.replace(
            parent, **{field: f"Investigate {pool.question}"}
        )
        assert wrapped(pool, assignment_override=leaked) == "ok"
    assert len(observed) == 3


def test_scoped_worker_keeps_facts_explicitly_linked_by_parent_support_ids() -> None:
    parent = CANARY.budgeted.AssignmentPlan(
        "A0", ("need-a",), "focused award", "focused award evidence"
    )
    pool = CANARY.budgeted.CachedPassagePool(
        qid="de-58",
        question="native full question",
        question_sha256=_sha("native full question"),
        original_query_verified=True,
        passages=(),
        original_requirements=(
            CANARY.budgeted.OriginalRequirement(
                "need-a",
                "award",
                status="partial",
                support_fact_ids=("a",),
            ),
        ),
        original_fact_ids=("a",),
        original_documents=(),
        original_facts=(
            CANARY.budgeted.OriginalFact("a", "award", "award", "p", ("unrelated",)),
        ),
        prior_searches=1,
    )
    observed: list[object] = []

    def original(scoped: object, **_kwargs: object) -> str:
        observed.append(scoped)
        return "ok"

    wrapped = CANARY._scoped_run_qid(original)
    assert wrapped(pool, assignment_override=parent) == "ok"
    assert tuple(fact.fact_id for fact in observed[0].original_facts) == ("a",)


def test_lead_rejects_native_question_as_requirement_need() -> None:
    question = "Welche Person erhielt den Preis?"
    query = SelectedQuery("de-58", "de", question, _sha(question))
    payload = CANARY.LeadBootstrapPayload(
        requirements=(
            CANARY.LeadRequirementPayload(
                "answer-target",
                question,
                "Person",
                "clear",
            ),
        ),
        rationale="A complete native question cannot be copied into a need.",
        requested_output=CANARY.RequestedOutputPayload("person", "Person"),
    )
    with pytest.raises(ValueError, match="complete native question"):
        CANARY._validate_lead(payload, query=query, reader=None)


def test_lead_accepts_bounded_atomic_need_without_reader_needs() -> None:
    question = "Welche Person erhielt den Preis?"
    query = SelectedQuery("de-58", "de", question, _sha(question))
    payload = CANARY.LeadBootstrapPayload(
        requirements=(
            CANARY.LeadRequirementPayload(
                "answer-target",
                "Return a corpus-grounded answer.",
                "Person",
                "clear",
            ),
            CANARY.LeadRequirementPayload(
                "L1",
                "Identify the award name.",
                "Preis",
                "ambiguous",
                ("fee", "award"),
            ),
        ),
        rationale="The lead split the question into one atomic need.",
        requested_output=CANARY.RequestedOutputPayload("person", "Person"),
    )
    reader_with_no_needs = SimpleNamespace(
        record=SimpleNamespace(unresolved_needs=(), facts=())
    )
    validated = CANARY._validate_lead(payload, query=query, reader=reader_with_no_needs)
    requirements = CANARY._materialize_lead_requirements(validated)
    assert tuple(row.requirement_id for row in requirements) == (
        "answer-target",
        "L1",
    )
    assert requirements[1].need == "Identify the award name."
    assert requirements[1].status == "missing"
    assert requirements[1].support_fact_ids == ()


def test_lead_rejects_atomic_need_without_acceptance_condition() -> None:
    question = "Welche Person erhielt den Preis?"
    query = SelectedQuery("de-58", "de", question, _sha(question))
    payload = CANARY.LeadBootstrapPayload(
        requirements=(
            CANARY.LeadRequirementPayload(
                "answer-target",
                "Return a corpus-grounded answer.",
                "Person",
                "clear",
            ),
            CANARY.LeadRequirementPayload(
                "L1", "Identify the award name.", "not native", "clear"
            ),
        ),
        rationale="Invalid leaf fixture.",
        requested_output=CANARY.RequestedOutputPayload("person", "Person"),
    )
    with pytest.raises(ValueError, match="source_quote"):
        CANARY._validate_lead(payload, query=query, reader=None)

    leaked = CANARY.LeadBootstrapPayload(
        requirements=(
            CANARY.LeadRequirementPayload(
                "answer-target",
                "Return a corpus-grounded answer.",
                "Person",
                "clear",
            ),
            CANARY.LeadRequirementPayload(
                "L1",
                "Identify the award name.",
                "Preis",
                "clear",
            ),
        ),
        rationale="Acceptance must not carry the native question.",
        requested_output=CANARY.RequestedOutputPayload("person", "Person"),
    )
    assert CANARY._validate_lead(leaked, query=query, reader=None) == leaked


def test_failed_lead_bootstrap_does_not_dispatch_coordinator_or_worker(
    tmp_path: Path,
) -> None:
    CANARY._configure_budget_prompts()
    question = "Welche Person erhielt den Preis?  "
    query = SelectedQuery("de-58", "de", question, _sha(question))
    cache = LLMResponseCache(MemoryStore(), namespace="test-v1")
    retriever = FakeRetriever(query)
    calls: list[dict[str, object]] = []
    invalid_lead = {"unexpected": "malformed lead payload"}
    provider = _provider(
        [
            {"status": "no_relevant_facts", "facts": [], "unresolved_needs": []},
            invalid_lead,
            invalid_lead,
        ],
        calls,
    )
    dispatched: list[object] = []
    original = CANARY.budgeted.run_coordinated_qid

    def forbidden_dispatch(*_args: object, **_kwargs: object) -> None:
        dispatched.append(True)
        raise AssertionError("invalid lead must not dispatch coordinator")

    CANARY.budgeted.run_coordinated_qid = forbidden_dispatch
    try:
        outcome = CANARY.run_case(
            query,
            config=SimpleNamespace(),
            retriever=retriever,
            cache=cache,
            provider_call=provider,
            budget=CostBudget(CANARY.budgeted._finalization_reserve() + 0.50),
            run_dir=tmp_path,
            document_search=lambda *_args, **_kwargs: (),
        )
    finally:
        CANARY.budgeted.run_coordinated_qid = original

    assert not dispatched
    assert outcome.stop_reason == "ProviderResponseError"
    assert outcome.subresearchers == 0
    assert outcome.coordinator_steps == 0
    assert outcome.provider_calls == 3
    assert outcome.trace["coordinator"] == {"status": "not_dispatched"}


def test_bootstrap_abstention_is_typed_and_neutral(
    tmp_path: Path,
) -> None:
    question = "Welche Person erhielt den Preis?"
    query = SelectedQuery("de-58", "de", question, _sha(question))
    outcome = CANARY.run_case(
        query,
        config=SimpleNamespace(),
        retriever=FakeRetriever(query),
        cache=LLMResponseCache(MemoryStore(), namespace="terminal-placeholder"),
        provider_call=lambda _body: pytest.fail("tiny cap must deny before transport"),
        budget=CostBudget(0.00000001),
        run_dir=tmp_path,
        document_search=lambda *_args, **_kwargs: (),
    )

    summary = outcome.summary()
    assert outcome.stop_reason == "CostCapExceeded"
    assert summary["answer_present"] is False
    assert summary["answer_kind"] == "insufficient_evidence"
    assert outcome.trace["answer"]["answer"] == "Insufficient evidence."
    assert outcome.trace["answer"]["answer_kind"] == "insufficient_evidence"
    assert outcome.trace["answer"]["substantive_answer"] is None


def test_canary_summary_fails_closed_on_missing_answer_kind() -> None:
    outcome = CANARY.CanaryCase(
        qid="v21-canary",
        language="ru",
        question_sha256="q" * 64,
        evidence_status="supported",
        answer="A copied answer must not infer success.",
        searches=1,
        documents=1,
        provider_calls=1,
        cache_hits=0,
        cost_usd=0.0,
        subresearchers=0,
        coordinator_steps=0,
        stop_reason=None,
        trace={"answer": {"answer": "A copied answer must not infer success."}},
    )

    summary = outcome.summary()
    assert summary["answer_kind"] == "insufficient_evidence"
    assert summary["answer_present"] is False


def test_run_case_uses_native_initial_query_and_real_coordinator_boundary(
    tmp_path: Path,
) -> None:
    CANARY._configure_budget_prompts()
    question = "Welche Person erhielt den Preis?  "
    query = SelectedQuery("de-58", "de", question, _sha(question))
    retriever = FakeRetriever(query)
    cache = LLMResponseCache(MemoryStore(), namespace="test-v1")
    calls: list[dict[str, object]] = []
    CANARY._configure_budget_prompts()
    provider = _provider(
        [
            {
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
            },
            {
                "requirements": [
                    {
                        "requirement_id": "answer-target",
                        "need": "Return a corpus-grounded answer.",
                        "status": "missing",
                        "support_fact_ids": [],
                        "acceptance_condition": (
                            "A final answer cites validated corpus facts."
                        ),
                    }
                ],
                "rationale": "The bounded fixture has no worker need.",
            },
            {
                "decision": "finalize",
                "requirements": [
                    {
                        "requirement_id": "answer-target",
                        "need": "Return a corpus-grounded answer.",
                        "status": "missing",
                        "support_fact_ids": [],
                        "contradictions": [],
                    }
                ],
                "assignment": None,
                "rationale": "The bounded fixture has no worker need.",
            },
            {
                "answer": "Insufficient evidence.",
                "cited_fact_ids": [],
                "answer_kind": "insufficient_evidence",
            },
        ],
        calls,
    )
    outcome = CANARY.run_case(
        query,
        config=SimpleNamespace(),
        retriever=retriever,
        cache=cache,
        provider_call=provider,
        budget=CostBudget(CANARY.budgeted._finalization_reserve() + 0.50),
        run_dir=tmp_path,
        document_search=lambda *_args, **_kwargs: (),
    )
    assert retriever.seen[0].text == question
    assert retriever.seen[0].text_sha256 == _sha(question)
    assert outcome.evidence_status == "best_effort"
    assert outcome.searches == 1
    assert outcome.stop_reason is None
    assert calls


@pytest.mark.parametrize(
    "stop_stage",
    [
        None,
        "coordinator_plan_v2:1",
        "document_extraction:1",
        "coordinator_plan_v2:2",
        "coordinated_final_answer_v3:1",
        "late_failure",
        "coordinated_final_answer_v3:retry",
        "coordinated_final_answer_v3:transport",
        "coordinated_final_answer_v3:provenance",
        "document_extraction:transport",
        "coordinator_plan_v2:transport2",
        "coordinated_final_answer_v3:schema",
        "coordinated_final_answer_v3:domain",
    ],
)
def test_run_case_dispatches_one_need_scoped_worker_and_merges_validated_fact(
    tmp_path: Path,
    monkeypatch,
    stop_stage: str | None,
) -> None:
    CANARY._configure_budget_prompts()
    real_structured_call = CANARY.budgeted._structured_call
    stage_counts: dict[str, int] = {}

    def bounded_call(**kwargs):
        stage = kwargs["response_name"]
        stage_counts[stage] = stage_counts.get(stage, 0) + 1
        if stop_stage == "late_failure" and stage == "coordinated_final_answer_v3":
            raise RuntimeError("synthetic final transport failure")
        if stop_stage == f"{stage}:{stage_counts[stage]}":
            # Exercise actual admission, not an injected CostCapExceeded.
            budget = kwargs["cost_budget"]
            budget.cap_usd = budget.spent_usd + 0.00000001
        if stop_stage == f"{stage}:retry":
            original_provider = kwargs["provider_call"]

            def incomplete_first_attempt(body):
                raw, latency = original_provider(body)
                raw["choices"][0]["message"]["content"] = "{"
                budget = kwargs["cost_budget"]
                budget.cap_usd = budget.spent_usd + raw["usage"]["cost"] + 0.00000001
                return raw, latency

            kwargs["provider_call"] = incomplete_first_attempt
        return real_structured_call(**kwargs)

    monkeypatch.setattr(CANARY.budgeted, "_structured_call", bounded_call)
    question = "Welche Person erhielt den Preis?  "
    query = SelectedQuery("de-58", "de", question, _sha(question))
    retriever = FakeRetriever(query)
    worker_text = "Die Person erhielt den Moon Award."
    worker_fact_id = f"A1@de-58:{_sha(question)}S1D1F1"
    worker_passage = _passage("WP1", "DW1", worker_text)
    worker_document = CANARY.budgeted.CachedDocument(
        docid="DW1",
        source_locator="corpus:DW1",
        score=1.0,
        best_passage_id="WP1",
        passage_ids=("WP1",),
        passages=(worker_passage,),
        extraction_scope="full_corpus_runtime",
    )

    def document_search(_pool: object, text: str, **_kwargs: object):
        assert text == "award evidence source"
        return (worker_document,)

    cache = LLMResponseCache(MemoryStore(), namespace="test-v1")
    calls: list[dict[str, object]] = []
    provider = _provider(
        [
            {
                "status": "no_relevant_facts",
                "facts": [],
                "unresolved_needs": [
                    {
                        "need_id": "N1",
                        "need": "Identify the award name.",
                        "acceptance_condition": "A corpus quote names the award.",
                        "focused_query": "award evidence source",
                    }
                ],
            },
            {
                "requirements": [
                    {
                        "requirement_id": "answer-target",
                        "need": "Return a corpus-grounded answer.",
                        "status": "missing",
                        "support_fact_ids": [],
                        "acceptance_condition": (
                            "A final answer cites validated corpus facts."
                        ),
                    },
                    {
                        "requirement_id": "N1",
                        "need": "Identify the award name.",
                        "status": "missing",
                        "support_fact_ids": [],
                        "acceptance_condition": "A corpus quote names the award.",
                        "candidate_dispositions": [],
                    },
                ],
                "rationale": "The award requires one focused source lookup.",
            },
            {
                "decision": "delegate",
                "requirements": [
                    {
                        "requirement_id": "answer-target",
                        "need": "Return a corpus-grounded answer.",
                        "status": "missing",
                        "support_fact_ids": [],
                        "contradictions": [],
                        "candidate_dispositions": [],
                    },
                    {
                        "requirement_id": "N1",
                        "need": "Identify the award name.",
                        "status": "missing",
                        "support_fact_ids": [],
                        "contradictions": [],
                        "candidate_dispositions": [],
                    },
                ],
                "assignment": {
                    "assignment_id": "A1",
                    "parent_need_ids": ["N1"],
                    "need": "Find direct corpus evidence for the award name.",
                    "initial_query": "award evidence source",
                },
                "rationale": "N1 is the next unresolved need.",
            },
            {
                "facts": [
                    {
                        "fact_id": "F1",
                        "claim": "The award is the Moon Award.",
                        "exact_quote": worker_text,
                        "passage_handle": "P1",
                        "requirement_ids": ["N1"],
                        "candidate_handle": "candidate-a",
                        "candidate_disposition": "support",
                    }
                ],
                "requirement_updates": [],
            },
            {
                "status": "supported",
                "relevant_fact_ids": [worker_fact_id],
                "candidate_updates": [],
                "contradictions": [],
                "remaining_gap": "",
                "next_query": None,
                "closing_search_justification": None,
                "candidate_dispositions": [
                    {
                        "candidate_handle": "candidate-a",
                        "disposition": "support",
                        "fact_ids": [worker_fact_id],
                        "relationship_ids": [],
                    }
                ],
            },
            {
                "status": "supported",
                "accepted_fact_ids": [worker_fact_id],
                "candidate_updates": [],
                "candidate_rejections": [],
                "contradictions": [],
                "remaining_gap": None,
                "suggested_next_investigation": None,
                "candidate_fact_ids": [worker_fact_id],
                "candidate_dispositions": [
                    {
                        "candidate_handle": "candidate-a",
                        "disposition": "support",
                        "fact_ids": [worker_fact_id],
                        "relationship_ids": [],
                    }
                ],
            },
            {
                "decision": "finalize",
                "requirements": [
                    {
                        "requirement_id": "answer-target",
                        "need": "Return a corpus-grounded answer.",
                        "status": "missing",
                        "support_fact_ids": [],
                        "contradictions": [],
                    },
                    {
                        "requirement_id": "N1",
                        "need": "Identify the award name.",
                        "status": "supported",
                        "support_fact_ids": [worker_fact_id],
                        "contradictions": [],
                        "candidate_dispositions": [
                            {
                                "candidate_handle": "candidate-a",
                                "disposition": "support",
                                "fact_ids": [worker_fact_id],
                                "relationship_ids": [],
                            }
                        ],
                    },
                ],
                "assignment": None,
                "rationale": "The focused worker grounded N1.",
            },
            {
                "answer": "Moon Award",
                "cited_fact_ids": [worker_fact_id],
                "candidate_handles": ["candidate-a"],
                "answer_candidate_handle": "candidate-a",
            },
        ],
        calls,
    )
    underlying_provider = provider
    transport_counts: dict[str, int] = {}

    def provider(body):
        stage = body["response_format"]["json_schema"]["name"]
        if stage == "answer_grounding_audit_v1":
            return _provider(
                [
                    {
                        "value_support": "supported",
                        "identity_support": "supported",
                        "premise_fact_ids": [worker_fact_id],
                        "assumptions": [],
                        "rationale": "The quoted document explicitly names the award.",
                    }
                ],
                calls,
            )(body)
        transport_counts[stage] = transport_counts.get(stage, 0) + 1
        fail_transport = stop_stage == f"{stage}:transport" or (
            stop_stage == f"{stage}:transport2" and transport_counts[stage] == 2
        )
        if fail_transport:
            raise RuntimeError("synthetic provider HTTP failure")
        if stage == "coordinated_final_answer_v3" and stop_stage in {
            "document_extraction:transport",
            "coordinator_plan_v2:transport2",
        }:
            retained = stop_stage == "coordinator_plan_v2:transport2"
            return _provider(
                [
                    {
                        "answer": "Moon Award"
                        if retained
                        else "No supported award name was found.",
                        "cited_fact_ids": [worker_fact_id] if retained else [],
                        **(
                            {"answer_kind": "insufficient_evidence"}
                            if not retained
                            else {}
                        ),
                        **(
                            {
                                "candidate_handles": ["candidate-a"],
                                "answer_candidate_handle": "candidate-a",
                            }
                            if retained
                            else {}
                        ),
                    }
                ],
                calls,
            )(body)
        if stop_stage in {f"{stage}:schema", f"{stage}:domain"}:
            content = "{"
            if stop_stage.endswith(":domain"):
                content = json.dumps(
                    {
                        "answer": "UNSUPPORTED SYNTHETIC ANSWER",
                        "cited_fact_ids": ["UNKNOWN"],
                        **(
                            {"evidence_status": "supported", "unresolved": []}
                            if stage == "final_answer"
                            else {}
                        ),
                    }
                )
            return {
                "model": CANARY.budgeted.MODEL_ID,
                "provider": "OpenAI",
                "usage": {"prompt_tokens": 2, "completion_tokens": 2, "cost": 0.001},
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            }, 0.001
        raw, latency = underlying_provider(body)
        if stop_stage == f"{stage}:provenance":
            raw["model"] = "unexpected/model"
        return raw, latency

    CANARY._configure_budget_prompts()
    outcome = CANARY.run_case(
        query,
        config=SimpleNamespace(),
        retriever=retriever,
        cache=cache,
        provider_call=provider,
        budget=CostBudget(CANARY.budgeted._finalization_reserve() + 0.50),
        run_dir=tmp_path,
        document_search=document_search,
    )

    if stop_stage in {
        "document_extraction:transport",
        "coordinator_plan_v2:transport2",
    }:
        assert outcome.stop_reason is None
        assert (
            outcome.trace["coordinator_progress"]["research_stop_reason"]
            == "ProviderTransportError"
        )
        assert outcome.answer == (
            "Insufficient evidence."
        )
        assert outcome.trace["answer"]["answer_kind"] == "insufficient_evidence"
        assert tuple(outcome.trace["answer"]["cited_fact_ids"]) == ()
        assert outcome.subresearchers == 1
        assert outcome.searches == 2
        return

    if stop_stage is not None:
        response_failure = any(
            suffix in stop_stage for suffix in (":provenance", ":schema", ":domain")
        )
        expected_stop = (
            "ProviderProvenanceError"
            if ":provenance" in stop_stage
            else "ProviderTransportError"
            if ":transport" in stop_stage
            else "ProviderResponseError"
            if response_failure
            else "CostCapExceeded"
        )
        assert outcome.stop_reason is None
        if stop_stage in {
            "coordinator_plan_v2:1",
            "document_extraction:1",
            "coordinator_plan_v2:2",
        }:
            assert (
                outcome.trace["coordinator_progress"]["research_stop_reason"]
                == expected_stop
            )
        else:
            assert outcome.trace["coordinator_progress"].get(
                "research_stop_reason"
            ) is None
        completed_worker = stop_stage in {
            "coordinator_plan_v2:2",
            "coordinated_final_answer_v3:1",
            "late_failure",
            "coordinated_final_answer_v3:retry",
            "coordinated_final_answer_v3:transport",
            "coordinated_final_answer_v3:provenance",
            "coordinator_plan_v2:transport2",
            "coordinated_final_answer_v3:schema",
            "coordinated_final_answer_v3:domain",
        }
        worker_returned = completed_worker or stop_stage in {
            "document_extraction:1",
            "document_extraction:transport",
        }
        retained_worker_facts = completed_worker
        assert outcome.subresearchers == int(worker_returned)
        assert outcome.coordinator_steps == (
            0
            if stop_stage == "coordinator_plan_v2:1"
            else 2
            if stop_stage
            in {
                "coordinated_final_answer_v3:1",
                "late_failure",
                "coordinated_final_answer_v3:retry",
                "coordinated_final_answer_v3:transport",
                "coordinated_final_answer_v3:provenance",
                "coordinated_final_answer_v3:schema",
                "coordinated_final_answer_v3:domain",
            }
            else 1
        )
        assert outcome.searches == (1 if stop_stage == "coordinator_plan_v2:1" else 2)
        assert outcome.evidence_status != "supported"
        assert outcome.answer == "Insufficient evidence."
        assert outcome.trace["answer"]["answer_kind"] == "insufficient_evidence"
        assert tuple(outcome.trace["answer"]["cited_fact_ids"]) == ()
        assert "UNSUPPORTED SYNTHETIC ANSWER" not in outcome.answer
        assert "UNKNOWN" not in outcome.trace["answer"]["cited_fact_ids"]
        assert len(outcome.trace["evidence_packets"]) == int(worker_returned)
        assert len(outcome.trace["accepted_facts"]) == int(retained_worker_facts)
        return

    assert retriever.seen[0].text == question
    assert len(retriever.seen) == 1
    assert outcome.subresearchers == 1
    assert outcome.searches == 2
    assert outcome.evidence_status == "best_effort"
    assert outcome.answer == "Insufficient evidence."
    assert outcome.trace["answer"]["answer_kind"] == "insufficient_evidence"
    assert tuple(outcome.trace["answer"]["cited_fact_ids"]) == ()
    assert outcome.stop_reason is None
    assert outcome.provider_calls == 7
    assert all(
        call["response_format"]["json_schema"]["name"] != "final_answer"
        for call in calls
    )
    worker_request_bodies = calls[3:6]
    assert worker_request_bodies
    assert all(question in json.dumps(body) for body in worker_request_bodies)

    def forbid_provider(_body: object):
        raise AssertionError("valid cache replay must make no provider request")

    replay_budget = CostBudget(CANARY.budgeted._finalization_reserve() + 0.50)
    replay = CANARY.run_case(
        query,
        config=SimpleNamespace(),
        retriever=FakeRetriever(query),
        cache=cache,
        provider_call=forbid_provider,
        budget=replay_budget,
        run_dir=tmp_path / "replay",
        document_search=document_search,
    )
    assert replay.answer == outcome.answer
    assert replay.evidence_status == outcome.evidence_status
    assert replay.provider_calls == 0
    assert replay.cost_usd == 0
    assert replay_budget.spent_usd == 0
    assert replay.cache_hits > 0


def test_scoped_worker_cache_identity_keeps_cases_isolated(tmp_path: Path) -> None:
    CANARY._configure_budget_prompts()
    assignment = CANARY.budgeted.AssignmentPlan(
        "A1", ("N1",), "Find the award name.", "award evidence source"
    )
    passage = _passage("P1", "D1", "The Moon Award.")
    document = CANARY.budgeted.CachedDocument(
        docid="D1",
        source_locator="corpus:D1",
        score=1.0,
        best_passage_id="P1",
        passage_ids=("P1",),
        passages=(passage,),
    )
    requirement = CANARY.budgeted.OriginalRequirement(
        "N1", "Identify the award. Acceptance: A quote names it."
    )

    def make_pool(qid: str, question: str):
        return CANARY.budgeted.CachedPassagePool(
            qid=qid,
            question=question,
            question_sha256=_sha(question),
            original_query_verified=True,
            passages=(passage,),
            original_fact_ids=(),
            original_documents=(),
            original_facts=(),
            original_requirements=(requirement,),
            prior_searches=1,
        )

    def payloads(qid: str, question: str) -> list[dict[str, object]]:
        fact_id = f"A1@{qid}:{_sha(question)}S1D1F1"
        return [
            {
                "facts": [
                    {
                        "fact_id": "F1",
                        "claim": "The award is the Moon Award.",
                        "exact_quote": "The Moon Award.",
                        "passage_handle": "P1",
                        "requirement_ids": ["N1"],
                        "candidate_handle": "candidate-a",
                        "candidate_disposition": "support",
                    }
                ],
                "requirement_updates": [],
            },
            {
                "status": "supported",
                "relevant_fact_ids": [fact_id],
                "candidate_updates": [],
                "contradictions": [],
                "remaining_gap": "",
                "next_query": None,
                "closing_search_justification": None,
                "candidate_dispositions": [
                    {
                        "candidate_handle": "candidate-a",
                        "disposition": "support",
                        "fact_ids": [fact_id],
                        "relationship_ids": [],
                    }
                ],
            },
            {
                "status": "supported",
                "accepted_fact_ids": [fact_id],
                "candidate_updates": [],
                "candidate_rejections": [],
                "contradictions": [],
                "remaining_gap": None,
                "suggested_next_investigation": None,
                "candidate_fact_ids": [fact_id],
                "candidate_dispositions": [
                    {
                        "candidate_handle": "candidate-a",
                        "disposition": "support",
                        "fact_ids": [fact_id],
                        "relationship_ids": [],
                    }
                ],
            },
            {
                "answer": "The Moon Award.",
                "evidence_status": "supported",
                "cited_fact_ids": [fact_id],
                "unresolved": [],
                "candidate_handles": ["candidate-a"],
                "answer_candidate_handle": "candidate-a",
            },
        ]

    worker = CANARY._scoped_run_qid(CANARY.budgeted.run_qid)
    cache = LLMResponseCache(MemoryStore(), namespace="worker-identity-v1")
    question_a = "native question A"
    pool_a = make_pool("de-58", question_a)
    calls_a: list[dict[str, object]] = []
    first = worker(
        pool_a,
        run_dir=tmp_path / "first",
        cache=cache,
        provider_call=_provider(payloads("de-58", question_a), calls_a),
        cost_budget=CostBudget(0.50),
        assignment_override=assignment,
        document_search=lambda *_args, **_kwargs: (document,),
    )
    assert first.usage.provider_calls == 4
    assert first.assignment.assignment_id == "A1"
    assert first.packet.assignment_id == "A1"
    serialized_a = [json.dumps(body, sort_keys=True) for body in calls_a]
    assert all("de-58" in body and _sha(question_a) in body for body in serialized_a)
    assert all(question_a in body for body in serialized_a)

    replay = worker(
        pool_a,
        run_dir=tmp_path / "replay",
        cache=cache,
        provider_call=lambda _body: (_ for _ in ()).throw(
            AssertionError("same-case worker replay should hit cache")
        ),
        cost_budget=CostBudget(0.50),
        assignment_override=assignment,
        document_search=lambda *_args, **_kwargs: (document,),
    )
    assert replay.usage.provider_calls == 0
    assert replay.usage.cache_hits == 4

    question_b = "native question B"
    calls_b: list[dict[str, object]] = []
    second = worker(
        make_pool("hi-354", question_b),
        run_dir=tmp_path / "second",
        cache=cache,
        provider_call=_provider(payloads("hi-354", question_b), calls_b),
        cost_budget=CostBudget(0.50),
        assignment_override=assignment,
        document_search=lambda *_args, **_kwargs: (document,),
    )
    assert second.usage.provider_calls == 4
    assert len(calls_b) == 4
    assert all("hi-354" in json.dumps(body) for body in calls_b)


def test_dense_preflight_does_not_import_bm25s() -> None:
    root = Path(__file__).parents[1]
    code = """
import importlib.abc
import sys
class NoBM25(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'bm25s' or fullname.startswith('bm25s.'):
            raise ModuleNotFoundError('bm25s unavailable in pinned dense image')
sys.meta_path.insert(0, NoBM25())
from scripts import run_multilingual_team_canary as canary
raise SystemExit(canary.main(['--preflight']))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env={**os.environ, "PYTHONPATH": f"{root / 'src'}:{root}"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["status"] == "preflight_passed"


def test_no_proposal_replay_reports_cache_hits_without_final_generation(
    tmp_path, monkeypatch
):
    """Replay completed stages while the host resolves no valid proposal."""
    original_run_case = CANARY.run_case
    checked = []

    def run_and_check(*args, **kwargs):
        outcome = original_run_case(*args, **kwargs)
        if not checked:
            checked.append(True)

            def forbid_provider(_body):
                raise AssertionError("completed stages should replay from cache")

            with monkeypatch.context():
                failed = original_run_case(
                    *args,
                    **{
                        **kwargs,
                        "provider_call": forbid_provider,
                        "run_dir": tmp_path / "failed-replay",
                        "retriever": FakeRetriever(args[0]),
                    },
                )
            assert failed.stop_reason is None
            assert failed.subresearchers == 1
            assert failed.coordinator_steps == 2
            assert failed.cache_hits > 0
            assert failed.provider_calls == 0
            assert failed.cost_usd == 0
        return outcome

    monkeypatch.setattr(CANARY, "run_case", run_and_check)
    test_run_case_dispatches_one_need_scoped_worker_and_merges_validated_fact(
        tmp_path, monkeypatch, None
    )
    assert checked


@pytest.mark.parametrize("original, audit_hash", [(False, None), (True, "0" * 64)])
def test_initial_search_audit_must_match_native_query(tmp_path, original, audit_hash):
    query = SelectedQuery("de-58", "de", "Originalfrage", _sha("Originalfrage"))
    ranked = FakeRetriever(query).search(query)
    audit = msgspec.structs.replace(
        ranked.search_audit,
        original_query=original,
        query_sha256=audit_hash or query.text_sha256,
    )
    retriever = SimpleNamespace(
        search=lambda _query: replace(ranked, search_audit=audit)
    )
    with pytest.raises(ValueError, match="original native query"):
        CANARY.run_case(
            query,
            config=SimpleNamespace(),
            retriever=retriever,
            cache=LLMResponseCache(MemoryStore(), namespace="test-v1"),
            provider_call=lambda _body: pytest.fail("provider must not be reached"),
            budget=CostBudget(CANARY.budgeted._finalization_reserve() + 0.50),
            run_dir=tmp_path,
        )
