from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mast_retrieval.question_aware_reader import ReaderNeed
from mast_retrieval.rag import EvidenceBundle, EvidencePassage
from mast_retrieval.research.contracts import SearchAudit
from mast_retrieval.research.queries import SelectedQuery
from mast_retrieval.research.raw_retrieval import RankedEvidence
from mast_retrieval.types import Passage, ScoredPassage

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "v12_question_contract_canary", ROOT / "scripts/run_multilingual_team_canary.py"
)
assert SPEC is not None and SPEC.loader is not None
CANARY = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CANARY
SPEC.loader.exec_module(CANARY)


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _query(text: str = "Which person won in 2024?") -> SelectedQuery:
    return SelectedQuery("en-v12", "en", text, _sha(text))


def _payload(query: SelectedQuery, *, quote: str = "Which person"):
    return CANARY.LeadBootstrapPayload(
        requirements=(
            CANARY.LeadRequirementPayload(
                "answer-target",
                "Identify the requested person.",
                quote,
                "ambiguous",
                ("the winner", "the recipient"),
            ),
        ),
        rationale="The source phrase admits two compact readings.",
        requested_output=CANARY.RequestedOutputPayload("person", "Which person"),
    )


def test_lead_prompt_is_query_only_and_reader_independent() -> None:
    query = _query()
    first = CANARY._lead_prompt(query, None, None)
    second = CANARY._lead_prompt(
        query,
        SimpleNamespace(passages=(object(),)),
        SimpleNamespace(record=SimpleNamespace(unresolved_needs=(object(),))),
    )
    assert first == second
    assert "reader_needs" not in first
    assert "validated_compact_facts" not in first


def test_native_clause_is_exactly_anchored_and_offsets_are_host_derived() -> None:
    query = _query()
    rows = CANARY._question_interpretations(query, _payload(query))
    row = rows[0]
    assert query.text[row["start_offset"] : row["end_offset"]] == "Which person"
    assert row["source_quote"] == "Which person"
    assert row["interpretation_status"] == "ambiguous"

    invalid = CANARY.LeadBootstrapPayload(
        requirements=(
            CANARY.LeadRequirementPayload(
                "answer-target", "Identify the person.", "Which persons", "clear"
            ),
        ),
        rationale="Invalid quote fixture.",
        requested_output=CANARY.RequestedOutputPayload("person", "Which person"),
    )
    with pytest.raises(ValueError, match="exact substring"):
        CANARY._question_interpretations(query, invalid)


def test_uncovered_date_is_a_gap_and_not_an_automatic_constraint() -> None:
    query = _query()
    rows = CANARY._question_interpretations(query, _payload(query))
    gaps = CANARY._question_coverage_gaps(query, rows, ())
    assert any(
        row["kind"] == "numeric_literal" and row["text"] == "2024" for row in gaps
    )
    assert all(row["kind"] != "native_numeric_constraint" for row in gaps)


def test_alternatives_are_preserved_without_becoming_evidence_judgments() -> None:
    query = _query("Which person won the prize?")
    payload = _payload(query, quote="Which person")
    CANARY._validate_lead(payload, query=query, reader=None)
    materialized = CANARY._materialize_lead_requirements(payload)
    assert materialized[0].status == "missing"
    assert materialized[0].support_fact_ids == ()
    rows = CANARY._question_interpretations(query, payload)
    assert rows[0]["alternatives"] == ("the winner", "the recipient")


def test_reader_leads_are_separate_from_query_interpretations() -> None:
    question = "Which person won?"
    query = _query(question)
    passage = Passage(
        "P1", "D1", 0, 0, 19, "A source passage.", _sha("A source passage.")
    )
    scored = ScoredPassage(passage, score=1.0)
    ranked = RankedEvidence(
        qid=query.qid,
        question_sha256=query.text_sha256,
        retrieved_docids=("D1",),
        passages=(scored,),
        search_audit=SearchAudit(
            query_sha256=query.text_sha256,
            original_query=True,
            candidate_documents=1,
            candidate_passages=1,
            retrieved_docids=("D1",),
            latency_ms=1,
        ),
    )
    source = EvidenceBundle(
        schema="bundle-v1",
        qid=query.qid,
        language="en",
        question=question,
        question_sha256=query.text_sha256,
        retrieved_docids=("D1",),
        passages=(
            EvidencePassage("P1", "D1", "P1", passage.text, passage.text_sha256, 1.0),
        ),
    )
    reader = SimpleNamespace(
        record=SimpleNamespace(
            facts=(),
            unresolved_needs=(
                ReaderNeed(
                    "reader-need",
                    "Find the source person.",
                    "A quote names the person.",
                    "person source",
                ),
            ),
        )
    )
    lead_payload = CANARY.LeadBootstrapPayload(
        requirements=(
            CANARY.LeadRequirementPayload(
                "answer-target",
                "Identify the requested person.",
                "Which person",
                "clear",
            ),
        ),
        rationale="Query-only bootstrap.",
        requested_output=CANARY.RequestedOutputPayload("person", "Which person"),
    )
    interpretations = CANARY._question_interpretations(query, lead_payload)
    lead = CANARY.LeadBootstrap(
        requirements=CANARY._materialize_lead_requirements(lead_payload),
        fact_ids=(),
        cache_hit=False,
        provider_calls=0,
        cost_usd=0.0,
        requested_output={"output_type": "person", "source_quote": "Which person"},
        question_interpretations=interpretations,
        question_coverage_gaps=CANARY._question_coverage_gaps(
            query, interpretations, ()
        ),
    )
    pool = CANARY._build_pool(query, source, ranked, reader, lead)
    assert pool.question_interpretations[0]["requirement_id"] == "answer-target"
    assert pool.provisional_reader_leads[0]["need_id"] == "reader-need"
    assert all(
        "reader-need" not in row["requirement_id"]
        for row in pool.question_interpretations
    )


def test_fallback_preserves_full_native_question_as_uninterpreted() -> None:
    query = _query("Which person won in 2024?")
    lead = CANARY._fallback_lead(query, SimpleNamespace())
    assert lead.question_interpretations[0]["source_quote"] == query.text
    assert lead.question_interpretations[0]["interpretation_status"] == "uninterpreted"
    assert lead.question_coverage_gaps
    assert any(row["kind"] == "numeric_literal" for row in lead.question_coverage_gaps)


def test_missing_answer_target_is_materialized_from_validated_requested_output() -> (
    None
):
    query = _query("Which institution opened in 1954?")
    payload = CANARY.LeadBootstrapPayload(
        requirements=(
            CANARY.LeadRequirementPayload(
                "founding-period",
                "Check the founding year.",
                "1954",
                "clear",
            ),
        ),
        rationale="The compact response omitted the output target ID.",
        requested_output=CANARY.RequestedOutputPayload(
            "institution", "Which institution"
        ),
    )

    validated = CANARY._validate_lead(payload, query=query, reader=None)
    assert validated.requirements[0].requirement_id == "answer-target"
    assert validated.requirements[0].source_quote == "Which institution"
    materialized = CANARY._materialize_lead_requirements(validated)
    assert materialized[0].requirement_id == "answer-target"
    assert materialized[0].support_fact_ids == ()
    assert all(row.status == "missing" for row in materialized)


def test_host_target_counts_toward_requirement_limit() -> None:
    query = _query()
    payload = CANARY.LeadBootstrapPayload(
        requirements=tuple(
            CANARY.LeadRequirementPayload(
                f"clue-{index}", "Find the winner.", "won", "clear"
            )
            for index in range(CANARY.MAX_LEAD_REQUIREMENTS)
        ),
        rationale="Bound includes host materialization.",
        requested_output=CANARY.RequestedOutputPayload("person", "Which person"),
    )
    with pytest.raises(ValueError, match="too many"):
        CANARY._validate_lead(payload, query=query, reader=None)
