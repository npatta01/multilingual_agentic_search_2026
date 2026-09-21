from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mast_retrieval.rag import build_evidence_bundle
from mast_retrieval.research.contracts import SearchAudit
from mast_retrieval.research.queries import SelectedQuery
from mast_retrieval.research.raw_retrieval import RankedEvidence
from mast_retrieval.types import Passage, ScoredPassage

_ROOT = Path(__file__).parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "multilingual_team_canary_v9_question_contract",
    _ROOT / "scripts/run_multilingual_team_canary.py",
)
assert _SPEC is not None and _SPEC.loader is not None
CANARY = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = CANARY
_SPEC.loader.exec_module(CANARY)


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _query() -> SelectedQuery:
    question = "Welcher Track ist auf dem Album von Ada?"
    return SelectedQuery("de-1110", "de", question, _sha(question))


def _payload(
    *,
    output_type: str = "track title",
    source_quote: str = "Welcher Track",
    target_status: str = "missing",
    target_support_fact_ids: tuple[str, ...] = (),
    target_acceptance: str = "A corpus quote names the requested output.",
) -> object:
    return CANARY.LeadBootstrapPayload(
        requirements=(
            CANARY.LeadRequirementPayload(
                "answer-target",
                "Identify the album containing the candidate.",
                source_quote,
                "ambiguous" if target_status != "missing" else "clear",
                ("album",) if target_status != "missing" else (),
            ),
            CANARY.LeadRequirementPayload(
                "candidate",
                "Keep the candidate album hypothesis in evidence.",
                "Album",
                "ambiguous",
                ("record",),
            ),
        ),
        rationale="The target and candidate hypothesis are separate.",
        requested_output=CANARY.RequestedOutputPayload(output_type, source_quote),
    )


def _reader_without_needs() -> SimpleNamespace:
    return SimpleNamespace(record=SimpleNamespace(unresolved_needs=(), facts=()))


def _pool() -> object:
    query = _query()
    passage = Passage(
        passage_id="P1",
        docid="D1",
        ordinal=0,
        start_char=0,
        end_char=len("The candidate album is Moon."),
        text="The candidate album is Moon.",
        text_sha256=_sha("The candidate album is Moon."),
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
    source = build_evidence_bundle(
        qid=query.qid,
        language=query.language,
        question=query.text,
        retrieved_docids=("D1",),
        reranked_passages=(scored,),
        passage_limit=1,
    )
    payload = _payload()
    interpretations = CANARY._question_interpretations(query, payload)
    lead = CANARY.LeadBootstrap(
        requirements=CANARY._materialize_lead_requirements(payload),
        fact_ids=(),
        cache_hit=False,
        provider_calls=1,
        cost_usd=0.001,
        requested_output={
            "output_type": "track title",
            "source_quote": "Welcher Track",
        },
        question_interpretations=interpretations,
        question_coverage_gaps=CANARY._question_coverage_gaps(
            query, interpretations, ()
        ),
    )
    pool = CANARY._build_pool(query, source, ranked, None, lead)
    candidate = CANARY.budgeted.OriginalFact(
        fact_id="F-candidate",
        claim="The candidate album is Moon.",
        exact_quote="The candidate album is Moon.",
        passage_id="P1",
        requirement_ids=("candidate",),
    )
    return CANARY.replace(
        pool,
        original_fact_ids=(candidate.fact_id,),
        original_facts=(candidate,),
    )


def test_requested_output_quote_is_verbatim_source_question_text() -> None:
    query = _query()
    payload = _payload()

    validated = CANARY._validate_lead(
        payload, query=query, reader=_reader_without_needs()
    )
    assert validated.requested_output.output_type == "track title"
    assert validated.requested_output.source_quote == "Welcher Track"

    fabricated = _payload(source_quote="A fabricated clue")
    with pytest.raises(ValueError, match="source_quote"):
        CANARY._validate_lead(fabricated, query=query, reader=_reader_without_needs())


def test_answer_target_is_derived_from_requested_output_not_reader_candidate() -> None:
    payload = _payload()
    materialized = CANARY._materialize_lead_requirements(payload)
    target = next(row for row in materialized if row.requirement_id == "answer-target")

    assert "track title" in target.need
    assert "Welcher Track" in target.need
    assert "album" not in target.need.casefold()


def test_answer_target_reassesses_stale_candidate_support_and_acceptance() -> None:
    payload = _payload(
        target_status="supported",
        target_support_fact_ids=("F-album",),
        target_acceptance="A quote names the candidate album.",
    )
    reader = SimpleNamespace(
        record=SimpleNamespace(
            unresolved_needs=(),
            facts=(SimpleNamespace(evidence_id="F-album"),),
        )
    )
    validated = CANARY._validate_lead(payload, query=_query(), reader=reader)
    target = next(
        row
        for row in CANARY._materialize_lead_requirements(validated)
        if row.requirement_id == "answer-target"
    )

    assert target.status == "missing"
    assert target.support_fact_ids == ()
    assert "Welcher Track" in target.acceptance_condition


def test_bootstrap_interpretations_are_unassessed_until_worker_evidence() -> None:
    payload = CANARY.LeadBootstrapPayload(
        requirements=(
            CANARY.LeadRequirementPayload(
                "answer-target",
                "Identify the album containing the candidate.",
                "Welcher Track",
                "clear",
            ),
            CANARY.LeadRequirementPayload(
                "candidate-supported",
                "Check the candidate album hypothesis.",
                "Album",
                "ambiguous",
                ("record",),
            ),
            CANARY.LeadRequirementPayload(
                "candidate-missing",
                "Check the missing candidate hypothesis.",
                "von Ada",
                "uninterpreted",
            ),
        ),
        rationale="Bootstrap has no validated conflict record.",
        requested_output=CANARY.RequestedOutputPayload("track title", "Welcher Track"),
    )
    reader = SimpleNamespace(
        record=SimpleNamespace(
            unresolved_needs=(),
            facts=(SimpleNamespace(evidence_id="F-candidate"),),
        )
    )

    validated = CANARY._validate_lead(payload, query=_query(), reader=reader)
    materialized = CANARY._materialize_lead_requirements(validated)
    rows = {row.requirement_id: row for row in materialized}

    assert rows["candidate-supported"].status == "missing"
    assert rows["candidate-supported"].support_fact_ids == ()
    assert rows["candidate-missing"].status == "missing"
    assert rows["candidate-missing"].support_fact_ids == ()


def test_requested_output_survives_pool_handoff_and_candidate_stays_evidence() -> None:
    pool = _pool()

    assert pool.requested_output == {
        "output_type": "track title",
        "source_quote": "Welcher Track",
    }
    assert pool.question == _query().text
    assert pool.question_sha256 == _query().text_sha256
    assert pool.original_facts[0].claim == "The candidate album is Moon."
    target = next(
        row
        for row in pool.original_requirements
        if row.requirement_id == "answer-target"
    )
    assert "album" not in target.need.casefold()


def test_worker_scope_preserves_native_identity_and_filters_unrelated_facts() -> None:
    pool = _pool()
    assignment = CANARY.budgeted.AssignmentPlan(
        "A1",
        ("candidate",),
        "Investigate the native question and the candidate album.",
        "native question candidate album evidence",
    )
    unrelated = CANARY.budgeted.OriginalRequirement(
        "unrelated", "Find the release date."
    )
    unrelated_fact = CANARY.budgeted.OriginalFact(
        "F-unrelated", "A release date", "release date", "P1", ("unrelated",)
    )
    pool = CANARY.replace(
        pool,
        original_requirements=(*pool.original_requirements, unrelated),
        original_fact_ids=("F-unrelated",),
        original_facts=(unrelated_fact,),
    )
    observed: list[object] = []

    def original(scoped: object, **_kwargs: object) -> str:
        observed.append(scoped)
        return "ok"

    assert (
        CANARY._scoped_run_qid(original)(pool, assignment_override=assignment) == "ok"
    )
    scoped = observed[0]
    assert scoped.question == pool.question
    assert scoped.question_sha256 == pool.question_sha256
    assert tuple(row.requirement_id for row in scoped.original_requirements) == (
        "candidate",
    )
    assert scoped.original_facts == ()
    assert scoped.requested_output == pool.requested_output


def test_worker_assignment_with_native_question_is_allowed_as_context() -> None:
    pool = _pool()
    assignment = CANARY.budgeted.AssignmentPlan(
        "A1",
        ("candidate",),
        pool.question,
        pool.question,
    )

    observed: list[object] = []

    def original(scoped: object, **_kwargs: object) -> str:
        observed.append(scoped)
        return "ok"

    assert (
        CANARY._scoped_run_qid(original)(pool, assignment_override=assignment) == "ok"
    )
    assert observed[0].question == pool.question
    assert observed[0].question_sha256 == pool.question_sha256
