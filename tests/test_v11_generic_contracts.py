from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from mast_retrieval.subresearch import (
    CandidateDisposition,
    EvidencePacket,
    NativeNumericConstraint,
    NumericInterval,
    RequirementEvidence,
    ResearchUsage,
    merge_requirement_evidence,
    numeric_constraint_violations,
    numeric_interval_conflicts,
)
from mast_retrieval.types import Passage

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "v11_generic_contracts_runner",
    ROOT / "scripts/run_budgeted_subresearcher_trial.py",
)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)
CANARY_SPEC = importlib.util.spec_from_file_location(
    "v11_generic_contracts_canary",
    ROOT / "scripts/run_multilingual_team_canary.py",
)
assert CANARY_SPEC is not None and CANARY_SPEC.loader is not None
CANARY = importlib.util.module_from_spec(CANARY_SPEC)
sys.modules[CANARY_SPEC.name] = CANARY
CANARY_SPEC.loader.exec_module(CANARY)


def _canonical_facts(*fact_ids: str) -> dict[str, dict[str, object]]:
    return {
        fact_id: {
            "fact_id": fact_id,
            "claim": f"Claim {fact_id}",
            "exact_quote": f"Quote {fact_id}",
            "passage_id": f"passage-{fact_id}",
            "requirement_ids": ("R1",),
            "candidate_handle": None,
            "candidate_disposition": None,
            "relationship_ids": (),
            "deterministic_rejection": False,
            "basis": "unspecified",
            "assumptions": (),
            "rationale": "",
        }
        for fact_id in fact_ids
    }


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _pool() -> object:
    question = "Which person received the award between 1949 and 1959?"
    passage = Passage(
        passage_id="P1",
        docid="D1",
        ordinal=0,
        start_char=0,
        end_char=len("Candidate A received the award in 1954."),
        text="Candidate A received the award in 1954.",
        text_sha256=_sha("Candidate A received the award in 1954."),
    )
    requirement = RUNNER.OriginalRequirement(
        "R1",
        "Identify the award recipient.",
        "partial",
        ("F1",),
        "A source identifies the recipient and the date is within the native range.",
    )
    fact = RUNNER.OriginalFact(
        "F1",
        "Candidate A received the award in 1954.",
        "Candidate A received the award in 1954.",
        "P1",
        ("R1",),
    )
    return RUNNER.CachedPassagePool(
        qid="de-1",
        question=question,
        question_sha256=_sha(question),
        original_query_verified=True,
        passages=(passage,),
        original_fact_ids=("F1",),
        original_documents=("D1",),
        original_facts=(fact,),
        original_requirements=(requirement,),
        requested_output={"output_type": "person", "source_quote": "Which person"},
    )


def _packet(*, dispositions: tuple[CandidateDisposition, ...]) -> EvidencePacket:
    return EvidencePacket(
        assignment_id="A1",
        need="Identify the award recipient.",
        status="partial",
        attempted_queries=(),
        documents=(),
        accepted_fact_ids=("F1", "F2"),
        candidate_updates=("Candidate A remains possible.",),
        candidate_rejections=("Candidate B is outside the requested date range.",),
        contradictions=(),
        remaining_gap="The candidate identity needs confirmation.",
        suggested_next_investigation=None,
        suggested_strategy_justified=False,
        usage=ResearchUsage(),
        candidate_dispositions=dispositions,
    )


def test_candidate_disposition_prevents_rejected_fact_from_becoming_support() -> None:
    packet = _packet(
        dispositions=(
            CandidateDisposition("candidate-a", "support", ("F1",), ("same-person",)),
            CandidateDisposition("candidate-b", "reject", ("F2",), ("date-range",)),
        )
    )
    current = RequirementEvidence(
        "R1",
        "Identify the award recipient.",
        "missing",
        acceptance_condition="A source identifies the recipient.",
    )

    updated = merge_requirement_evidence(
        current,
        assignment_id="A1",
        packet=packet,
        canonical_facts=_canonical_facts("F1", "F2"),
    )

    assert updated.support_fact_ids == ("F1",)
    assert updated.candidate_rejections == packet.candidate_rejections
    assert updated.candidate_dispositions[1].disposition == "reject"


def test_candidate_facts_without_dispositions_do_not_become_support() -> None:
    packet = replace(
        _packet(dispositions=()),
        candidate_fact_ids=("F1", "F2"),
    )
    current = RequirementEvidence(
        "R1",
        "Identify the award recipient.",
        "missing",
        acceptance_condition="A source identifies the recipient.",
    )
    updated = merge_requirement_evidence(
        current,
        assignment_id="A1",
        packet=packet,
        canonical_facts=_canonical_facts("F1", "F2"),
    )
    assert updated.support_fact_ids == ()


def test_candidate_packet_requires_disposition_for_accepted_fact_when_present() -> None:
    packet = _packet(
        dispositions=(CandidateDisposition("candidate-a", "support", ("F1",), ()),)
    )
    with pytest.raises(ValueError, match="disposition|accepted"):
        RUNNER._validate_packet_synthesis(
            RUNNER.PacketSynthesis(
                status="partial",
                accepted_fact_ids=("F2",),
                candidate_updates=(),
                candidate_rejections=(),
                contradictions=(),
                remaining_gap="Candidate remains unresolved.",
                suggested_next_investigation=None,
                candidate_dispositions=packet.candidate_dispositions,
            ),
            relevant_fact_ids={"F1", "F2"},
        )


def test_packet_rows_and_final_prompt_retain_candidate_rejections() -> None:
    pool = _pool()
    packet = _packet(
        dispositions=(
            RUNNER.CandidateDispositionPayload("candidate-a", "support", ("F1",), ()),
            RUNNER.CandidateDispositionPayload(
                "candidate-b", "reject", ("F2",), ("date-range",)
            ),
        )
    )
    rows = RUNNER._packet_rows_for_lead((packet,))
    assert rows[0]["candidate_rejections"] == list(packet.candidate_rejections)
    prompt = RUNNER._coordinated_final_prompt(
        pool=pool,
        packets=(packet,),
        accepted_facts=(),
        requirement_ledger=(
            RequirementEvidence(
                "R1",
                "Identify the award recipient.",
                "partial",
                ("F1",),
                acceptance_condition="A source identifies the recipient.",
                candidate_rejections=packet.candidate_rejections,
                candidate_dispositions=(
                    CandidateDisposition("candidate-a", "support", ("F1",), ()),
                    CandidateDisposition(
                        "candidate-b", "reject", ("F2",), ("date-range",)
                    ),
                ),
            ),
        ),
    )
    view = json.loads(prompt)
    # Final projection keeps rejection text once in the authoritative ledger,
    # rather than duplicating it in packet transport history.
    assert view["requirement_evidence_ledger"][0]["candidate_rejections"] == list(
        packet.candidate_rejections
    )


def test_requirement_correction_invalidates_stale_support_and_keeps_audit() -> None:
    pool = _pool()
    ledger = RUNNER._initial_requirement_ledger(pool)
    correction = RUNNER.RequirementCorrectionPayload(
        requirement_id="R1",
        old_need="Identify the award recipient.",
        old_acceptance_condition=(
            "A source identifies the recipient and the date is within the native range."
        ),
        new_need="Identify the person requested by the native question.",
        new_acceptance_condition="A source directly identifies the requested person.",
        reason=(
            "The date was a native constraint, but the candidate interpretation "
            "was inferred."
        ),
        native_excerpt="Which person received the award",
        fact_ids=("F1",),
    )

    updated = RUNNER._apply_requirement_corrections(ledger, (correction,), pool=pool)

    row = updated[0]
    assert row.requirement_id == "R1"
    assert row.need == correction.new_need
    assert row.support_fact_ids == ()
    assert row.interpretation_history[0].old_need == correction.old_need
    assert row.candidate_rejections == ()
    assert pool.question == "Which person received the award between 1949 and 1959?"
    assert pool.requested_output == {
        "output_type": "person",
        "source_quote": "Which person",
    }


def test_correction_cannot_remove_explicit_native_constraint() -> None:
    pool = replace(
        _pool(),
        native_numeric_constraints=(
            NativeNumericConstraint(
                "native-founded-range",
                "between 1949 and 1959",
                "the institution",
                "founded-year",
                1949,
                1959,
                "year",
            ),
        ),
    )
    ledger = RUNNER._initial_requirement_ledger(pool)
    correction = RUNNER.RequirementCorrectionPayload(
        "R1",
        "Identify the award recipient.",
        "A source identifies the recipient and the date is within the native range.",
        "Identify the recipient before 1959.",
        "A source identifies the recipient before 1959.",
        "A shorter inferred condition is preferred.",
        "Which person received the award",
        ("F1",),
    )
    with pytest.raises(ValueError, match="native numeric constraints"):
        RUNNER._apply_requirement_corrections(ledger, (correction,), pool=pool)


def test_correction_resets_all_prior_support_even_with_subset_witness() -> None:
    pool = replace(_pool(), original_fact_ids=("F1", "F2"))
    ledger = (
        RequirementEvidence(
            "R1",
            "Identify the award recipient.",
            "supported",
            ("F1", "F2"),
            acceptance_condition=(
                "A source identifies the recipient and the date is within the "
                "native range."
            ),
        ),
    )
    correction = RUNNER.RequirementCorrectionPayload(
        "R1",
        "Identify the award recipient.",
        "A source identifies the recipient and the date is within the native range.",
        "Identify the person requested by the native question.",
        "A source directly identifies the requested person.",
        "The inferred acceptance condition changed.",
        "Which person received the award",
        ("F1",),
        ("F1",),
    )
    updated = RUNNER._apply_requirement_corrections(ledger, (correction,), pool=pool)
    assert updated[0].support_fact_ids == ()
    assert updated[0].status == "missing"


def test_lead_materializes_provisional_interpretations() -> None:
    payload = CANARY.LeadBootstrapPayload(
        requirements=(
            CANARY.LeadRequirementPayload(
                "answer-target",
                "Identify the requested person.",
                "missing",
                (),
                "A source identifies the person.",
            ),
        ),
        rationale="The lead interpretation is provisional.",
        requested_output=CANARY.RequestedOutputPayload("person", "Which person"),
    )
    materialized = CANARY._materialize_lead_requirements(payload)
    assert materialized[0].provisional is True
    assert materialized[0].interpretation_history == ()


def test_numeric_interval_conflict_is_typed_and_source_linked() -> None:
    facts = (
        {
            "fact_id": "F1854",
            "exact_quote": "The institution was founded in 1854.",
            "claim": "The institution was founded in 1854.",
            "numeric_value": 1854,
            "numeric_subject": "institution-a",
            "numeric_predicate": "founded-year",
            "numeric_unit": "year",
            "source_fact_id": "F1854",
        },
        {
            "fact_id": "F_RANGE",
            "exact_quote": (
                "The requested institution was founded between 1949 and 1959."
            ),
            "claim": "The requested institution was founded between 1949 and 1959.",
            "numeric_interval": NumericInterval(
                subject="institution-a",
                predicate="founded-year",
                lower=1949,
                upper=1959,
                unit="year",
                source_fact_id="F_RANGE",
            ),
        },
        {
            "fact_id": "F_OTHER",
            "exact_quote": "A different institution was founded in 1854.",
            "claim": "A different institution was founded in 1854.",
            "numeric_value": 1854,
            "numeric_subject": "institution-b",
            "numeric_predicate": "founded-year",
            "numeric_unit": "year",
            "source_fact_id": "F_OTHER",
        },
    )
    conflicts = numeric_interval_conflicts(facts)
    assert len(conflicts) == 1
    assert conflicts[0].fact_id_a == "F1854"
    assert conflicts[0].fact_id_b == "F_RANGE"


def test_numeric_checks_do_not_parse_free_text_or_join_unrelated_predicates() -> None:
    facts = (
        {
            "fact_id": "F1",
            "exact_quote": "Founded in 1854, expected 1949-1959.",
            "claim": "Founded in 1854, expected 1949-1959.",
        },
        {
            "fact_id": "F2",
            "exact_quote": "A value unrelated to the predicate.",
            "numeric_value": 1854,
            "numeric_subject": "same",
            "numeric_predicate": "published-year",
            "numeric_unit": "year",
            "source_fact_id": "F2",
        },
    )
    assert numeric_interval_conflicts(facts) == ()


def test_numeric_witness_accepts_unicode_decimal_and_rejects_unsupported_forms() -> (
    None
):
    def fact(quote: str) -> dict[str, object]:
        return {
            "fact_id": "F1854",
            "exact_quote": quote,
            "numeric_value": 1854,
            "numeric_subject": "institution-a",
            "numeric_predicate": "founded-year",
            "numeric_unit": "year",
            "source_fact_id": "F1854",
        }

    constraint = NativeNumericConstraint(
        "native-founded-range",
        "between 1949 and 1959",
        "institution-a",
        "founded-year",
        1949,
        1959,
        "year",
    )
    assert numeric_constraint_violations((fact("Founded in 1854."),), (constraint,))
    assert numeric_constraint_violations((fact("Founded in ١٨٥٤."),), (constraint,))
    assert not numeric_constraint_violations(
        (fact("Founded in -1854."),), (constraint,)
    )
    assert not numeric_constraint_violations(
        (fact("Founded in 1854.5."),), (constraint,)
    )


def test_native_numeric_bound_marks_candidate_failure_without_source_conflict() -> None:
    violations = numeric_constraint_violations(
        (
            {
                "fact_id": "F1854",
                "exact_quote": "The institution was founded in 1854.",
                "numeric_value": 1854,
                "numeric_subject": "institution-a",
                "numeric_predicate": "founded-year",
                "numeric_unit": "year",
                "source_fact_id": "F1854",
            },
        ),
        (
            NativeNumericConstraint(
                "native-founded-range",
                "between 1949 and 1959",
                "institution-a",
                "founded-year",
                1949,
                1959,
                "year",
            ),
        ),
    )
    assert len(violations) == 1
    assert violations[0].fact_id == "F1854"
    assert violations[0].constraint_id == "native-founded-range"


def test_native_numeric_constraint_id_binds_generic_subject_to_candidate() -> None:
    violations = numeric_constraint_violations(
        (
            {
                "fact_id": "F1854",
                "candidate_handle": "candidate-a",
                "exact_quote": "The institution was founded in 1854.",
                "numeric_interval": NumericInterval(
                    subject="Catholic University",
                    predicate="founded-year",
                    lower=1854,
                    upper=1854,
                    unit="year",
                    source_fact_id="F1854",
                    value=1854,
                    constraint_id="native-founded-range",
                ),
            },
        ),
        (
            NativeNumericConstraint(
                "native-founded-range",
                "between 1949 and 1959",
                "the institution",
                "founded-year",
                1949,
                1959,
                "year",
                "candidate-a",
            ),
        ),
    )
    assert [row.fact_id for row in violations] == ["F1854"]


def test_native_numeric_constraint_candidate_binding_blocks_other_candidate() -> None:
    violations = numeric_constraint_violations(
        (
            {
                "fact_id": "F1854",
                "candidate_handle": "candidate-b",
                "exact_quote": "The institution was founded in 1854.",
                "numeric_interval": NumericInterval(
                    subject="Catholic University",
                    predicate="founded-year",
                    lower=1854,
                    upper=1854,
                    unit="year",
                    source_fact_id="F1854",
                    value=1854,
                    constraint_id="native-founded-range",
                ),
            },
        ),
        (
            NativeNumericConstraint(
                "native-founded-range",
                "between 1949 and 1959",
                "the institution",
                "founded-year",
                1949,
                1959,
                "year",
                "candidate-a",
            ),
        ),
    )
    assert violations == ()


def test_extraction_keeps_candidate_metadata_separate_from_observation_text() -> None:
    payload = RUNNER.ExtractionPayload(
        facts=(
            RUNNER.FactPayload(
                "F1",
                "Candidate A is named.",
                "Candidate A",
                "P1",
                ("R1",),
                "candidate-a",
                "support",
                ("same-person",),
                RUNNER.NumericIntervalPayload(
                    "candidate-a",
                    "founded-year",
                    1949,
                    1959,
                    "year",
                    "F1",
                    1954,
                    "native-founded-range",
                ),
            ),
        ),
        requirement_updates=(),
    )
    validated = RUNNER._validate_extraction_payload(
        payload,
        requirement_ids={"R1"},
        passages={"P1": "Candidate A"},
        allowed_relationship_ids={"same-person"},
    )
    assert validated["facts"][0]["candidate_handle"] == "candidate-a"
    assert validated["facts"][0]["candidate_disposition"] == "support"
    assert validated["facts"][0]["numeric_interval"]["source_fact_id"] == "F1"
    assert validated["facts"][0]["numeric_interval"]["constraint_id"] == (
        "native-founded-range"
    )


def test_native_constraint_must_be_anchored_in_immutable_question() -> None:
    pool = _pool()
    invalid = replace(
        pool,
        native_numeric_constraints=(
            NativeNumericConstraint(
                "native-founded-range",
                "invented range",
                "the institution",
                "founded-year",
                1949,
                1959,
                "year",
            ),
        ),
    )
    with pytest.raises(ValueError, match="excerpt"):
        RUNNER._validate_native_numeric_constraints(invalid)


def test_final_citation_matches_selected_candidate() -> None:
    payload = RUNNER.CoordinatedAnswerPayload(
        answer="Candidate A",
        cited_fact_ids=("F1",),
        candidate_handles=("candidate-b",),
    )
    with pytest.raises(ValueError, match="candidate"):
        RUNNER._validate_coordinated_answer_payload(
            payload,
            allowed_fact_ids={"F1"},
            ledger_support_ids={"F1"},
            citation_required=True,
            fact_candidate_handles={"F1": {"candidate-a"}},
        )


def test_final_citation_cannot_union_unrelated_candidate_handles() -> None:
    payload = RUNNER.CoordinatedAnswerPayload(
        answer="Candidate A",
        cited_fact_ids=("F1",),
        candidate_handles=("candidate-a", "candidate-b"),
        answer_candidate_handle="candidate-a",
    )
    with pytest.raises(ValueError, match="one answer candidate"):
        RUNNER._validate_coordinated_answer_payload(
            payload,
            allowed_fact_ids={"F1"},
            ledger_support_ids={"F1"},
            citation_required=True,
            fact_candidate_handles={"F1": {"candidate-a"}},
        )


def test_final_view_candidate_mapping_excludes_rejected_observations() -> None:
    final_view = {
        "validated_original_facts": [
            {
                "fact_id": "F1",
                "candidate_handle": "candidate-a",
                "candidate_disposition": "support",
            },
            {
                "fact_id": "F2",
                "candidate_handle": "candidate-b",
                "candidate_disposition": "reject",
            },
        ],
        "accepted_new_fact_details": [],
        "requirement_evidence_ledger": [
            {
                "candidate_dispositions": [
                    {
                        "candidate_handle": "candidate-a",
                        "disposition": "support",
                        "fact_ids": ["F1"],
                    },
                    {
                        "candidate_handle": "candidate-b",
                        "disposition": "reject",
                        "fact_ids": ["F2"],
                    },
                ]
            }
        ],
    }
    assert RUNNER._fact_candidate_handles_from_final_view(final_view) == {
        "F1": {"candidate-a"}
    }
    assert (
        RUNNER._fact_candidate_handles_from_final_view(
            final_view,
            authoritative_candidate_dispositions=(
                CandidateDisposition("candidate-a", "reject", ("F1",)),
            ),
        )
        == {}
    )
