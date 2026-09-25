from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from mast_retrieval.types import Passage

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "v14_compact_coordinator_runner",
    ROOT / "scripts/run_budgeted_subresearcher_trial.py",
)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _pool():
    question = "Which person received the award?"
    passage = Passage(
        passage_id="P1",
        docid="D1",
        ordinal=0,
        start_char=0,
        end_char=len("Candidate A"),
        text="Candidate A",
        text_sha256=_sha("Candidate A"),
    )
    return RUNNER.CachedPassagePool(
        qid="en-v14",
        question=question,
        question_sha256=_sha(question),
        original_query_verified=True,
        passages=(passage,),
        original_fact_ids=("F1",),
        original_documents=("D1",),
        original_facts=(
            RUNNER.OriginalFact(
                fact_id="F1",
                claim="Candidate A received the award.",
                exact_quote="Candidate A",
                passage_id="P1",
                requirement_ids=("R1",),
            ),
        ),
        original_requirements=(
            RUNNER.OriginalRequirement(
                requirement_id="R1",
                need="Find the candidate.",
                acceptance_condition="A quote names the candidate.",
            ),
        ),
    )


def _wire(rows, *, corrections=()):
    return RUNNER.CoordinatorPlanWire(
        decision="finalize",
        requirements=tuple(rows),
        assignment=None,
        rationale="Keep the bounded evidence assessment explicit.",
        corrections=tuple(corrections),
    )


def _validate(wire, *, current_ledger=None):
    pool = _pool()
    return RUNNER._validate_model_coordinator_plan(
        wire,
        fact_handles=RUNNER._coordinator_fact_handle_map(pool),
        pool=pool,
        current_ledger=(
            RUNNER._initial_requirement_ledger(pool)
            if current_ledger is None
            else current_ledger
        ),
        attempted_queries=set(),
        used_assignment_ids=set(),
        researched_requirement_ids=set(),
    )


def _support(handle: str, *, basis="direct", assumptions=(), rationale=""):
    return RUNNER.CandidateDispositionPayload(
        candidate_handle="candidate-a",
        disposition="support",
        fact_ids=(handle,),
        relationship_ids=(),
        basis=basis,
        assumptions=tuple(assumptions),
        rationale=rationale,
    )


def test_wire_schema_omits_host_owned_requirement_fields() -> None:
    schema = RUNNER._rooted_json_schema(RUNNER.CoordinatorPlanWire)
    row_name = schema["properties"]["requirements"]["items"]["$ref"].rsplit("/", 1)[-1]
    row_schema = schema["$defs"][row_name]
    fields = set(row_schema["properties"])
    assert fields == {"requirement_id", "status", "candidate_dispositions"}
    assert "need" not in json.dumps(row_schema)
    assert "support_fact_ids" not in json.dumps(row_schema)
    assert "contradictions" not in json.dumps(row_schema)


@pytest.mark.parametrize(
    ("status", "expected"),
    [("supported", "supported"), ("partial", "partial"), ("missing", "missing")],
)
def test_wire_status_is_advisory_and_support_is_explicit(status, expected) -> None:
    pool = _pool()
    handle = RUNNER._coordinator_fact_handle_map(pool).fact_handles[0]
    result = _validate(
        _wire(
            (
                RUNNER.CoordinatorRequirementAssessmentWire(
                    "R1", status, (_support(handle),)
                ),
            )
        )
    )
    assert result.requirements[0].status == expected
    assert result.requirements[0].support_fact_ids == ("F1",)


def test_fresh_wire_contradiction_cannot_invent_host_marker() -> None:
    pool = _pool()
    handle = RUNNER._coordinator_fact_handle_map(pool).fact_handles[0]
    with pytest.raises(ValueError, match="validated contradiction"):
        _validate(
            _wire(
                (
                    RUNNER.CoordinatorRequirementAssessmentWire(
                        "R1", "contradicted", (_support(handle),)
                    ),
                )
            )
        )


def test_sentinel_only_ledger_contradiction_does_not_authorize_wire_status() -> None:
    pool = _pool()
    handle = RUNNER._coordinator_fact_handle_map(pool).fact_handles[0]
    current = RUNNER.RequirementEvidence(
        requirement_id="R1",
        need="Find the candidate.",
        status="contradicted",
    )
    assert current.contradictions == (
        "Unresolved contradiction (details unavailable).",
    )
    with pytest.raises(ValueError, match="validated contradiction"):
        _validate(
            _wire(
                (
                    RUNNER.CoordinatorRequirementAssessmentWire(
                        "R1", "contradicted", (_support(handle),)
                    ),
                )
            ),
            current_ledger=(current,),
        )


def test_uncertain_candidate_judgment_never_becomes_support() -> None:
    pool = _pool()
    handle = RUNNER._coordinator_fact_handle_map(pool).fact_handles[0]
    uncertain = RUNNER.CandidateDispositionPayload(
        "candidate-a",
        "uncertain",
        (handle,),
        (),
        "inferred",
        ("The role remains unresolved.",),
        "The quote does not identify the requested role.",
    )
    result = _validate(
        _wire(
            (
                RUNNER.CoordinatorRequirementAssessmentWire(
                    "R1", "supported", (uncertain,)
                ),
            )
        )
    )
    assert result.requirements[0].status == "missing"
    assert result.requirements[0].support_fact_ids == ()
    assert result.requirements[0].candidate_dispositions[0].disposition == "uncertain"


def test_unknown_fact_alias_is_rejected_without_guessing() -> None:
    unknown = _support("fh_unknown")
    with pytest.raises(ValueError, match="invalid identifiers"):
        _validate(
            _wire(
                (
                    RUNNER.CoordinatorRequirementAssessmentWire(
                        "R1", "supported", (unknown,)
                    ),
                )
            )
        )


def test_inherited_conflict_survives_compact_normalization() -> None:
    current = RUNNER.RequirementEvidence(
        requirement_id="R1",
        need="Find the candidate.",
        status="partial",
        contradictions=("Sources disagree about the candidate.",),
        acceptance_condition="A quote names the candidate.",
    )
    pool = _pool()
    handle = RUNNER._coordinator_fact_handle_map(pool).fact_handles[0]
    result = _validate(
        _wire(
            (
                RUNNER.CoordinatorRequirementAssessmentWire(
                    "R1", "supported", (_support(handle),)
                ),
            )
        ),
        current_ledger=(current,),
    )
    assert result.requirements[0].status == "partial"
    assert result.requirements[0].contradictions == current.contradictions


def test_duplicate_unknown_and_incomplete_requirement_ids_are_rejected() -> None:
    duplicate = _wire(
        (
            RUNNER.CoordinatorRequirementAssessmentWire("R1", "missing"),
            RUNNER.CoordinatorRequirementAssessmentWire("R1", "partial"),
        )
    )
    with pytest.raises(ValueError, match="duplicated"):
        _validate(duplicate)
    with pytest.raises(ValueError, match="unknown"):
        _validate(
            _wire((RUNNER.CoordinatorRequirementAssessmentWire("NOPE", "missing"),))
        )
    with pytest.raises(ValueError, match="incomplete"):
        _validate(_wire(()))


def test_correction_fact_alias_is_decoded_before_host_validation() -> None:
    pool = _pool()
    handle = RUNNER._coordinator_fact_handle_map(pool).fact_handles[0]
    correction = RUNNER.RequirementCorrectionPayload(
        requirement_id="R1",
        old_need="Find the candidate.",
        old_acceptance_condition="A quote names the candidate.",
        new_need="Find the named person.",
        new_acceptance_condition="A quote names the requested person.",
        reason="The prior interpretation was too broad.",
        native_excerpt="Which person",
        fact_ids=(handle,),
    )
    result = _validate(
        _wire(
            (RUNNER.CoordinatorRequirementAssessmentWire("R1", "missing"),),
            corrections=(correction,),
        )
    )
    assert result.corrections[0].fact_ids == ("F1",)


def test_basis_downgrade_audit_keeps_colliding_judgments_distinct() -> None:
    pool = _pool()
    handle = RUNNER._coordinator_fact_handle_map(pool).fact_handles[0]
    direct_with_assumption = _support(
        handle,
        basis="direct",
        assumptions=("The quote's role link is unresolved.",),
        rationale="The quote is direct, but its role is inferred.",
    )
    inferred = _support(
        handle,
        basis="inferred",
        assumptions=("The candidate identity still needs confirmation.",),
        rationale="A separate inference remains tentative.",
    )
    wire = _wire(
        (
            RUNNER.CoordinatorRequirementAssessmentWire(
                "R1", "supported", (direct_with_assumption, inferred)
            ),
        )
    )
    normalized = _validate(wire)
    audit = RUNNER._coordinator_normalization_audit(
        wire,
        normalized,
        RUNNER._coordinator_fact_handle_map(pool),
    )
    assert len(normalized.requirements[0].candidate_dispositions) == 2
    assert len(audit["basis_downgrades"]) == 1
    downgrade = audit["basis_downgrades"][0]
    assert downgrade["original_basis"] == "direct"
    assert downgrade["normalized_basis"] == "inferred"
    assert downgrade["assumption_count"] == 1
    assert downgrade["has_rationale"] is True


def test_identical_requirement_rows_collapse_with_audit():
    pool = _pool()
    handles = RUNNER._coordinator_fact_handle_map(pool)
    row = RUNNER.CoordinatorRequirementAssessmentWire("R1", "missing", ())
    wire = _wire((row, row))
    normalized = _validate(wire)
    assert len(normalized.requirements) == 1
    audit = RUNNER._coordinator_normalization_audit(wire, normalized, handles=handles)
    assert audit["identical_requirement_rows_removed"] == 1
