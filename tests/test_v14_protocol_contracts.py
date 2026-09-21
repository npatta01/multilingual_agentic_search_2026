from __future__ import annotations

import pytest

from test_budgeted_subresearcher_trial import RUNNER, _runtime_pool


def _assessment(
    *,
    requirement_id: str = "R1",
    need: str = "Find the funding award.",
    support_fact_ids: tuple[str, ...] = ("D0F1",),
    candidate_dispositions: tuple[object, ...] | None = None,
) -> object:
    if candidate_dispositions is None:
        candidate_dispositions = (
            RUNNER.CandidateDispositionPayload(
                "candidate-a", "support", support_fact_ids, ()
            ),
        )
    return RUNNER.RequirementAssessmentPayload(
        requirement_id,
        need,
        "partial",
        support_fact_ids,
        (),
        candidate_dispositions,
    )


def test_requirement_id_selects_canonical_need_when_model_echo_is_paraphrased() -> None:
    pool = _runtime_pool()
    normalized = RUNNER._validate_requirement_assessments(
        (
            _assessment(
                need="Locate the award that financed the paper.",
            ),
        ),
        current_ledger=RUNNER._initial_requirement_ledger(pool),
        pool=pool,
    )

    assert normalized[0].need == "Find the funding award."


@pytest.mark.parametrize(
    "assessments",
    (
        (_assessment(requirement_id="unknown"),),
        (),
    ),
)
def test_requirement_assessment_ids_and_coverage_remain_strict(assessments) -> None:
    pool = _runtime_pool()
    with pytest.raises(ValueError, match="requirement|exactly once|IDs"):
        RUNNER._validate_requirement_assessments(
            assessments,
            current_ledger=RUNNER._initial_requirement_ledger(pool),
            pool=pool,
        )


def test_requirement_assessment_grounding_remains_strict() -> None:
    pool = _runtime_pool()
    invalid = _assessment(
        support_fact_ids=("unknown-fact",),
        candidate_dispositions=(
            RUNNER.CandidateDispositionPayload(
                "candidate-a", "support", ("unknown-fact",), ()
            ),
        ),
    )

    with pytest.raises(ValueError, match="unknown|grounded|candidate"):
        RUNNER._validate_requirement_assessments(
            (invalid,),
            current_ledger=RUNNER._initial_requirement_ledger(pool),
            pool=pool,
        )


def test_factual_answer_requires_citation_even_without_support() -> None:
    payload = RUNNER.CoordinatedAnswerPayload(
        answer="Synthetic Unsupported University",
        cited_fact_ids=(),
    )

    with pytest.raises(ValueError, match="citation"):
        RUNNER._validate_coordinated_answer_payload(
            payload,
            allowed_fact_ids=set(),
            ledger_support_ids=set(),
            citation_required=False,
            fact_candidate_handles={},
        )


def test_explicit_abstention_is_the_only_uncited_final_answer() -> None:
    payload = RUNNER.CoordinatedAnswerPayload(
        answer="The available evidence is insufficient.",
        cited_fact_ids=(),
        answer_kind="insufficient_evidence",
    )

    assert (
        RUNNER._validate_coordinated_answer_payload(
            payload,
            allowed_fact_ids=set(),
            ledger_support_ids=set(),
            citation_required=False,
            fact_candidate_handles={},
        )
        == payload
    )


def test_prompts_forbid_new_conflicts_and_final_revisions() -> None:
    assert "exact multiword quote" not in RUNNER._COORDINATOR_SYSTEM
    assert "do not create a new contradiction" in RUNNER._COORDINATOR_SYSTEM.lower()
    assert "revises_prior" not in RUNNER._COORDINATED_FINAL_SYSTEM
    assert "cannot revise" in RUNNER._COORDINATED_FINAL_SYSTEM
