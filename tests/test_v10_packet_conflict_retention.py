"""Validated worker conflicts must survive packet normalization."""

from __future__ import annotations

import pytest

from test_budgeted_subresearcher_trial import RUNNER

CONFLICT = "Source A and source B disagree about the award."


def _packet(
    *,
    status: str,
    accepted_fact_ids: tuple[str, ...],
    contradictions: tuple[str, ...] = (),
    remaining_gap: str | None = None,
) -> object:
    return RUNNER.PacketSynthesis(
        status=status,
        accepted_fact_ids=accepted_fact_ids,
        candidate_updates=(),
        candidate_rejections=(),
        contradictions=contradictions,
        remaining_gap=remaining_gap,
        suggested_next_investigation=None,
    )


@pytest.mark.parametrize(
    ("status", "accepted_fact_ids", "remaining_gap"),
    (
        ("supported", ("F1",), None),
        ("partial", ("F1",), "The conflict remains unresolved."),
        ("missing", (), "The conflict remains unresolved."),
    ),
)
def test_validator_rejects_dropped_validated_conflict(
    status: str,
    accepted_fact_ids: tuple[str, ...],
    remaining_gap: str | None,
) -> None:
    with pytest.raises(ValueError, match="validated|contradiction"):
        RUNNER._validate_packet_synthesis(
            _packet(
                status=status,
                accepted_fact_ids=accepted_fact_ids,
                remaining_gap=remaining_gap,
            ),
            relevant_fact_ids={"F1"},
            allowed_contradictions={CONFLICT},
        )


@pytest.mark.parametrize(
    ("status", "accepted_fact_ids"),
    (("supported", ("F1",)), ("partial", ("F1",)), ("missing", ())),
)
def test_repair_carries_every_allowed_conflict_and_nonblank_gap(
    status: str,
    accepted_fact_ids: tuple[str, ...],
) -> None:
    repaired = RUNNER._repair_packet_synthesis(
        _packet(
            status=status,
            accepted_fact_ids=accepted_fact_ids,
            remaining_gap=None,
        ),
        relevant_fact_ids={"F1"},
        allowed_contradictions={CONFLICT},
    )

    assert repaired.contradictions == (CONFLICT,)
    assert repaired.status in {"partial", "contradicted"}
    assert repaired.remaining_gap and repaired.remaining_gap.strip()
    RUNNER._validate_packet_synthesis(
        repaired,
        relevant_fact_ids={"F1"},
        allowed_contradictions={CONFLICT},
    )


def test_validator_rejects_blank_gap_for_non_supported_packet() -> None:
    with pytest.raises(ValueError, match="remaining gap"):
        RUNNER._validate_packet_synthesis(
            _packet(
                status="partial",
                accepted_fact_ids=("F1",),
                remaining_gap="   ",
            ),
            relevant_fact_ids={"F1"},
            allowed_contradictions=set(),
        )
