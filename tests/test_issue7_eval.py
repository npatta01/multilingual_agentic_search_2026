from __future__ import annotations

import hashlib

import pytest

from mast_retrieval.issue7_eval import (
    equalize_candidate_pools,
    filter_planned_searches,
    fuse_document_rankings,
    judge_agreement,
    ndcg_at_k,
    paired_bootstrap_interval,
    precision_at_k,
    rank_passages,
    select_stratified_qids,
)
from mast_retrieval.types import Passage, RankedDocument, ScoredPassage


def _passage(passage_id: str, docid: str, score: float) -> ScoredPassage:
    text = f"text for {passage_id}"
    return ScoredPassage(
        passage=Passage(
            passage_id=passage_id,
            docid=docid,
            ordinal=0,
            start_char=0,
            end_char=len(text),
            text=text,
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        ),
        score=score,
    )


def _document(docid: str, score: float, *passages: ScoredPassage) -> RankedDocument:
    return RankedDocument(docid=docid, score=score, passages=tuple(passages))


def test_stratified_sample_is_seeded_and_excludes_prompt_development_qids() -> None:
    labels = {
        "a1": "original",
        "a2": "original",
        "a3": "original",
        "b1": "planned",
        "b2": "planned",
        "b3": "planned",
        "b4": "planned",
    }

    selected = select_stratified_qids(
        labels,
        excluded={"a1", "b1"},
        allocations={"original": 1, "planned": 2},
        seed=17,
    )

    assert selected == ("a3", "b3", "b4")
    assert not set(selected) & {"a1", "b1"}


def test_plan_filter_removes_only_normalized_duplicates_and_specific_guesses() -> None:
    original = "Which 1998 treaty involved Alice Smith?"

    result = filter_planned_searches(
        original,
        (
            " Which 1998 treaty involved Alice Smith! ",
            "Evidence about Alice Smith and the 1998 treaty.",
            "Evidence about Alice Smith and the 2001 treaty.",
            "Evidence about Alice Smith and the Treaty of Rome.",
            "A separate description of the treaty's historical effects.",
        ),
    )

    assert result.accepted == (
        "Evidence about Alice Smith and the 1998 treaty.",
        "A separate description of the treaty's historical effects.",
    )
    assert [item.reason for item in result.rejected] == [
        "duplicates_original",
        "introduced_number",
        "introduced_specific_identity",
    ]


def test_document_rrf_keeps_two_passages_by_reciprocal_passage_rank() -> None:
    lanes = (
        (
            _document(
                "d1",
                0.9,
                _passage("p1", "d1", 0.9),
                _passage("p2", "d1", 0.6),
            ),
            _document("d2", 0.8, _passage("p3", "d2", 0.8)),
        ),
        (
            _document(
                "d2",
                0.95,
                _passage("p4", "d2", 0.95),
                _passage("p3", "d2", 0.7),
            ),
            _document("d1", 0.85, _passage("p2", "d1", 0.85)),
        ),
    )

    fused = fuse_document_rankings(
        lanes,
        rank_constant=60,
        top_documents=2,
        passages_per_document=2,
    )

    assert [item.docid for item in fused] == ["d1", "d2"]
    assert [item.passage.passage_id for item in fused[0].passages] == ["p2", "p1"]
    assert [item.passage.passage_id for item in fused[1].passages] == ["p3", "p4"]


def test_equal_candidate_budget_uses_each_arms_existing_order() -> None:
    baseline = tuple(
        _passage(f"a{index}", f"da{index}", 1 - index / 10)
        for index in range(4)
    )
    treatment = tuple(
        _passage(f"b{index}", f"db{index}", 1 - index / 10)
        for index in range(3)
    )

    equalized = equalize_candidate_pools(baseline, treatment, limit=200)

    assert [item.passage.passage_id for item in equalized.baseline] == [
        "a0",
        "a1",
        "a2",
    ]
    assert [item.passage.passage_id for item in equalized.treatment] == [
        "b0",
        "b1",
        "b2",
    ]
    assert equalized.size == 3


def test_passage_reranking_scores_every_candidate_and_ties_by_passage_id() -> None:
    candidates = (
        _passage("p2", "d2", 0.8),
        _passage("p3", "d3", 0.7),
        _passage("p1", "d1", 0.9),
    )

    ranked = rank_passages(candidates, (0.5, 0.9, 0.5))

    assert [item.passage.passage_id for item in ranked] == ["p3", "p1", "p2"]
    assert [item.score for item in ranked] == pytest.approx([0.9, 0.5, 0.5])


def test_judged_metrics_use_fixed_denominators_and_pooled_ideal() -> None:
    assert precision_at_k((3, 2, 1, 0), cutoff=4) == 0.5
    assert ndcg_at_k((3, 0, 2), ideal_grades=(3, 3, 2, 0), cutoff=3) == pytest.approx(
        0.6580725858
    )


def test_paired_bootstrap_is_reproducible() -> None:
    first = paired_bootstrap_interval((0.2, -0.1, 0.0, 0.3), samples=2000, seed=42)
    second = paired_bootstrap_interval((0.2, -0.1, 0.0, 0.3), samples=2000, seed=42)

    assert first == second
    assert first.mean == pytest.approx(0.1)
    assert first.low <= first.mean <= first.high


def test_judge_agreement_reports_binary_agreement_and_weighted_kappa() -> None:
    result = judge_agreement((0, 1, 2, 3), (0, 1, 2, 3))

    assert result.binary_agreement == 1.0
    assert result.quadratic_weighted_kappa == 1.0
    assert result.count == 4
