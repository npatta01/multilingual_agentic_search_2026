from __future__ import annotations

from math import isclose, log2

import pytest

from mast_retrieval.metrics import cluster_bootstrap, ndcg_at_k, recall_at_k
from mast_retrieval.types import Passage, RankedDocument, ScoredPassage


def ranked(*docids: str) -> tuple[RankedDocument, ...]:
    return tuple(
        RankedDocument(
            docid=docid,
            score=float(len(docids) - index),
            passages=(
                ScoredPassage(
                    passage=Passage(
                        passage_id=f"{docid}-0",
                        docid=docid,
                        ordinal=0,
                        start_char=0,
                        end_char=1,
                        text=docid,
                        text_sha256=docid,
                    ),
                    score=float(len(docids) - index),
                ),
            ),
        )
        for index, docid in enumerate(docids)
    )


def test_recall_macro_excludes_zero_positive_queries_and_reports_coverage() -> None:
    run = {"q1": ranked("d1", "d2"), "q2": ranked("d3", "d4"), "q3": ranked("d9")}
    qrels = {"q1": {"d1", "d2", "d5"}, "q2": {"d3", "d4", "d7"}, "q3": set()}

    result = recall_at_k(run, qrels, 2)

    assert result == 2 / 3
    assert result.evaluated_queries == 2
    assert result.total_queries == 3
    assert result.coverage == 2 / 3


def test_ndcg_binary_hand_calculation() -> None:
    result = ndcg_at_k(ranked("noise", "d1", "other"), {"d1"}, 3)

    assert isclose(result, 1 / log2(3))


def test_evidence_and_gold_qrels_are_scored_separately() -> None:
    run = ranked("evidence-doc", "gold-doc")

    evidence = recall_at_k(run, {"evidence-doc"}, 1)
    gold = recall_at_k(run, {"gold-doc"}, 1)

    assert evidence == 1.0
    assert gold == 0.0


def test_language_prefixed_ranking_qid_matches_bare_qrel_qid() -> None:
    result = recall_at_k(
        {"de-1": ranked("relevant-doc")},
        {"1": {"relevant-doc"}},
        1,
    )

    assert result == 1.0


def test_conflicting_qrel_aliases_are_rejected() -> None:
    with pytest.raises(ValueError, match="ambiguous qid aliases"):
        recall_at_k(
            {"de-1": ranked("d1")},
            {"1": {"d1"}, "hi-1": {"d2"}},
            1,
        )


def test_language_ranking_rows_remain_separate_after_qrel_lookup() -> None:
    result = recall_at_k(
        {"de-1": ranked("d1"), "hi-1": ranked("d2")},
        {"1": {"d1"}},
        1,
    )

    assert result == 0.5
    assert result.total_queries == 2


def test_cluster_bootstrap_resamples_qids_with_all_language_rows() -> None:
    rows = [
        {"qid": "1", "language": "en", "value": 1.0},
        {"qid": "1", "language": "de", "value": 1.0},
        {"qid": "2", "language": "en", "value": 0.0},
        {"qid": "2", "language": "hi", "value": 0.0},
    ]

    result = cluster_bootstrap(
        rows,
        lambda sample: sum(row["value"] for row in sample) / len(sample),
        seed=7,
        replicates=32,
    )

    assert result.replicates == 32
    assert result.qids == ("1", "2")
    assert result.estimate == 0.5
    assert result.lower <= result.estimate <= result.upper
