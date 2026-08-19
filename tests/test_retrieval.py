from __future__ import annotations

from mast_retrieval.retrieval import aggregate_documents, collect_unique_documents
from mast_retrieval.types import Passage, ScoredPassage


def sp(docid: str, score: float, ordinal: int = 0) -> ScoredPassage:
    passage = Passage(
        passage_id=f"{docid}-{ordinal}",
        docid=docid,
        ordinal=ordinal,
        start_char=0,
        end_char=1,
        text=f"text for {docid} {ordinal}",
        text_sha256=f"hash-{docid}-{ordinal}",
    )
    return ScoredPassage(passage=passage, score=score)


def test_retrieval_expands_until_unique_document_budget() -> None:
    pages = [[sp("d1", 9), sp("d1", 8)], [sp("d2", 7), sp("d3", 6)]]
    result = collect_unique_documents(iter(pages).__next__, target=3)

    assert [document.docid for document in result] == ["d1", "d2", "d3"]


def test_aggregation_uses_max_score_and_retains_top_two_passages() -> None:
    result = aggregate_documents(
        [sp("d1", 1, 0), sp("d1", 9, 1), sp("d1", 8, 2), sp("d2", 9)],
        max_passages=2,
    )

    assert [(document.docid, document.score) for document in result] == [
        ("d1", 9),
        ("d2", 9),
    ]
    assert [passage.score for passage in result[0].passages] == [9, 8]


def test_aggregation_breaks_equal_document_scores_by_docid() -> None:
    result = aggregate_documents([sp("z", 3), sp("a", 3)], max_passages=2)

    assert [document.docid for document in result] == ["a", "z"]


def test_adaptive_collection_handles_exhaustion_below_budget() -> None:
    pages = [[sp("d1", 1)], [sp("d1", 0.5)]]
    result = collect_unique_documents(iter(pages).__next__, target=3)

    assert [document.docid for document in result] == ["d1"]


def test_collection_does_not_stop_at_a_fixed_passage_cutoff() -> None:
    pages = [[sp("d1", 100 - index, index) for index in range(250)], [sp("d2", 1)]]
    result = collect_unique_documents(iter(pages).__next__, target=2)

    assert [document.docid for document in result] == ["d1", "d2"]


def test_collection_finishes_the_selected_page_for_maximum_scores() -> None:
    pages = [[sp("d1", 1), sp("d2", 2), sp("d1", 3), sp("d3", 4)]]
    result = collect_unique_documents(iter(pages).__next__, target=2)

    assert [(document.docid, document.score) for document in result] == [
        ("d1", 3),
        ("d2", 2),
    ]
