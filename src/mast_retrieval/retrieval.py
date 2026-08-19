"""Passage retrieval utilities with document-level candidate fairness."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from mast_retrieval.types import RankedDocument, ScoredPassage


def _passages(value: Any) -> Iterator[ScoredPassage]:
    """Normalize one search page to scored passages.

    Search adapters normally return an iterable of ``ScoredPassage`` records.
    Accepting one record and ranked documents as well keeps this boundary useful
    for small exact-search fixtures without changing the immutable core types.
    """

    if isinstance(value, ScoredPassage):
        yield value
        return
    if isinstance(value, RankedDocument):
        yield from value.passages
        return
    if value is None:
        return
    for item in value:
        if isinstance(item, ScoredPassage):
            yield item
        elif isinstance(item, RankedDocument):
            yield from item.passages
        else:
            raise TypeError("search pages must contain ScoredPassage records")


def aggregate_documents(
    passages: Iterable[ScoredPassage], max_passages: int = 2
) -> tuple[RankedDocument, ...]:
    """Collapse scored passages into deterministically ranked documents.

    Document relevance is judged at document level, so a document receives the
    maximum score of any of its passages.  Only the highest scoring passages are
    retained for downstream reranking.  Ties are stable and reproducible: scores
    sort descending, passage IDs ascending within a document, and document IDs
    ascending across equal document scores.
    """

    if (
        isinstance(max_passages, bool)
        or not isinstance(max_passages, int)
        or max_passages <= 0
    ):
        raise ValueError("max_passages must be a positive integer")

    grouped: OrderedDict[str, dict[str, ScoredPassage]] = OrderedDict()
    for scored in passages:
        if not isinstance(scored, ScoredPassage):
            raise TypeError("passages must contain ScoredPassage records")
        if not math.isfinite(scored.score):
            raise ValueError("passage scores must be finite")
        docid = scored.passage.docid
        by_passage = grouped.setdefault(docid, {})
        passage_id = scored.passage.passage_id
        previous = by_passage.get(passage_id)
        if previous is None or scored.score > previous.score:
            by_passage[passage_id] = scored

    ranked: list[RankedDocument] = []
    for docid, by_passage in grouped.items():
        retained = tuple(
            sorted(
                by_passage.values(),
                key=lambda item: (-item.score, item.passage.passage_id),
            )[:max_passages]
        )
        ranked.append(
            RankedDocument(
                docid=docid,
                score=max(item.score for item in by_passage.values()),
                passages=retained,
            )
        )

    ranked.sort(key=lambda item: (-item.score, item.docid))
    return tuple(ranked)


def collect_unique_documents(
    search_more: Callable[[], Iterable[ScoredPassage] | ScoredPassage],
    target: int,
) -> tuple[RankedDocument, ...]:
    """Consume increasingly deep search pages until ``target`` unique docs.

    ``search_more`` is called once per search round.  The function never imposes
    a passage-count cutoff: duplicate passages from a long document can consume
    an arbitrary number of entries before another document is found.  A page is
    allowed to contain duplicates, and exhaustion simply returns the documents
    found so far.
    """

    if isinstance(target, bool) or not isinstance(target, int) or target < 0:
        raise ValueError("target must be a non-negative integer")
    if target == 0:
        return ()

    selected: list[str] = []
    seen: set[str] = set()
    collected: list[ScoredPassage] = []

    while len(selected) < target:
        try:
            page = search_more()
        except StopIteration:
            break

        page_passages = tuple(_passages(page))
        # An empty page is the only explicit exhaustion signal available from a
        # non-iterator callback.  Duplicate-only pages remain valid and we keep
        # asking for deeper rounds.
        if not page_passages:
            break
        for scored in page_passages:
            docid = scored.passage.docid
            if docid not in seen:
                if len(selected) < target:
                    seen.add(docid)
                    selected.append(docid)
            # Keep only passages belonging to the first target documents.  A
            # final page can contain more documents than the remaining budget.
            if docid in seen and docid in selected[:target]:
                collected.append(scored)

    selected_set = set(selected[:target])
    return aggregate_documents(
        (item for item in collected if item.passage.docid in selected_set),
        max_passages=2,
    )
