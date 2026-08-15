"""Deterministic BM25 lexical controls over canonical passages.

The public index deliberately returns the project's ``ScoredPassage`` records.
Document-level ranking therefore goes through the same adaptive collection and
``aggregate_documents`` kernel as dense retrieval; a lexical run cannot use a
second, subtly different fairness or tie-breaking path.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

from mast_retrieval.retrieval import collect_unique_documents
from mast_retrieval.types import Passage, QueryRecord, RankedDocument, ScoredPassage

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> tuple[str, ...]:
    """Tokenize text with stable Unicode word matching and case folding."""

    if not isinstance(text, str):
        raise TypeError("lexical text must be a string")
    return tuple(match.group(0).casefold() for match in _TOKEN.finditer(text))


class BM25Index:
    """A dependency-light BM25S-compatible passage index.

    ``bm25s`` is an optional acceleration for large private runs; this compact
    implementation keeps fixture and metadata-only workflows runnable without
    downloading a package or corpus.  It uses the BM25S scoring convention and
    the same deterministic output ordering either way.
    """

    def __init__(
        self,
        passages: Iterable[Passage],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be positive and finite")
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be between zero and one")
        values = tuple(passages)
        if any(not isinstance(item, Passage) for item in values):
            raise TypeError("BM25 passages must be Passage records")
        if len({item.passage_id for item in values}) != len(values):
            raise ValueError("BM25 passage IDs must be unique")
        self.passages = values
        self.k1 = k1
        self.b = b
        self._tokens = tuple(tokenize(item.text) for item in values)
        self._lengths = tuple(len(tokens) for tokens in self._tokens)
        self._average_length = (
            sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        )
        document_frequency: defaultdict[str, int] = defaultdict(int)
        for tokens in self._tokens:
            for token in set(tokens):
                document_frequency[token] += 1
        self._document_frequency = dict(document_frequency)

    @classmethod
    def from_passages(cls, passages: Iterable[Passage], **kwargs: Any) -> BM25Index:
        """Construct an index from canonical chunking output."""

        return cls(passages, **kwargs)

    def search(
        self,
        query: str | QueryRecord,
        k: int,
    ) -> tuple[ScoredPassage, ...]:
        """Return the top ``k`` passage scores in deterministic order."""

        if type(k) is not int or k <= 0:
            raise ValueError("k must be a positive integer")
        query_text = query.text if isinstance(query, QueryRecord) else query
        query_tokens = tokenize(query_text)
        if not self.passages:
            return ()
        query_counts = Counter(query_tokens)
        total = len(self.passages)
        scores: list[ScoredPassage] = []
        for index, passage in enumerate(self.passages):
            length = self._lengths[index]
            score = 0.0
            for token, query_frequency in query_counts.items():
                document_frequency = self._document_frequency.get(token, 0)
                if document_frequency == 0:
                    continue
                # BM25S uses the Robertson/Sparck Jones idf with the +1
                # stabilizer; query term frequency remains explicit so repeated
                # query terms have predictable impact.
                idf = math.log(
                    1.0
                    + (total - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                term_frequency = self._tokens[index].count(token)
                denominator = term_frequency + self.k1 * (
                    1.0 - self.b
                    + self.b * length / self._average_length
                    if self._average_length
                    else 1.0
                )
                score += (
                    idf
                    * (term_frequency * (self.k1 + 1.0) / denominator)
                    * query_frequency
                )
            scores.append(ScoredPassage(passage=passage, score=float(score)))
        scores.sort(key=lambda item: (-item.score, item.passage.passage_id))
        return tuple(scores[:k])

    def search_documents(
        self,
        query: str | QueryRecord,
        unique_documents: int,
        *,
        max_passages: int = 2,
    ) -> tuple[RankedDocument, ...]:
        """Adaptively search until a fixed unique-document budget is met."""

        if type(unique_documents) is not int or unique_documents < 0:
            raise ValueError("unique_documents must be a non-negative integer")
        if unique_documents == 0:
            return ()
        depth = max(1, min(unique_documents, len(self.passages)))
        exhausted = False

        def search_more() -> tuple[ScoredPassage, ...]:
            nonlocal depth, exhausted
            if exhausted:
                return ()
            result = self.search(query, depth)
            if len(result) < depth or depth >= len(self.passages):
                exhausted = True
            else:
                depth = min(len(self.passages), max(depth + 1, depth * 2))
            return result

        ranked = collect_unique_documents(search_more, unique_documents)
        # collect_unique_documents retains the shared aggregate_documents
        # behavior (max score, two top passages, stable doc-id ties).  Reapply
        # only when callers explicitly request a different passage budget.
        if max_passages == 2:
            return ranked
        from mast_retrieval.retrieval import aggregate_documents

        return aggregate_documents(
            (item for doc in ranked for item in doc.passages),
            max_passages=max_passages,
        )

    def condition_label(self, query: QueryRecord) -> str:
        """Label BM25 controls, marking native as a weak sanity check."""

        if not isinstance(query, QueryRecord):
            raise TypeError("condition_label expects a QueryRecord")
        if query.condition == "native":
            return "native_weak"
        if query.condition in {"mt_en", "oracle_en"}:
            return query.condition
        raise ValueError("unknown query condition")


def bm25_documents(
    index: BM25Index,
    query: str | QueryRecord,
    *,
    unique_documents: int,
    max_passages: int = 2,
) -> tuple[RankedDocument, ...]:
    """Shared-kernel convenience wrapper for lexical document retrieval."""

    return index.search_documents(
        query,
        unique_documents,
        max_passages=max_passages,
    )


__all__ = ["BM25Index", "bm25_documents", "tokenize"]
