"""Deterministic BM25 lexical controls over canonical passages.

The public index deliberately returns the project's ``ScoredPassage`` records.
Document-level ranking therefore goes through the same adaptive collection and
``aggregate_documents`` kernel as dense retrieval; a lexical run cannot use a
second, subtly different fairness or tie-breaking path.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import bm25s  # type: ignore[import-untyped]

from mast_retrieval.retrieval import collect_unique_documents
from mast_retrieval.types import Passage, QueryRecord, RankedDocument, ScoredPassage

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> tuple[str, ...]:
    """Tokenize text with stable Unicode word matching and case folding."""

    if not isinstance(text, str):
        raise TypeError("lexical text must be a string")
    return tuple(match.group(0).casefold() for match in _TOKEN.finditer(text))


class BM25Index:
    """A sparse BM25S passage index with deterministic public ordering."""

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
        self._retriever: Any | None = None
        if values:
            corpus_tokens = bm25s.tokenize(
                [item.text for item in values],
                token_pattern=r"(?u)\b\w+\b",
                stopwords=None,
                return_ids=True,
                show_progress=False,
            )
            normalized_vocab: dict[str, int] = {}
            remap = [0] * len(corpus_tokens.vocab)
            for token, old_id in corpus_tokens.vocab.items():
                normalized = token.casefold()
                new_id = normalized_vocab.setdefault(
                    normalized, len(normalized_vocab)
                )
                remap[old_id] = new_id
            for document_ids in corpus_tokens.ids:
                for index, token_id in enumerate(document_ids):
                    document_ids[index] = remap[token_id]
            corpus_tokens = bm25s.tokenization.Tokenized(
                corpus_tokens.ids, normalized_vocab
            )
            retriever = bm25s.BM25(
                k1=k1,
                b=b,
                method="lucene",
                dtype="float32",
                int_dtype="int32",
                backend="numpy",
                csc_backend="numpy",
                auto_compile=False,
            )
            retriever.index(corpus_tokens, show_progress=False)
            self._retriever = retriever

    @classmethod
    def from_passages(cls, passages: Iterable[Passage], **kwargs: Any) -> BM25Index:
        """Construct an index from canonical chunking output."""

        return cls(passages, **kwargs)

    def save(self, path: Path) -> None:
        """Persist the sparse arrays plus ordered passage identity."""

        if self._retriever is None:
            raise ValueError("cannot persist an empty BM25 index")
        root = Path(path)
        if root.exists():
            raise FileExistsError(root)
        root.mkdir(parents=True)
        self._retriever.save(root, show_progress=False)
        metadata = {
            "schema": "mast-bm25-v1",
            "bm25s_version": bm25s.__version__,
            "k1": self.k1,
            "b": self.b,
            "passage_count": len(self.passages),
            "passage_ids_sha256": _passage_ids_sha256(self.passages),
        }
        (root / "mast-bm25.json").write_text(
            json.dumps(metadata, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        path: Path,
        passages: Iterable[Passage],
        *,
        mmap: bool = True,
    ) -> BM25Index:
        """Load a saved index only when the canonical passage order matches."""

        root = Path(path)
        try:
            metadata = json.loads(
                (root / "mast-bm25.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("BM25 metadata is invalid") from exc
        values = tuple(passages)
        expected_keys = {
            "schema",
            "bm25s_version",
            "k1",
            "b",
            "passage_count",
            "passage_ids_sha256",
        }
        if (
            not isinstance(metadata, dict)
            or set(metadata) != expected_keys
            or metadata.get("schema") != "mast-bm25-v1"
            or metadata.get("bm25s_version") != bm25s.__version__
            or metadata.get("passage_count") != len(values)
            or metadata.get("passage_ids_sha256") != _passage_ids_sha256(values)
        ):
            raise ValueError("BM25 passage identity mismatch")
        instance = cls.__new__(cls)
        instance.passages = values
        instance.k1 = float(metadata["k1"])
        instance.b = float(metadata["b"])
        instance._retriever = bm25s.BM25.load(
            root, mmap=mmap, load_corpus=False, show_progress=False
        )
        return instance

    def search(
        self,
        query: str | QueryRecord,
        k: int,
    ) -> tuple[ScoredPassage, ...]:
        """Return the top ``k`` passage scores in deterministic order."""

        if type(k) is not int or k <= 0:
            raise ValueError("k must be a positive integer")
        query_text = query.text if isinstance(query, QueryRecord) else query
        if not self.passages:
            return ()
        assert self._retriever is not None
        query_ids = self._retriever.get_tokens_ids(list(tokenize(query_text)))
        result = self._retriever.retrieve(
            [query_ids],
            k=min(k, len(self.passages)),
            show_progress=False,
            return_as="tuple",
        )
        indices = result.documents[0].tolist()
        raw_scores = result.scores[0].tolist()
        scores = [
            ScoredPassage(self.passages[int(index)], float(score))
            for index, score in zip(indices, raw_scores, strict=True)
        ]
        scores.sort(key=lambda item: (-item.score, item.passage.passage_id))
        return tuple(scores)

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


def _passage_ids_sha256(passages: Iterable[Passage]) -> str:
    payload = json.dumps(
        [item.passage_id for item in passages],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


__all__ = ["BM25Index", "bm25_documents", "tokenize"]
