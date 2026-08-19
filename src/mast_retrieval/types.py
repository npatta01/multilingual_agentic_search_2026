"""Immutable records shared across retrieval pipeline stages."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class Document:
    docid: str
    text: str
    url: str


@dataclass(frozen=True, slots=True)
class QueryRecord:
    qid: str
    source_qid: str
    language: str
    condition: Literal["native", "mt_en", "oracle_en"]
    text: str
    text_sha256: str


@dataclass(frozen=True, slots=True)
class Passage:
    passage_id: str
    docid: str
    ordinal: int
    start_char: int
    end_char: int
    text: str
    text_sha256: str


@dataclass(frozen=True, slots=True)
class ScoredPassage:
    passage: Passage
    score: float


@dataclass(frozen=True, slots=True)
class RankedDocument:
    docid: str
    score: float
    passages: tuple[ScoredPassage, ...]
