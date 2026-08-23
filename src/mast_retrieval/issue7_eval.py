"""Deterministic helpers for the bounded Issue #7 planning experiment."""

from __future__ import annotations

import math
import random
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass

import numpy as np

from mast_retrieval.types import RankedDocument, ScoredPassage

_NUMBER = re.compile(r"\b\d[\d,./:-]*\b")
_CAPITALIZED = re.compile(r"\b[A-Z][\w'-]*\b")
_NORMALIZED_WORDS = re.compile(r"[^\w]+", flags=re.UNICODE)


@dataclass(frozen=True, slots=True)
class RejectedSearch:
    """One private planner search rejected before embedding retrieval."""

    text: str
    reason: str


@dataclass(frozen=True, slots=True)
class PlanFilterResult:
    """Validated planner searches plus audit-only rejection reasons."""

    accepted: tuple[str, ...]
    rejected: tuple[RejectedSearch, ...]


@dataclass(frozen=True, slots=True)
class EqualCandidatePools:
    """Two candidate sequences trimmed to one shared reranker budget."""

    baseline: tuple[ScoredPassage, ...]
    treatment: tuple[ScoredPassage, ...]
    size: int


@dataclass(frozen=True, slots=True)
class BootstrapInterval:
    """Mean paired effect and percentile bootstrap interval."""

    mean: float
    low: float
    high: float
    samples: int
    confidence: float


@dataclass(frozen=True, slots=True)
class JudgeAgreement:
    """Calibration agreement for graded and useful/not-useful labels."""

    count: int
    binary_agreement: float
    quadratic_weighted_kappa: float


def normalize_semantic_search(value: str) -> str:
    """Normalize only Unicode, case, punctuation, and whitespace.

    This intentionally does not perform semantic duplicate suppression.
    """

    if not isinstance(value, str) or not value.strip():
        raise ValueError("semantic search must be a non-empty string")
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(_NORMALIZED_WORDS.sub(" ", normalized).split())


def _introduced_number(original: str, search: str) -> bool:
    original_numbers = set(_NUMBER.findall(original))
    return any(value not in original_numbers for value in _NUMBER.findall(search))


def _sentence_initial(value: str, start: int) -> bool:
    prefix = value[:start].rstrip()
    return not prefix or prefix[-1:] in {".", "!", "?"}


def _introduced_identity(original: str, search: str) -> bool:
    original_tokens = {
        match.group(0).casefold() for match in _CAPITALIZED.finditer(original)
    }
    for match in _CAPITALIZED.finditer(search):
        if _sentence_initial(search, match.start()):
            continue
        if match.group(0).casefold() not in original_tokens:
            return True
    return False


def filter_planned_searches(
    original: str, searches: Sequence[str]
) -> PlanFilterResult:
    """Apply the frozen exact-duplicate and specific-guess guardrails."""

    original_key = normalize_semantic_search(original)
    seen = {original_key}
    accepted: list[str] = []
    rejected: list[RejectedSearch] = []
    for value in searches:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("planned searches must be non-empty strings")
        text = value.strip()
        key = normalize_semantic_search(text)
        if key in seen:
            reason = "duplicates_original" if key == original_key else "duplicates_plan"
            rejected.append(RejectedSearch(text, reason))
            continue
        seen.add(key)
        if _introduced_number(original, text):
            rejected.append(RejectedSearch(text, "introduced_number"))
            continue
        if _introduced_identity(original, text):
            rejected.append(RejectedSearch(text, "introduced_specific_identity"))
            continue
        accepted.append(text)
    if len(accepted) > 6:
        raise ValueError("at most six planned searches are allowed")
    return PlanFilterResult(tuple(accepted), tuple(rejected))


def select_stratified_qids(
    labels: Mapping[str, str],
    *,
    excluded: Set[str],
    allocations: Mapping[str, int],
    seed: int,
) -> tuple[str, ...]:
    """Select a deterministic sample without observing question text or outcomes."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("sample seed must be an integer")
    if not labels or not allocations:
        raise ValueError("labels and allocations must be non-empty")
    unknown = set(excluded) - set(labels)
    if unknown:
        raise ValueError("excluded qids are absent from the label population")
    generator = random.Random(seed)
    selected: list[str] = []
    for stratum, count in allocations.items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("stratum allocations must be non-negative integers")
        eligible = sorted(
            qid
            for qid, label in labels.items()
            if label == stratum and qid not in excluded
        )
        if count > len(eligible):
            raise ValueError(f"stratum {stratum} has too few eligible qids")
        selected.extend(sorted(generator.sample(eligible, count)))
    if len(set(selected)) != len(selected):
        raise ValueError("stratified sample contains duplicate qids")
    return tuple(selected)


def _validate_lane(lane: Sequence[RankedDocument]) -> None:
    docids = [document.docid for document in lane]
    if len(set(docids)) != len(docids):
        raise ValueError("lane contains duplicate document IDs")
    for document in lane:
        passage_ids = [row.passage.passage_id for row in document.passages]
        if not passage_ids or len(set(passage_ids)) != len(passage_ids):
            raise ValueError("lane document passages are empty or duplicated")


def fuse_document_rankings(
    lanes: Sequence[Sequence[RankedDocument]],
    *,
    rank_constant: int,
    top_documents: int,
    passages_per_document: int,
) -> tuple[RankedDocument, ...]:
    """RRF documents, then keep passages by summed reciprocal passage rank."""

    if not lanes:
        raise ValueError("at least one retrieval lane is required")
    if type(rank_constant) is not int or rank_constant <= 0:
        raise ValueError("rank_constant must be a positive integer")
    if type(top_documents) is not int or top_documents <= 0:
        raise ValueError("top_documents must be a positive integer")
    if type(passages_per_document) is not int or passages_per_document <= 0:
        raise ValueError("passages_per_document must be a positive integer")

    document_scores: defaultdict[str, float] = defaultdict(float)
    passage_scores: defaultdict[str, float] = defaultdict(float)
    passage_values: dict[str, ScoredPassage] = {}
    passage_docids: dict[str, str] = {}
    for lane in lanes:
        _validate_lane(lane)
        for rank, document in enumerate(lane, start=1):
            document_scores[document.docid] += 1.0 / (rank_constant + rank)
        lane_passages = sorted(
            (row for document in lane for row in document.passages),
            key=lambda row: (-row.score, row.passage.passage_id),
        )
        for rank, row in enumerate(lane_passages, start=1):
            passage_id = row.passage.passage_id
            existing = passage_values.get(passage_id)
            if existing is not None and existing.passage != row.passage:
                raise ValueError("duplicate passage ID has conflicting metadata")
            passage_values[passage_id] = row
            passage_docids[passage_id] = row.passage.docid
            passage_scores[passage_id] += 1.0 / (rank_constant + rank)

    selected_docids = sorted(
        document_scores, key=lambda docid: (-document_scores[docid], docid)
    )[:top_documents]
    result: list[RankedDocument] = []
    for docid in selected_docids:
        candidate_ids = [
            passage_id
            for passage_id, passage_docid in passage_docids.items()
            if passage_docid == docid
        ]
        candidate_ids.sort(key=lambda value: (-passage_scores[value], value))
        passages = tuple(
            ScoredPassage(
                passage=passage_values[passage_id].passage,
                score=passage_scores[passage_id],
            )
            for passage_id in candidate_ids[:passages_per_document]
        )
        if not passages:
            raise ValueError("fused document has no passage candidates")
        result.append(
            RankedDocument(
                docid=docid,
                score=document_scores[docid],
                passages=passages,
            )
        )
    return tuple(result)


def _validate_passage_pool(values: Sequence[ScoredPassage]) -> None:
    ids = [row.passage.passage_id for row in values]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("candidate pools must be non-empty with unique passage IDs")


def equalize_candidate_pools(
    baseline: Sequence[ScoredPassage],
    treatment: Sequence[ScoredPassage],
    *,
    limit: int,
) -> EqualCandidatePools:
    """Trim both ordered pools to the same maximum passage count."""

    if type(limit) is not int or limit <= 0:
        raise ValueError("candidate limit must be a positive integer")
    _validate_passage_pool(baseline)
    _validate_passage_pool(treatment)
    size = min(len(baseline), len(treatment), limit)
    return EqualCandidatePools(tuple(baseline[:size]), tuple(treatment[:size]), size)


def rank_passages(
    candidates: Sequence[ScoredPassage], scores: Sequence[float]
) -> tuple[ScoredPassage, ...]:
    """Replace retrieval scores with reranker scores and sort deterministically."""

    _validate_passage_pool(candidates)
    if len(candidates) != len(scores):
        raise ValueError("reranker returned the wrong score count")
    if any(not math.isfinite(float(score)) for score in scores):
        raise ValueError("reranker scores must be finite")
    rows = [
        ScoredPassage(passage=row.passage, score=float(score))
        for row, score in zip(candidates, scores, strict=True)
    ]
    rows.sort(key=lambda row: (-row.score, row.passage.passage_id))
    return tuple(rows)


def precision_at_k(
    grades: Sequence[int], *, cutoff: int, relevance_threshold: int = 2
) -> float:
    """Return judged precision with the predeclared fixed denominator."""

    if type(cutoff) is not int or cutoff <= 0 or len(grades) < cutoff:
        raise ValueError("precision requires at least cutoff grades")
    selected = grades[:cutoff]
    if any(type(value) is not int or not 0 <= value <= 3 for value in selected):
        raise ValueError("relevance grades must be integers from zero through three")
    return sum(value >= relevance_threshold for value in selected) / cutoff


def _dcg(grades: Sequence[int]) -> float:
    return float(
        sum(
            (2**grade - 1) / math.log2(rank + 2)
            for rank, grade in enumerate(grades)
        )
    )


def ndcg_at_k(
    grades: Sequence[int], *, ideal_grades: Sequence[int], cutoff: int
) -> float:
    """Return nDCG using the pooled judged labels as the ideal ordering."""

    if type(cutoff) is not int or cutoff <= 0 or len(grades) < cutoff:
        raise ValueError("nDCG requires at least cutoff ranked grades")
    if any(
        type(value) is not int or not 0 <= value <= 3
        for value in (*grades, *ideal_grades)
    ):
        raise ValueError("relevance grades must be integers from zero through three")
    ideal = sorted(ideal_grades, reverse=True)[:cutoff]
    denominator = _dcg(ideal)
    return _dcg(grades[:cutoff]) / denominator if denominator else 0.0


def paired_bootstrap_interval(
    deltas: Sequence[float],
    *,
    samples: int,
    seed: int,
    confidence: float = 0.95,
) -> BootstrapInterval:
    """Bootstrap paired query-level deltas with a percentile interval."""

    values = np.asarray(deltas, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("paired deltas must be a non-empty finite sequence")
    if type(samples) is not int or samples <= 0:
        raise ValueError("bootstrap samples must be a positive integer")
    if not 0.0 < confidence < 1.0:
        raise ValueError("bootstrap confidence must be between zero and one")
    generator = np.random.default_rng(seed)
    indexes = generator.integers(0, len(values), size=(samples, len(values)))
    means = values[indexes].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, (tail, 1.0 - tail))
    return BootstrapInterval(
        mean=float(values.mean()),
        low=float(low),
        high=float(high),
        samples=samples,
        confidence=confidence,
    )


def judge_agreement(
    primary: Sequence[int], secondary: Sequence[int]
) -> JudgeAgreement:
    """Return useful-label agreement and quadratic weighted Cohen's kappa."""

    if not primary or len(primary) != len(secondary):
        raise ValueError("judge labels must be non-empty and aligned")
    if any(
        type(value) is not int or not 0 <= value <= 3
        for value in (*primary, *secondary)
    ):
        raise ValueError("judge labels must be integers from zero through three")
    count = len(primary)
    observed = np.zeros((4, 4), dtype=np.float64)
    for first, second in zip(primary, secondary, strict=True):
        observed[first, second] += 1.0
    first_marginal = observed.sum(axis=1)
    second_marginal = observed.sum(axis=0)
    expected = np.outer(first_marginal, second_marginal) / count
    weights = np.fromfunction(
        lambda first, second: ((first - second) / 3.0) ** 2,
        (4, 4),
        dtype=float,
    )
    observed_disagreement = float(np.sum(weights * observed))
    expected_disagreement = float(np.sum(weights * expected))
    kappa = (
        1.0
        if expected_disagreement == 0.0 and observed_disagreement == 0.0
        else 0.0
        if expected_disagreement == 0.0
        else 1.0 - observed_disagreement / expected_disagreement
    )
    binary_agreement = sum(
        (first >= 2) == (second >= 2)
        for first, second in zip(primary, secondary, strict=True)
    ) / count
    return JudgeAgreement(count, binary_agreement, kappa)


__all__ = [
    "BootstrapInterval",
    "EqualCandidatePools",
    "JudgeAgreement",
    "PlanFilterResult",
    "RejectedSearch",
    "equalize_candidate_pools",
    "filter_planned_searches",
    "fuse_document_rankings",
    "judge_agreement",
    "ndcg_at_k",
    "normalize_semantic_search",
    "paired_bootstrap_interval",
    "precision_at_k",
    "rank_passages",
    "select_stratified_qids",
]
