#!/usr/bin/env python3
"""Run fixed-500 full-corpus recovery on unresolved English questions."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from mast_retrieval.agentic_search import (
    FIXED_RERANK_PASSAGES,
    rerank_fixed_passages,
)
from mast_retrieval.artifact_store import ArtifactStore, ArtifactStoreRemoteError
from mast_retrieval.embedding import load_validated_passages
from mast_retrieval.lexical import BM25Index
from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.models.hf_embedding import (
    load_embedding_model,
    load_model_registry,
)
from mast_retrieval.models.qwen_reranker import (
    QwenReranker,
    resolve_reranker_runtime,
)
from mast_retrieval.query_embedding_cache import (
    QueryEmbeddingCache,
    QueryEmbeddingIdentity,
)
from mast_retrieval.quick_screen import rank_exact_manifests
from mast_retrieval.rag import CostBudget
from mast_retrieval.reranking import Reranker
from mast_retrieval.subresearch import GlobalResearchLimits, SubresearcherLimits
from mast_retrieval.types import Passage, ScoredPassage

if TYPE_CHECKING:
    from scripts.run_budgeted_subresearcher_trial import (
        CachedDocument,
        CachedPassagePool,
        OriginalFact,
        OriginalRequirement,
    )


def _load_budget_runner() -> Any:
    path = Path(__file__).with_name("run_budgeted_subresearcher_trial.py")
    spec = importlib.util.spec_from_file_location("fixed500_budget_runner", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the budgeted subresearcher runner")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BUDGET = _load_budget_runner()

SCHEMA = "mast-fixed500-agentic-english-regression-v1"
ORIGINAL_TOP100_SCHEMA = "mast-original-query-top100-v1"
EXPECTED_ENGLISH_QUERIES = 50
EXPECTED_INDEX_SHARDS = 7
DEFAULT_MAX_COST_USD = 2.0
RRF_RANK_CONSTANT = 60.0

DenseCandidates = Callable[[str], Sequence[ScoredPassage]]
OriginalCandidates = Callable[[str], Sequence[ScoredPassage]]
LexicalCandidates = Callable[[str], Sequence[ScoredPassage]]
DocumentPassages = Callable[[set[str]], Mapping[str, Sequence[Passage]]]
CandidatePolicy = Literal["raw_then_dense", "raw_then_hybrid"]


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_python_tree(root: Path) -> str:
    digest = hashlib.sha256()
    paths = sorted(root.rglob("*.py"))
    if not paths:
        raise ValueError("Python source tree is empty")
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _passage_payload(passage: Passage) -> dict[str, Any]:
    return {
        "passage_id": passage.passage_id,
        "docid": passage.docid,
        "ordinal": passage.ordinal,
        "start_char": passage.start_char,
        "end_char": passage.end_char,
        "text": passage.text,
        "text_sha256": passage.text_sha256,
    }


def _passage_from_payload(value: object) -> Passage:
    if not isinstance(value, Mapping):
        raise ValueError("checkpoint passage is invalid")
    passage = Passage(
        passage_id=str(value.get("passage_id", "")),
        docid=str(value.get("docid", "")),
        ordinal=int(value.get("ordinal", -1)),
        start_char=int(value.get("start_char", -1)),
        end_char=int(value.get("end_char", -1)),
        text=str(value.get("text", "")),
        text_sha256=str(value.get("text_sha256", "")),
    )
    if (
        not passage.passage_id
        or not passage.docid
        or passage.ordinal < 0
        or passage.start_char < 0
        or passage.end_char < passage.start_char
        or not passage.text
        or _sha256_text(passage.text) != passage.text_sha256
    ):
        raise ValueError("checkpoint passage provenance is invalid")
    return passage


def prepare_original_top100_bundle(
    *,
    retrieval_path: Path,
    reranker_path: Path,
    qids: Sequence[str],
    output: Path,
) -> None:
    """Copy only the original-query top 100 into one private compact artifact."""

    BUDGET.ensure_ignored_path(output)
    retrieval = _read_object(retrieval_path)
    reranker = _read_object(reranker_path)
    if reranker.get("retrieval_sha256") != _sha256_file(retrieval_path):
        raise ValueError("original reranker retrieval provenance mismatch")
    retrieval_items = retrieval.get("items")
    reranker_items = reranker.get("items")
    if (
        retrieval.get("status") != "retrieved"
        or reranker.get("status") != "reranked"
        or not isinstance(retrieval_items, list)
        or not isinstance(reranker_items, list)
    ):
        raise ValueError("original-query artifacts are incomplete")
    retrieval_by_qid = {
        str(row.get("qid")): row for row in retrieval_items if isinstance(row, Mapping)
    }
    reranker_by_qid = {
        str(row.get("qid")): row for row in reranker_items if isinstance(row, Mapping)
    }
    if len(retrieval_by_qid) != len(retrieval_items) or len(reranker_by_qid) != len(
        reranker_items
    ):
        raise ValueError("original-query artifact qids are duplicated")
    items: list[dict[str, Any]] = []
    for qid in qids:
        raw_retrieval = retrieval_by_qid.get(qid)
        raw_reranker = reranker_by_qid.get(qid)
        if raw_retrieval is None or raw_reranker is None:
            raise ValueError("original-query artifact is missing a requested qid")
        query_sha256 = raw_retrieval.get("query_sha256")
        if (
            not isinstance(query_sha256, str)
            or raw_reranker.get("query_sha256") != query_sha256
        ):
            raise ValueError("original-query hashes do not match")
        passages = raw_retrieval.get("passages")
        top_ids = raw_reranker.get("top_passage_ids")
        scores = raw_reranker.get("scores")
        if (
            not isinstance(passages, Mapping)
            or not isinstance(top_ids, list)
            or len(top_ids) != 100
            or len(set(top_ids)) != 100
            or not isinstance(scores, Mapping)
        ):
            raise ValueError("original top-100 ranking is invalid")
        candidates: list[dict[str, Any]] = []
        for rank, passage_id in enumerate(top_ids, start=1):
            if not isinstance(passage_id, str):
                raise ValueError("original top-100 passage ID is invalid")
            passage = _passage_from_payload(passages.get(passage_id))
            raw_score = scores.get(passage_id)
            if (
                isinstance(raw_score, bool)
                or not isinstance(raw_score, (int, float))
                or not math.isfinite(float(raw_score))
            ):
                raise ValueError("original top-100 score is invalid")
            candidates.append(
                {
                    "rank": rank,
                    "score": float(raw_score),
                    "passage": _passage_payload(passage),
                }
            )
        items.append(
            {
                "qid": qid,
                "query_sha256": query_sha256,
                "candidates": candidates,
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    BUDGET._checkpoint(
        output,
        {
            "schema": ORIGINAL_TOP100_SCHEMA,
            "status": "prepared",
            "source_retrieval_sha256": _sha256_file(retrieval_path),
            "source_reranker_sha256": _sha256_file(reranker_path),
            "items": items,
        },
    )


class OriginalTop100Store:
    """Validated in-memory view of the compact private original-query pool."""

    def __init__(self, path: Path) -> None:
        value = _read_object(path)
        items = value.get("items")
        if (
            value.get("schema") != ORIGINAL_TOP100_SCHEMA
            or value.get("status") != "prepared"
            or not isinstance(items, list)
        ):
            raise ValueError("original top-100 bundle is invalid")
        by_qid: dict[str, tuple[ScoredPassage, ...]] = {}
        query_hashes: dict[str, str] = {}
        for item in items:
            if not isinstance(item, Mapping):
                raise ValueError("original top-100 item is invalid")
            qid = item.get("qid")
            query_sha256 = item.get("query_sha256")
            candidates = item.get("candidates")
            if (
                not isinstance(qid, str)
                or not qid
                or qid in by_qid
                or not isinstance(query_sha256, str)
                or len(query_sha256) != 64
                or not isinstance(candidates, list)
                or len(candidates) != 100
            ):
                raise ValueError("original top-100 item provenance is invalid")
            ranked: list[ScoredPassage] = []
            for expected_rank, raw in enumerate(candidates, start=1):
                if not isinstance(raw, Mapping) or raw.get("rank") != expected_rank:
                    raise ValueError("original top-100 ranks are invalid")
                score = raw.get("score")
                if (
                    isinstance(score, bool)
                    or not isinstance(score, (int, float))
                    or not math.isfinite(float(score))
                ):
                    raise ValueError("original top-100 score is invalid")
                ranked.append(
                    ScoredPassage(
                        _passage_from_payload(raw.get("passage")), float(score)
                    )
                )
            if len({row.passage.passage_id for row in ranked}) != 100:
                raise ValueError("original top-100 passage IDs are duplicated")
            by_qid[qid] = tuple(ranked)
            query_hashes[qid] = query_sha256
        self.by_qid = by_qid
        self.query_hashes = query_hashes

    def __call__(self, qid: str) -> tuple[ScoredPassage, ...]:
        try:
            return self.by_qid[qid]
        except KeyError as exc:
            raise ValueError("original top-100 bundle is missing qid") from exc

    def verify_query(self, qid: str, query_sha256: str) -> None:
        if self.query_hashes.get(qid) != query_sha256:
            raise ValueError("original top-100 query provenance mismatch")


class Fixed500DocumentSearch:
    """Adapt fixed passage reranking to the subresearcher's document callback."""

    def __init__(
        self,
        *,
        run_dir: Path,
        dense_candidates: DenseCandidates,
        reranker: Reranker,
        document_passages: DocumentPassages,
    ) -> None:
        self.run_dir = Path(run_dir)
        BUDGET.ensure_ignored_path(self.run_dir)
        self.dense_candidates = dense_candidates
        self.reranker = reranker
        self.document_passages = document_passages
        self._search_counts: dict[str, int] = {}
        self.searches_executed = 0
        self.checkpoint_hits = 0
        self.reranker_pairs = 0
        self.search_seconds = 0.0

    def _next_path(self, qid: str) -> Path:
        number = self._search_counts.get(qid, 0) + 1
        self._search_counts[qid] = number
        return self.run_dir / qid / f"search-{number:02d}" / "documents.json"

    @staticmethod
    def _seen_sha256(seen_docids: set[str]) -> str:
        return _sha256_bytes(_canonical_json(sorted(seen_docids)))

    def _load_checkpoint(
        self,
        path: Path,
        *,
        qid: str,
        query_sha256: str,
        seen_sha256: str,
        seen_docids: set[str],
        limit: int,
    ) -> tuple[CachedDocument, ...] | None:
        if not path.exists():
            return None
        value = _read_object(path)
        if (
            value.get("schema") != SCHEMA
            or value.get("status") != "documents_prepared"
            or value.get("qid") != qid
            or value.get("query_sha256") != query_sha256
            or value.get("seen_docids_sha256") != seen_sha256
            or value.get("candidate_count") != FIXED_RERANK_PASSAGES
            or value.get("document_limit") != limit
        ):
            raise RuntimeError("fixed-500 document checkpoint does not match inputs")
        raw_documents = value.get("documents")
        raw_candidates = value.get("ranked_candidates")
        if not isinstance(raw_documents, list) or not isinstance(raw_candidates, list):
            raise ValueError("checkpoint documents are invalid")
        documents: list[CachedDocument] = []
        for raw in raw_documents:
            if not isinstance(raw, Mapping):
                raise ValueError("checkpoint document is invalid")
            passages_raw = raw.get("passages")
            if not isinstance(passages_raw, list) or not passages_raw:
                raise ValueError("checkpoint document passages are invalid")
            passages = tuple(_passage_from_payload(row) for row in passages_raw)
            docid = str(raw.get("docid", ""))
            if not docid or any(row.docid != docid for row in passages):
                raise ValueError("checkpoint document provenance is invalid")
            best_passage_id = str(raw.get("best_passage_id", ""))
            if best_passage_id not in {row.passage_id for row in passages}:
                raise ValueError("checkpoint best passage is unavailable")
            raw_score = raw.get("score")
            if (
                isinstance(raw_score, bool)
                or not isinstance(raw_score, (int, float))
                or not math.isfinite(float(raw_score))
            ):
                raise ValueError("checkpoint document score is invalid")
            documents.append(
                BUDGET.CachedDocument(
                    docid=docid,
                    source_locator=str(raw.get("source_locator", docid)),
                    score=float(raw_score),
                    best_passage_id=best_passage_id,
                    passage_ids=tuple(row.passage_id for row in passages),
                    passages=passages,
                    extraction_scope="fixed500_full_document",
                )
            )
        selected_ids_in_order = tuple(row.docid for row in documents)
        if (
            len(documents) > limit
            or len(selected_ids_in_order) != len(set(selected_ids_in_order))
            or set(selected_ids_in_order).intersection(seen_docids)
        ):
            raise ValueError("checkpoint selected documents exceed the hard budget")
        expected_fields = {
            "passage_id",
            "docid",
            "dense_rank",
            "dense_score",
            "reranker_rank",
            "reranker_score",
            "seen_document",
            "selected_document",
        }
        if len(raw_candidates) != FIXED_RERANK_PASSAGES or any(
            not isinstance(row, Mapping) or set(row) != expected_fields
            for row in raw_candidates
        ):
            raise ValueError("checkpoint ranked candidates are invalid")
        passage_ids: set[str] = set()
        dense_ranks: set[int] = set()
        reranker_ranks: set[int] = set()
        selected_docids = {row.docid for row in documents}
        for row in raw_candidates:
            assert isinstance(row, Mapping)
            passage_id = row.get("passage_id")
            candidate_docid = row.get("docid")
            dense_rank = row.get("dense_rank")
            reranker_rank = row.get("reranker_rank")
            dense_score = row.get("dense_score")
            reranker_score = row.get("reranker_score")
            if (
                not isinstance(passage_id, str)
                or not passage_id
                or not isinstance(candidate_docid, str)
                or not candidate_docid
                or type(dense_rank) is not int
                or type(reranker_rank) is not int
                or isinstance(dense_score, bool)
                or not isinstance(dense_score, (int, float))
                or not math.isfinite(float(dense_score))
                or isinstance(reranker_score, bool)
                or not isinstance(reranker_score, (int, float))
                or not math.isfinite(float(reranker_score))
                or type(row.get("seen_document")) is not bool
                or type(row.get("selected_document")) is not bool
                or row["seen_document"] != (candidate_docid in seen_docids)
                or row["selected_document"] != (candidate_docid in selected_docids)
            ):
                raise ValueError("checkpoint ranked candidate provenance is invalid")
            passage_ids.add(passage_id)
            dense_ranks.add(dense_rank)
            reranker_ranks.add(reranker_rank)
        expected_ranks = set(range(1, FIXED_RERANK_PASSAGES + 1))
        if (
            len(passage_ids) != FIXED_RERANK_PASSAGES
            or dense_ranks != expected_ranks
            or reranker_ranks != expected_ranks
        ):
            raise ValueError("checkpoint ranked candidate ranks are invalid")
        ranked_rows = sorted(raw_candidates, key=lambda value: value["reranker_rank"])
        best_candidate_by_docid: dict[str, Mapping[str, Any]] = {}
        for row in ranked_rows:
            candidate_docid = str(row["docid"])
            best_candidate_by_docid.setdefault(candidate_docid, row)
        for document in documents:
            best = best_candidate_by_docid.get(document.docid)
            if (
                best is None
                or document.best_passage_id != best["passage_id"]
                or not math.isclose(
                    document.score,
                    float(best["reranker_score"]),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ):
                raise ValueError(
                    "checkpoint best passage does not match reranked candidates"
                )
        expected_documents: list[str] = []
        unavailable = set(seen_docids)
        for row in ranked_rows:
            candidate_docid = str(row["docid"])
            if candidate_docid in unavailable:
                continue
            unavailable.add(candidate_docid)
            expected_documents.append(candidate_docid)
            if len(expected_documents) == limit:
                break
        if selected_ids_in_order != tuple(expected_documents):
            raise ValueError("checkpoint documents are not the reranked top unseen")
        return tuple(documents)

    def __call__(
        self,
        pool: CachedPassagePool,
        query: str,
        *,
        seen_docids: set[str],
        limit: int,
    ) -> tuple[CachedDocument, ...]:
        path = self._next_path(pool.qid)
        query_sha256 = _sha256_text(query)
        seen_sha256 = self._seen_sha256(seen_docids)
        cached = self._load_checkpoint(
            path,
            qid=pool.qid,
            query_sha256=query_sha256,
            seen_sha256=seen_sha256,
            seen_docids=seen_docids,
            limit=limit,
        )
        if cached is not None:
            self.checkpoint_hits += 1
            return cached

        started = time.monotonic()
        dense_candidates = tuple(self.dense_candidates(query))
        result = rerank_fixed_passages(
            query,
            dense_candidates,
            self.reranker,
            seen_docids=seen_docids,
            document_limit=limit,
        )
        selected_docids = {row.docid for row in result.selected_documents}
        dense_rank_by_passage = {
            row.passage.passage_id: (rank, row.score)
            for rank, row in enumerate(
                dense_candidates[:FIXED_RERANK_PASSAGES], start=1
            )
        }
        ranked_candidates = []
        for reranker_rank, row in enumerate(result.ranked_passages, start=1):
            dense_rank, dense_score = dense_rank_by_passage[row.passage.passage_id]
            ranked_candidates.append(
                {
                    "passage_id": row.passage.passage_id,
                    "docid": row.passage.docid,
                    "dense_rank": dense_rank,
                    "dense_score": dense_score,
                    "reranker_rank": reranker_rank,
                    "reranker_score": row.score,
                    "seen_document": row.passage.docid in seen_docids,
                    "selected_document": row.passage.docid in selected_docids,
                }
            )
        passage_map = self.document_passages(selected_docids)
        if set(passage_map) != selected_docids:
            raise ValueError(
                "document loader did not return exactly selected documents"
            )

        documents: list[CachedDocument] = []
        payload_documents: list[dict[str, Any]] = []
        for selected in result.selected_documents:
            passages = tuple(passage_map[selected.docid])
            if not passages or any(row.docid != selected.docid for row in passages):
                raise ValueError("loaded document passages are invalid")
            if selected.best_passage.passage_id not in {
                row.passage_id for row in passages
            }:
                raise ValueError("best reranked passage is absent from full document")
            document = BUDGET.CachedDocument(
                docid=selected.docid,
                source_locator=selected.docid,
                score=selected.reranker_score,
                best_passage_id=selected.best_passage.passage_id,
                passage_ids=tuple(row.passage_id for row in passages),
                passages=passages,
                extraction_scope="fixed500_full_document",
            )
            documents.append(document)
            payload_documents.append(
                {
                    "docid": document.docid,
                    "source_locator": document.source_locator,
                    "score": document.score,
                    "best_passage_id": document.best_passage_id,
                    "passages": [_passage_payload(row) for row in passages],
                }
            )
        BUDGET._checkpoint(
            path,
            {
                "schema": SCHEMA,
                "status": "documents_prepared",
                "qid": pool.qid,
                "query_sha256": query_sha256,
                "seen_docids_sha256": seen_sha256,
                "candidate_count": result.candidate_count,
                "document_limit": limit,
                "ranked_candidates": ranked_candidates,
                "documents": payload_documents,
            },
        )
        self.searches_executed += 1
        self.reranker_pairs += result.candidate_count
        self.search_seconds += time.monotonic() - started
        return tuple(documents)

    def sanitized_metrics(self) -> dict[str, int | float]:
        return {
            "searches_executed": self.searches_executed,
            "checkpoint_hits": self.checkpoint_hits,
            "reranker_pairs": self.reranker_pairs,
            "search_seconds": self.search_seconds,
        }


@dataclass(frozen=True, slots=True)
class _CandidateRecord:
    scored: ScoredPassage
    original_rank: int | None = None
    dense_rank: int | None = None
    lexical_rank: int | None = None
    fusion_score: float | None = None


class StagedCandidateDocumentSearch:
    """Rerank 500 passages with a per-assignment original-pool first stage."""

    def __init__(
        self,
        *,
        run_dir: Path,
        candidate_identity: str,
        policy: CandidatePolicy,
        original_candidates: OriginalCandidates,
        dense_candidates: DenseCandidates,
        lexical_candidates: LexicalCandidates | None,
        reranker: Reranker,
        document_passages: DocumentPassages,
    ) -> None:
        if policy not in {"raw_then_dense", "raw_then_hybrid"}:
            raise ValueError("unknown staged candidate policy")
        if not isinstance(candidate_identity, str) or not candidate_identity:
            raise ValueError("candidate identity must be non-empty")
        if policy == "raw_then_hybrid" and lexical_candidates is None:
            raise ValueError("hybrid policy requires lexical candidates")
        self.run_dir = Path(run_dir)
        BUDGET.ensure_ignored_path(self.run_dir)
        self.policy = policy
        self.candidate_identity = candidate_identity
        self.original_candidates = original_candidates
        self.dense_candidates = dense_candidates
        self.lexical_candidates = lexical_candidates
        self.reranker = reranker
        self.document_passages = document_passages
        self._search_counts: dict[str, int] = {}
        self._active_assignment: dict[str, str] = {}
        self._assignment_attempts: dict[tuple[str, str], int] = {}
        self.searches_executed = 0
        self.checkpoint_hits = 0
        self.reranker_pairs = 0
        self.search_seconds = 0.0
        self.stage_counts: Counter[str] = Counter()

    def begin_assignment(
        self,
        pool: CachedPassagePool,
        assignment: Any,
    ) -> None:
        assignment_id = getattr(assignment, "assignment_id", None)
        if not isinstance(assignment_id, str) or not assignment_id:
            raise ValueError("candidate search assignment ID is invalid")
        verify_query = getattr(self.original_candidates, "verify_query", None)
        if callable(verify_query):
            verify_query(pool.qid, pool.question_sha256)
        self._active_assignment[pool.qid] = assignment_id
        self._assignment_attempts.setdefault((pool.qid, assignment_id), 0)

    def _next_context(self, qid: str) -> tuple[Path, str, str]:
        assignment_id = self._active_assignment.get(qid)
        if assignment_id is None:
            raise RuntimeError("begin_assignment must precede staged search")
        key = (qid, assignment_id)
        attempt = self._assignment_attempts.get(key, 0) + 1
        self._assignment_attempts[key] = attempt
        stage = (
            "original_top100_dense_fill"
            if attempt == 1
            else (
                "dense_fallback"
                if self.policy == "raw_then_dense"
                else "hybrid_fallback"
            )
        )
        number = self._search_counts.get(qid, 0) + 1
        self._search_counts[qid] = number
        path = self.run_dir / qid / f"search-{number:02d}" / "documents.json"
        return path, assignment_id, stage

    @staticmethod
    def _unique_ranked(
        rows: Sequence[ScoredPassage],
        *,
        minimum: int,
        label: str,
    ) -> tuple[ScoredPassage, ...]:
        unique: list[ScoredPassage] = []
        seen: set[str] = set()
        for row in rows:
            if not isinstance(row, ScoredPassage):
                raise TypeError(f"{label} candidates must be scored passages")
            passage_id = row.passage.passage_id
            if passage_id in seen:
                continue
            if not math.isfinite(row.score):
                raise ValueError(f"{label} candidate score is invalid")
            seen.add(passage_id)
            unique.append(row)
        if len(unique) < minimum:
            raise ValueError(f"{label} returned fewer than {minimum} unique passages")
        return tuple(unique)

    def _first_stage(self, qid: str, query: str) -> tuple[_CandidateRecord, ...]:
        original = self._unique_ranked(
            self.original_candidates(qid), minimum=100, label="original"
        )[:100]
        dense = self._unique_ranked(
            self.dense_candidates(query),
            minimum=FIXED_RERANK_PASSAGES,
            label="dense",
        )
        dense_rank = {
            row.passage.passage_id: rank for rank, row in enumerate(dense, start=1)
        }
        records: list[_CandidateRecord] = []
        used: set[str] = set()
        for rank, row in enumerate(original, start=1):
            passage_id = row.passage.passage_id
            used.add(passage_id)
            records.append(
                _CandidateRecord(
                    row,
                    original_rank=rank,
                    dense_rank=dense_rank.get(passage_id),
                )
            )
        for rank, row in enumerate(dense, start=1):
            passage_id = row.passage.passage_id
            if passage_id in used:
                continue
            used.add(passage_id)
            records.append(_CandidateRecord(row, dense_rank=rank))
            if len(records) == FIXED_RERANK_PASSAGES:
                break
        if len(records) != FIXED_RERANK_PASSAGES:
            raise ValueError("original+dense stage could not fill 500 passages")
        return tuple(records)

    def _dense_fallback(self, query: str) -> tuple[_CandidateRecord, ...]:
        dense = self._unique_ranked(
            self.dense_candidates(query),
            minimum=FIXED_RERANK_PASSAGES,
            label="dense",
        )[:FIXED_RERANK_PASSAGES]
        return tuple(
            _CandidateRecord(row, dense_rank=rank)
            for rank, row in enumerate(dense, start=1)
        )

    def _hybrid_fallback(self, query: str) -> tuple[_CandidateRecord, ...]:
        dense = self._unique_ranked(
            self.dense_candidates(query),
            minimum=FIXED_RERANK_PASSAGES,
            label="dense",
        )[:FIXED_RERANK_PASSAGES]
        assert self.lexical_candidates is not None
        lexical = self._unique_ranked(
            self.lexical_candidates(query),
            minimum=FIXED_RERANK_PASSAGES,
            label="lexical",
        )[:FIXED_RERANK_PASSAGES]
        passages: dict[str, Passage] = {}
        dense_ranks: dict[str, int] = {}
        lexical_ranks: dict[str, int] = {}
        fusion: defaultdict[str, float] = defaultdict(float)
        for rank, row in enumerate(dense, start=1):
            passage_id = row.passage.passage_id
            passages[passage_id] = row.passage
            dense_ranks[passage_id] = rank
            fusion[passage_id] += 1.0 / (RRF_RANK_CONSTANT + rank)
        for rank, row in enumerate(lexical, start=1):
            passage_id = row.passage.passage_id
            passages.setdefault(passage_id, row.passage)
            lexical_ranks[passage_id] = rank
            fusion[passage_id] += 1.0 / (RRF_RANK_CONSTANT + rank)
        ordered = sorted(fusion, key=lambda item: (-fusion[item], item))
        if len(ordered) < FIXED_RERANK_PASSAGES:
            raise ValueError("hybrid union returned fewer than 500 passages")
        return tuple(
            _CandidateRecord(
                ScoredPassage(passages[passage_id], fusion[passage_id]),
                dense_rank=dense_ranks.get(passage_id),
                lexical_rank=lexical_ranks.get(passage_id),
                fusion_score=fusion[passage_id],
            )
            for passage_id in ordered[:FIXED_RERANK_PASSAGES]
        )

    def _records(
        self, *, qid: str, query: str, stage: str
    ) -> tuple[_CandidateRecord, ...]:
        if stage == "original_top100_dense_fill":
            return self._first_stage(qid, query)
        if stage == "dense_fallback":
            return self._dense_fallback(query)
        if stage == "hybrid_fallback":
            return self._hybrid_fallback(query)
        raise AssertionError("unreachable candidate stage")

    @staticmethod
    def _seen_sha256(seen_docids: set[str]) -> str:
        return _sha256_bytes(_canonical_json(sorted(seen_docids)))

    def _load_checkpoint(
        self,
        path: Path,
        *,
        qid: str,
        assignment_id: str,
        stage: str,
        query_sha256: str,
        seen_sha256: str,
        seen_docids: set[str],
        limit: int,
    ) -> tuple[CachedDocument, ...] | None:
        if not path.exists():
            return None
        value = _read_object(path)
        if (
            value.get("schema") != SCHEMA
            or value.get("status") != "documents_prepared"
            or value.get("qid") != qid
            or value.get("assignment_id") != assignment_id
            or value.get("candidate_policy") != self.policy
            or value.get("candidate_identity") != self.candidate_identity
            or not isinstance(value.get("candidate_input_sha256"), str)
            or len(value["candidate_input_sha256"]) != 64
            or value.get("candidate_stage") != stage
            or value.get("query_sha256") != query_sha256
            or value.get("seen_docids_sha256") != seen_sha256
            or value.get("candidate_count") != FIXED_RERANK_PASSAGES
            or value.get("document_limit") != limit
        ):
            raise RuntimeError("staged candidate checkpoint does not match inputs")
        raw_documents = value.get("documents")
        raw_candidates = value.get("ranked_candidates")
        if not isinstance(raw_documents, list) or not isinstance(raw_candidates, list):
            raise ValueError("staged candidate checkpoint is invalid")
        if len(raw_candidates) != FIXED_RERANK_PASSAGES:
            raise ValueError("staged ranked candidates are invalid")
        documents: list[CachedDocument] = []
        for raw in raw_documents:
            if not isinstance(raw, Mapping):
                raise ValueError("staged checkpoint document is invalid")
            passages_raw = raw.get("passages")
            if not isinstance(passages_raw, list) or not passages_raw:
                raise ValueError("staged checkpoint passages are invalid")
            passages = tuple(_passage_from_payload(row) for row in passages_raw)
            docid = str(raw.get("docid", ""))
            best_passage_id = str(raw.get("best_passage_id", ""))
            if (
                not docid
                or docid in seen_docids
                or any(row.docid != docid for row in passages)
                or best_passage_id not in {row.passage_id for row in passages}
            ):
                raise ValueError("staged checkpoint document provenance is invalid")
            documents.append(
                BUDGET.CachedDocument(
                    docid=docid,
                    source_locator=str(raw.get("source_locator", docid)),
                    score=float(raw["score"]),
                    best_passage_id=best_passage_id,
                    passage_ids=tuple(row.passage_id for row in passages),
                    passages=passages,
                    extraction_scope="staged500_full_document",
                )
            )
        if len(documents) > limit or len({row.docid for row in documents}) != len(
            documents
        ):
            raise ValueError("staged checkpoint exceeds the document budget")
        expected_fields = {
            "passage_id",
            "docid",
            "candidate_rank",
            "text_sha256",
            "original_rank",
            "dense_rank",
            "lexical_rank",
            "fusion_score",
            "reranker_rank",
            "reranker_score",
            "seen_document",
            "selected_document",
        }
        selected_docids = {row.docid for row in documents}
        passage_ids: set[str] = set()
        candidate_ranks: set[int] = set()
        reranker_ranks: set[int] = set()
        for row in raw_candidates:
            if not isinstance(row, Mapping) or set(row) != expected_fields:
                raise ValueError("staged ranked candidate fields are invalid")
            passage_id = row.get("passage_id")
            candidate_docid = row.get("docid")
            candidate_rank = row.get("candidate_rank")
            text_sha256 = row.get("text_sha256")
            reranker_rank = row.get("reranker_rank")
            reranker_score = row.get("reranker_score")
            source_ranks = (
                row.get("original_rank"),
                row.get("dense_rank"),
                row.get("lexical_rank"),
            )
            fusion_score = row.get("fusion_score")
            if (
                not isinstance(passage_id, str)
                or not passage_id
                or not isinstance(candidate_docid, str)
                or not candidate_docid
                or type(candidate_rank) is not int
                or not isinstance(text_sha256, str)
                or len(text_sha256) != 64
                or type(reranker_rank) is not int
                or isinstance(reranker_score, bool)
                or not isinstance(reranker_score, (int, float))
                or not math.isfinite(float(reranker_score))
                or any(
                    rank is not None and (type(rank) is not int or rank <= 0)
                    for rank in source_ranks
                )
                or (
                    fusion_score is not None
                    and (
                        isinstance(fusion_score, bool)
                        or not isinstance(fusion_score, (int, float))
                        or not math.isfinite(float(fusion_score))
                    )
                )
                or type(row.get("seen_document")) is not bool
                or type(row.get("selected_document")) is not bool
                or row["seen_document"] != (candidate_docid in seen_docids)
                or row["selected_document"] != (candidate_docid in selected_docids)
            ):
                raise ValueError("staged ranked candidate provenance is invalid")
            passage_ids.add(passage_id)
            candidate_ranks.add(candidate_rank)
            reranker_ranks.add(reranker_rank)
        expected_ranks = set(range(1, FIXED_RERANK_PASSAGES + 1))
        if (
            len(passage_ids) != FIXED_RERANK_PASSAGES
            or candidate_ranks != expected_ranks
            or reranker_ranks != expected_ranks
        ):
            raise ValueError("staged ranked candidate ranks are invalid")
        candidate_rows = sorted(raw_candidates, key=lambda row: row["candidate_rank"])
        candidate_input_sha256 = _sha256_bytes(
            _canonical_json(
                [
                    {
                        "passage_id": row["passage_id"],
                        "text_sha256": row["text_sha256"],
                        "original_rank": row["original_rank"],
                        "dense_rank": row["dense_rank"],
                        "lexical_rank": row["lexical_rank"],
                        "fusion_score": row["fusion_score"],
                    }
                    for row in candidate_rows
                ]
            )
        )
        if candidate_input_sha256 != value["candidate_input_sha256"]:
            raise ValueError("staged candidate input identity is invalid")
        ranked_rows = sorted(raw_candidates, key=lambda row: row["reranker_rank"])
        best_by_docid: dict[str, Mapping[str, Any]] = {}
        for row in ranked_rows:
            best_by_docid.setdefault(str(row["docid"]), row)
        for document in documents:
            best = best_by_docid.get(document.docid)
            if (
                best is None
                or document.best_passage_id != best["passage_id"]
                or not math.isclose(
                    document.score,
                    float(best["reranker_score"]),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ):
                raise ValueError("staged checkpoint best passage is invalid")
        expected_documents: list[str] = []
        unavailable = set(seen_docids)
        for row in ranked_rows:
            docid = str(row["docid"])
            if docid in unavailable:
                continue
            unavailable.add(docid)
            expected_documents.append(docid)
            if len(expected_documents) == limit:
                break
        if tuple(row.docid for row in documents) != tuple(expected_documents):
            raise ValueError(
                "staged checkpoint documents are not the reranked top unseen"
            )
        return tuple(documents)

    def __call__(
        self,
        pool: CachedPassagePool,
        query: str,
        *,
        seen_docids: set[str],
        limit: int,
    ) -> tuple[CachedDocument, ...]:
        path, assignment_id, stage = self._next_context(pool.qid)
        query_sha256 = _sha256_text(query)
        seen_sha256 = self._seen_sha256(seen_docids)
        cached = self._load_checkpoint(
            path,
            qid=pool.qid,
            assignment_id=assignment_id,
            stage=stage,
            query_sha256=query_sha256,
            seen_sha256=seen_sha256,
            seen_docids=seen_docids,
            limit=limit,
        )
        if cached is not None:
            self.checkpoint_hits += 1
            return cached

        started = time.monotonic()
        records = self._records(qid=pool.qid, query=query, stage=stage)
        result = rerank_fixed_passages(
            query,
            tuple(row.scored for row in records),
            self.reranker,
            seen_docids=seen_docids,
            document_limit=limit,
        )
        record_by_id = {row.scored.passage.passage_id: row for row in records}
        candidate_rank_by_id = {
            row.scored.passage.passage_id: rank
            for rank, row in enumerate(records, start=1)
        }
        selected_docids = {row.docid for row in result.selected_documents}
        candidate_input_sha256 = _sha256_bytes(
            _canonical_json(
                [
                    {
                        "passage_id": record.scored.passage.passage_id,
                        "text_sha256": record.scored.passage.text_sha256,
                        "original_rank": record.original_rank,
                        "dense_rank": record.dense_rank,
                        "lexical_rank": record.lexical_rank,
                        "fusion_score": record.fusion_score,
                    }
                    for record in records
                ]
            )
        )
        ranked_candidates: list[dict[str, Any]] = []
        for reranker_rank, row in enumerate(result.ranked_passages, start=1):
            record = record_by_id[row.passage.passage_id]
            ranked_candidates.append(
                {
                    "passage_id": row.passage.passage_id,
                    "docid": row.passage.docid,
                    "candidate_rank": candidate_rank_by_id[row.passage.passage_id],
                    "text_sha256": row.passage.text_sha256,
                    "original_rank": record.original_rank,
                    "dense_rank": record.dense_rank,
                    "lexical_rank": record.lexical_rank,
                    "fusion_score": record.fusion_score,
                    "reranker_rank": reranker_rank,
                    "reranker_score": row.score,
                    "seen_document": row.passage.docid in seen_docids,
                    "selected_document": row.passage.docid in selected_docids,
                }
            )
        passage_map = self.document_passages(selected_docids)
        if set(passage_map) != selected_docids:
            raise ValueError("document loader did not return selected documents")
        documents: list[CachedDocument] = []
        payload_documents: list[dict[str, Any]] = []
        for selected in result.selected_documents:
            passages = tuple(passage_map[selected.docid])
            if not passages or selected.best_passage.passage_id not in {
                row.passage_id for row in passages
            }:
                raise ValueError("selected best passage is absent from full document")
            document = BUDGET.CachedDocument(
                docid=selected.docid,
                source_locator=selected.docid,
                score=selected.reranker_score,
                best_passage_id=selected.best_passage.passage_id,
                passage_ids=tuple(row.passage_id for row in passages),
                passages=passages,
                extraction_scope="staged500_full_document",
            )
            documents.append(document)
            payload_documents.append(
                {
                    "docid": document.docid,
                    "source_locator": document.source_locator,
                    "score": document.score,
                    "best_passage_id": document.best_passage_id,
                    "passages": [_passage_payload(row) for row in passages],
                }
            )
        BUDGET._checkpoint(
            path,
            {
                "schema": SCHEMA,
                "status": "documents_prepared",
                "qid": pool.qid,
                "assignment_id": assignment_id,
                "candidate_policy": self.policy,
                "candidate_identity": self.candidate_identity,
                "candidate_input_sha256": candidate_input_sha256,
                "candidate_stage": stage,
                "query_sha256": query_sha256,
                "seen_docids_sha256": seen_sha256,
                "candidate_count": result.candidate_count,
                "document_limit": limit,
                "ranked_candidates": ranked_candidates,
                "documents": payload_documents,
            },
        )
        self.searches_executed += 1
        self.reranker_pairs += result.candidate_count
        self.search_seconds += time.monotonic() - started
        self.stage_counts[stage] += 1
        return tuple(documents)

    def sanitized_metrics(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "searches_executed": self.searches_executed,
            "checkpoint_hits": self.checkpoint_hits,
            "reranker_pairs": self.reranker_pairs,
            "search_seconds": self.search_seconds,
            "stage_counts": dict(sorted(self.stage_counts.items())),
        }


class LocalFullCorpusRuntime:
    """Lazy, cache-aware dense retrieval and portable Transformers reranking."""

    def __init__(
        self,
        *,
        index_inputs_path: Path,
        device: str = "auto",
        artifact_store: ArtifactStore | None = None,
    ) -> None:
        self.index_inputs_path = Path(index_inputs_path)
        self.index = _read_object(self.index_inputs_path)
        raw_shards = self.index.get("shards")
        if not isinstance(raw_shards, list) or len(raw_shards) != 7:
            raise ValueError("full index must contain exactly seven shards")
        self.raw_shards = tuple(raw_shards)
        self.runtime = resolve_reranker_runtime(device)
        self.dense_device: Literal["cpu", "cuda"] = (
            "cuda" if self.runtime.device == "cuda" else "cpu"
        )
        self.store = artifact_store or ArtifactStore.from_env()
        self.embedding_cache = QueryEmbeddingCache(
            self.store,
            namespace=self.store.namespace,
        )
        self._shards: tuple[tuple[Path, tuple[Passage, ...]], ...] | None = None
        self._documents: dict[str, tuple[Passage, ...]] | None = None
        self._embedding_model: Any | None = None
        self._reranker: QwenReranker | None = None
        self._lexical_index: BM25Index | None = None
        self.embedding_cache_hits = 0
        self.embedding_cache_misses = 0
        self.dense_seconds = 0.0
        self.lexical_build_seconds = 0.0
        self.lexical_search_seconds = 0.0

    @property
    def reranker(self) -> QwenReranker:
        if self._reranker is None:
            self._reranker = QwenReranker.from_registry(
                "qwen3_0_6b",
                max_input_tokens=4096,
                device=self.runtime.device,
            )
        return self._reranker

    def _load_shards(self) -> tuple[tuple[Path, tuple[Passage, ...]], ...]:
        if self._shards is not None:
            return self._shards
        loaded: list[tuple[Path, tuple[Passage, ...]]] = []
        for raw in self.raw_shards:
            if not isinstance(raw, Mapping):
                raise ValueError("full-index shard record is invalid")
            manifest = Path(str(raw.get("embedding_manifest_path", "")))
            passage_path = Path(str(raw.get("passage_path", "")))
            if not manifest.is_file() or not passage_path.is_file():
                raise ValueError("full-index shard artifact is unavailable")
            loaded.append((manifest, tuple(load_validated_passages(passage_path))))
        self._shards = tuple(loaded)
        return self._shards

    def _embedding_identity(self, query: str) -> QueryEmbeddingIdentity:
        spec = load_model_registry()["qwen3_8b"]
        dtype = "float16" if self.runtime.device != "cpu" else "float32"
        if spec.dimension is None:
            raise ValueError("Qwen embedding dimension is missing from registry")
        if spec.max_input_tokens is None:
            raise ValueError("Qwen embedding token limit is missing from registry")
        return QueryEmbeddingIdentity(
            model_id=spec.model_id,
            model_revision=spec.revision,
            tokenizer_revision=spec.tokenizer_revision or spec.revision,
            query_instruction=spec.query_instruction,
            query_template=spec.query_template
            or "Instruct: {instruction}\nQuery: {text}",
            pooling=spec.pooling,
            max_input_tokens=spec.max_input_tokens,
            normalize=spec.normalize,
            inference_dtype=dtype,
            model_batch_size=spec.batch_size,
            dimension=spec.dimension,
            output_dtype="float32",
            text_sha256=(_sha256_text(query),),
        )

    def _query_vector(self, query: str) -> np.ndarray:
        identity = self._embedding_identity(query)
        try:
            cached = self.embedding_cache.read(identity)
        except ArtifactStoreRemoteError:
            cached = None
            warnings.warn(
                "remote query-embedding cache unavailable; continuing with L1/model",
                RuntimeWarning,
                stacklevel=2,
            )
        if cached is not None:
            self.embedding_cache_hits += 1
            return cached
        self.embedding_cache_misses += 1
        if self._embedding_model is None:
            import torch  # type: ignore[import-not-found]

            dtype = torch.float16 if self.runtime.device != "cpu" else torch.float32
            inference_dtype = "float16" if self.runtime.device != "cpu" else "float32"
            self._embedding_model = load_embedding_model(
                "qwen3_8b",
                device=self.runtime.device,
                dtype=dtype,
                inference_dtype=inference_dtype,
                batch_size=4,
            )
        vectors = np.asarray(
            self._embedding_model.embed_queries([query]),
            dtype=np.float32,
        )
        self.embedding_cache.write(identity, vectors)
        return vectors

    def dense_candidates(self, query: str) -> tuple[ScoredPassage, ...]:
        started = time.monotonic()
        rankings = rank_exact_manifests(
            self._query_vector(query),
            self._load_shards(),
            top_documents=500,
            passages_per_document=8,
            device=self.dense_device,
            query_batch_size=1,
            normalized=True,
        )
        if len(rankings) != 1:
            raise ValueError("dense retrieval did not return one query ranking")
        candidates = [
            passage for document in rankings[0] for passage in document.passages
        ]
        candidates.sort(key=lambda row: (-row.score, row.passage.passage_id))
        self.dense_seconds += time.monotonic() - started
        if len(candidates) < FIXED_RERANK_PASSAGES:
            raise ValueError("dense retrieval returned fewer than 500 passages")
        return tuple(candidates)

    def lexical_candidates(self, query: str) -> tuple[ScoredPassage, ...]:
        if self._lexical_index is None:
            started = time.monotonic()
            self._lexical_index = BM25Index(
                passage
                for _manifest, passages in self._load_shards()
                for passage in passages
            )
            self.lexical_build_seconds += time.monotonic() - started
        started = time.monotonic()
        candidates = self._lexical_index.search(query, k=FIXED_RERANK_PASSAGES)
        self.lexical_search_seconds += time.monotonic() - started
        if len(candidates) < FIXED_RERANK_PASSAGES:
            raise ValueError("lexical retrieval returned fewer than 500 passages")
        return candidates

    def document_passages(self, docids: set[str]) -> dict[str, tuple[Passage, ...]]:
        if self._documents is None:
            rows: dict[str, list[Passage]] = {}
            for _manifest, passages in self._load_shards():
                for passage in passages:
                    rows.setdefault(passage.docid, []).append(passage)
            self._documents = {
                docid: tuple(
                    sorted(
                        passages,
                        key=lambda row: (
                            row.ordinal,
                            row.start_char,
                            row.passage_id,
                        ),
                    )
                )
                for docid, passages in rows.items()
            }
        missing = docids.difference(self._documents)
        if missing:
            raise ValueError("selected document is absent from corpus passages")
        return {docid: self._documents[docid] for docid in docids}

    def sanitized_metrics(self) -> dict[str, Any]:
        reranker_stats = (
            self._reranker.last_stats.as_dict() if self._reranker is not None else None
        )
        return {
            "backend": self.runtime.backend,
            "device": self.runtime.device,
            "dense_device": self.dense_device,
            "embedding_cache_hits": self.embedding_cache_hits,
            "embedding_cache_misses": self.embedding_cache_misses,
            "dense_seconds": self.dense_seconds,
            "lexical_build_seconds": self.lexical_build_seconds,
            "lexical_search_seconds": self.lexical_search_seconds,
            "latest_reranker_stats": reranker_stats,
        }


def _query_rows(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("English query row must be an object")
        qid = value.get("qid")
        query = value.get("query")
        if (
            not isinstance(qid, str)
            or not qid.startswith("en-")
            or not isinstance(query, str)
            or not query.strip()
        ):
            raise ValueError("English query row is invalid")
        rows.append({"qid": qid, "query": query})
    if len(rows) != EXPECTED_ENGLISH_QUERIES:
        raise ValueError("regression requires exactly 50 English queries")
    if len({row["qid"] for row in rows}) != len(rows):
        raise ValueError("English query IDs must be unique")
    return rows


def _query_rows_from_state(state: Mapping[str, Any]) -> list[dict[str, str]]:
    items = state.get("items")
    if not isinstance(items, list):
        raise ValueError("prior state items are invalid")
    rows: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError("prior state item is invalid")
        qid = item.get("qid")
        query = item.get("question")
        if (
            not isinstance(qid, str)
            or not qid.startswith("en-")
            or not isinstance(query, str)
            or not query.strip()
            or item.get("question_sha256") != _sha256_text(query)
        ):
            raise ValueError("prior state English query is invalid")
        rows.append({"qid": qid, "query": query})
    if len(rows) != EXPECTED_ENGLISH_QUERIES:
        raise ValueError("regression requires exactly 50 English queries")
    if len({row["qid"] for row in rows}) != len(rows):
        raise ValueError("English query IDs must be unique")
    return rows


def _incremental_pool_from_state(
    base: CachedPassagePool,
    state_item: Mapping[str, Any],
) -> CachedPassagePool:
    """Carry prior grounded facts and the full read-document ledger forward."""

    if state_item.get("qid") != base.qid:
        raise ValueError("prior state item does not match cached pool")
    raw_documents = state_item.get("documents")
    if not isinstance(raw_documents, list):
        raise ValueError("prior state documents are invalid")
    allowed_requirements = {row.requirement_id for row in base.original_requirements}
    documents: list[str] = []
    facts: list[OriginalFact] = []
    fact_ids: set[str] = set()
    legacy_fact_ids: dict[str, list[str]] = {}
    fact_requirement_links: dict[str, set[str]] = {}
    invalid_support_count = base.prior_invalid_support_count
    for raw_document in raw_documents:
        if not isinstance(raw_document, Mapping):
            raise ValueError("prior state document is invalid")
        round_number = raw_document.get("round")
        document_rank = raw_document.get("doc_rank")
        docid = raw_document.get("docid")
        if (
            type(round_number) is not int
            or round_number <= 0
            or type(document_rank) is not int
            or document_rank <= 0
            or not isinstance(docid, str)
            or not docid
        ):
            raise ValueError("prior state document provenance is invalid")
        if docid not in documents:
            documents.append(docid)
        raw_facts = raw_document.get("facts", [])
        if not isinstance(raw_facts, list):
            raise ValueError("prior state facts are invalid")
        for raw_fact in raw_facts:
            if not isinstance(raw_fact, Mapping):
                raise ValueError("prior state fact is invalid")
            local_id = raw_fact.get("fact_id")
            claim = raw_fact.get("claim")
            quote = raw_fact.get("exact_quote")
            passage_id = raw_fact.get("passage_id")
            links = raw_fact.get("requirement_ids")
            if (
                not isinstance(local_id, str)
                or not local_id
                or not isinstance(claim, str)
                or not claim.strip()
                or not isinstance(quote, str)
                or not quote.strip()
                or not isinstance(passage_id, str)
                or not passage_id
                or not isinstance(links, list)
                or any(not isinstance(link, str) or not link for link in links)
                or not set(links) <= allowed_requirements
            ):
                raise ValueError("prior state fact provenance is invalid")
            fact_id = f"R{round_number}D{document_rank}{local_id}"
            if fact_id in fact_ids:
                raise ValueError("prior state fact IDs are duplicated")
            facts.append(
                BUDGET.OriginalFact(
                    fact_id=fact_id,
                    claim=claim.strip(),
                    exact_quote=quote.strip(),
                    passage_id=passage_id,
                    requirement_ids=tuple(links),
                )
            )
            fact_ids.add(fact_id)
            fact_requirement_links[fact_id] = set(links)
            legacy_fact_ids.setdefault(f"D{document_rank}{local_id}", []).append(
                fact_id
            )
    requirements = base.original_requirements
    reflection = state_item.get("reflection")
    if reflection is not None:
        if not isinstance(reflection, Mapping):
            raise ValueError("prior state reflection is invalid")
        raw_evidence = reflection.get("requirements")
        if not isinstance(raw_evidence, list):
            raise ValueError("prior state requirement evidence is invalid")
        evidence_by_id: dict[str, Mapping[str, Any]] = {}
        for row in raw_evidence:
            if not isinstance(row, Mapping):
                raise ValueError("prior state requirement evidence row is invalid")
            requirement_id = row.get("id")
            if (
                not isinstance(requirement_id, str)
                or not requirement_id
                or requirement_id in evidence_by_id
            ):
                raise ValueError("prior state requirement evidence ID is invalid")
            evidence_by_id[requirement_id] = row
        if not set(evidence_by_id) <= allowed_requirements:
            raise ValueError("prior state requirement evidence has an unknown ID")
        restored: list[OriginalRequirement] = []
        for requirement in requirements:
            row = evidence_by_id.get(requirement.requirement_id)
            if row is None:
                restored.append(requirement)
                continue
            status = row.get("status")
            raw_support = row.get("support_fact_ids")
            if (
                status not in {"supported", "partial", "missing", "contradicted"}
                or not isinstance(raw_support, list)
                or any(
                    not isinstance(fact_id, str) or not fact_id
                    for fact_id in raw_support
                )
            ):
                raise ValueError("prior state requirement evidence is invalid")
            normalized_support: list[str] = []
            for raw_fact_id in raw_support:
                if raw_fact_id in fact_ids:
                    normalized_support.append(raw_fact_id)
                    continue
                matches = legacy_fact_ids.get(raw_fact_id, [])
                if len(matches) != 1:
                    raise ValueError("prior state requirement support is invalid")
                normalized_support.append(matches[0])
            support = tuple(dict.fromkeys(normalized_support))
            if len(support) != len(raw_support):
                raise ValueError("prior state requirement support is invalid")
            linked_support = tuple(
                fact_id
                for fact_id in support
                if requirement.requirement_id in fact_requirement_links[fact_id]
            )
            rejected_count = len(support) - len(linked_support)
            invalid_support_count += rejected_count
            normalized_status = status
            if normalized_status in {"supported", "partial"} and not linked_support:
                normalized_status = "missing"
            elif normalized_status == "supported" and rejected_count:
                normalized_status = "partial"
            restored.append(
                replace(
                    requirement,
                    status=normalized_status,
                    support_fact_ids=linked_support,
                )
            )
        requirements = tuple(restored)
    return replace(
        base,
        original_fact_ids=tuple(fact.fact_id for fact in facts),
        original_documents=tuple(documents),
        original_facts=tuple(facts),
        original_requirements=requirements,
        prior_invalid_support_count=invalid_support_count,
        prior_searches=(
            int(state_item["search_count"])
            if type(state_item.get("search_count")) is int
            else base.prior_searches
        ),
    )


def load_incremental_pool(prior_run: Path, qid: str) -> CachedPassagePool:
    """Load one unresolved case with every prior grounded fact and read doc."""

    state = _read_object(prior_run / "state.json")
    items = state.get("items")
    if not isinstance(items, list):
        raise ValueError("prior state items are invalid")
    matches = [
        item for item in items if isinstance(item, Mapping) and item.get("qid") == qid
    ]
    if len(matches) != 1:
        raise ValueError("prior state must contain one matching qid")
    item = matches[0]
    question = item.get("question")
    question_sha256 = item.get("question_sha256")
    if (
        not isinstance(question, str)
        or not question.strip()
        or not isinstance(question_sha256, str)
        or question_sha256 != _sha256_text(question)
    ):
        raise ValueError("prior state question provenance is invalid")
    raw_requirements = item.get("requirements")
    if not isinstance(raw_requirements, list) or not raw_requirements:
        raise ValueError("prior state requirements are invalid")
    requirements: list[OriginalRequirement] = []
    for raw in raw_requirements:
        if not isinstance(raw, Mapping):
            raise ValueError("prior state requirement is invalid")
        requirement_id = raw.get("id")
        need = raw.get("need")
        if (
            not isinstance(requirement_id, str)
            or not requirement_id
            or not isinstance(need, str)
            or not need.strip()
        ):
            raise ValueError("prior state requirement provenance is invalid")
        requirements.append(BUDGET.OriginalRequirement(requirement_id, need))
    if len({row.requirement_id for row in requirements}) != len(requirements):
        raise ValueError("prior state requirement IDs are duplicated")
    base = BUDGET.CachedPassagePool(
        qid=qid,
        question=question,
        question_sha256=question_sha256,
        original_query_verified=True,
        passages=(),
        original_fact_ids=(),
        original_documents=(),
        original_facts=(),
        original_requirements=tuple(requirements),
        prior_searches=1,
    )
    return _incremental_pool_from_state(base, item)


def _pool_payload(pool: CachedPassagePool) -> dict[str, Any]:
    return {
        "qid": pool.qid,
        "question": pool.question,
        "question_sha256": pool.question_sha256,
        "original_query_verified": pool.original_query_verified,
        "prior_searches": pool.prior_searches,
        "prior_invalid_support_count": pool.prior_invalid_support_count,
        "original_documents": list(pool.original_documents),
        "original_requirements": [
            {
                "requirement_id": row.requirement_id,
                "need": row.need,
                "status": row.status,
                "support_fact_ids": list(row.support_fact_ids),
            }
            for row in pool.original_requirements
        ],
        "original_facts": [
            {
                "fact_id": row.fact_id,
                "claim": row.claim,
                "exact_quote": row.exact_quote,
                "passage_id": row.passage_id,
                "requirement_ids": list(row.requirement_ids),
            }
            for row in pool.original_facts
        ],
    }


def _pool_from_payload(value: object) -> CachedPassagePool:
    if not isinstance(value, Mapping):
        raise ValueError("starting pool is invalid")
    requirements_raw = value.get("original_requirements")
    facts_raw = value.get("original_facts")
    documents_raw = value.get("original_documents")
    if (
        not isinstance(requirements_raw, list)
        or not isinstance(facts_raw, list)
        or not isinstance(documents_raw, list)
    ):
        raise ValueError("starting pool collections are invalid")
    requirements = tuple(
        BUDGET.OriginalRequirement(
            str(row["requirement_id"]),
            str(row["need"]),
            str(row.get("status", "missing")),
            tuple(str(item) for item in row.get("support_fact_ids", [])),
        )
        for row in requirements_raw
        if isinstance(row, Mapping)
    )
    facts = tuple(
        BUDGET.OriginalFact(
            fact_id=str(row["fact_id"]),
            claim=str(row["claim"]),
            exact_quote=str(row["exact_quote"]),
            passage_id=str(row["passage_id"]),
            requirement_ids=tuple(str(item) for item in row["requirement_ids"]),
        )
        for row in facts_raw
        if isinstance(row, Mapping) and isinstance(row.get("requirement_ids"), list)
    )
    pool: CachedPassagePool = BUDGET.CachedPassagePool(
        qid=str(value.get("qid", "")),
        question=str(value.get("question", "")),
        question_sha256=str(value.get("question_sha256", "")),
        original_query_verified=value.get("original_query_verified") is True,
        passages=(),
        original_fact_ids=tuple(row.fact_id for row in facts),
        original_documents=tuple(str(item) for item in documents_raw),
        original_facts=facts,
        original_requirements=requirements,
        prior_searches=int(value.get("prior_searches", 0)),
        prior_invalid_support_count=int(value.get("prior_invalid_support_count", 0)),
    )
    if (
        not pool.qid.startswith("en-")
        or not pool.question.strip()
        or pool.question_sha256 != _sha256_text(pool.question)
        or not pool.original_query_verified
        or pool.prior_searches <= 0
        or pool.prior_invalid_support_count < 0
        or not pool.original_requirements
        or len(requirements) != len(requirements_raw)
        or len(facts) != len(facts_raw)
        or len(set(pool.original_documents)) != len(pool.original_documents)
        or len(set(pool.original_fact_ids)) != len(pool.original_fact_ids)
    ):
        raise ValueError("starting pool provenance is invalid")
    return pool


def _write_starting_pools(
    *, prior_run: Path, qids: Sequence[str], output: Path
) -> None:
    payload = {
        "schema": SCHEMA,
        "status": "starting_pools_prepared",
        "prior_state_sha256": _sha256_file(prior_run / "state.json"),
        "pools": [_pool_payload(load_incremental_pool(prior_run, qid)) for qid in qids],
    }
    BUDGET.write_frozen_manifest(output, payload)


def _load_starting_pool(path: Path, qid: str) -> CachedPassagePool:
    value = _read_object(path)
    pools = value.get("pools")
    if value.get("schema") != SCHEMA or not isinstance(pools, list):
        raise ValueError("starting-pool artifact is invalid")
    matches = [
        _pool_from_payload(row)
        for row in pools
        if isinstance(row, Mapping) and row.get("qid") == qid
    ]
    if len(matches) != 1:
        raise ValueError("starting-pool artifact must contain one matching qid")
    return matches[0]


def _treatment_qids(
    state: Mapping[str, Any], query_qids: Sequence[str]
) -> tuple[str, ...]:
    items = state.get("items")
    if not isinstance(items, list) or any(not isinstance(row, dict) for row in items):
        raise ValueError("prior state items are invalid")
    by_qid = {str(row.get("qid")): row for row in items}
    if len(by_qid) != len(items) or set(by_qid) != set(query_qids):
        raise ValueError("prior state does not match English query IDs")
    return tuple(
        qid for qid in query_qids if by_qid[qid].get("decision") != "answer_ready"
    )


def _candidate_retrieval_identity(manifest: Mapping[str, Any]) -> str:
    """Hash only fields that can alter candidate generation or reranking."""

    return _sha256_bytes(
        _canonical_json(
            {
                "schema": SCHEMA,
                "candidate_policy": manifest["candidate_policy"],
                "original_top100_sha256": manifest["original_top100_sha256"],
                "index_inputs_sha256": manifest["index_inputs_sha256"],
                "models": {
                    key: manifest["models"][key]
                    for key in ("embedding", "reranker", "lexical")
                },
                "code_sha256": manifest["code_sha256"],
                "reranker_passages_per_search": manifest["limits"][
                    "reranker_passages_per_search"
                ],
            }
        )
    )


def build_freeze_manifest(
    *,
    queries_path: Path | None,
    index_inputs_path: Path,
    prior_run: Path,
    run_dir: Path,
    max_cost_usd: float = DEFAULT_MAX_COST_USD,
    selected_qids: Sequence[str] | None = None,
    candidate_policy: Literal[
        "dense_only", "raw_then_dense", "raw_then_hybrid"
    ] = "dense_only",
    original_top100_path: Path | None = None,
) -> dict[str, Any]:
    """Freeze a plaintext-free worst-case card for incremental recovery."""

    BUDGET.ensure_ignored_path(run_dir)
    if (
        isinstance(max_cost_usd, bool)
        or not isinstance(max_cost_usd, (int, float))
        or not math.isfinite(float(max_cost_usd))
        or max_cost_usd <= 0
    ):
        raise ValueError("max_cost_usd must be positive and finite")
    if candidate_policy not in {
        "dense_only",
        "raw_then_dense",
        "raw_then_hybrid",
    }:
        raise ValueError("candidate_policy is invalid")
    if candidate_policy != "dense_only" and (
        original_top100_path is None or not original_top100_path.is_file()
    ):
        raise ValueError("staged candidate policy requires original top-100")
    state_path = prior_run / "state.json"
    state = _read_object(state_path)
    if state.get("schema") != "mast-agentic-doc-english-full-state-v1":
        raise ValueError("prior English state schema is invalid")
    queries = (
        _query_rows(queries_path)
        if queries_path is not None
        else _query_rows_from_state(state)
    )
    qids = tuple(row["qid"] for row in queries)
    query_hashes = {row["qid"]: _sha256_text(row["query"]) for row in queries}
    index = _read_object(index_inputs_path)
    shards = index.get("shards")
    if not isinstance(shards, list) or len(shards) != EXPECTED_INDEX_SHARDS:
        raise ValueError("full index must contain exactly seven shards")
    all_treatment_qids = _treatment_qids(state, qids)
    if selected_qids is None:
        treatment_qids = all_treatment_qids
    else:
        if not selected_qids or len(set(selected_qids)) != len(selected_qids):
            raise ValueError("selected_qids must be unique and non-empty")
        allowed_qids = (
            set(qids) if candidate_policy != "dense_only" else set(all_treatment_qids)
        )
        unknown = set(selected_qids).difference(allowed_qids)
        if unknown:
            raise ValueError("selected qid is not eligible for this English run")
        selected = set(selected_qids)
        treatment_qids = tuple(qid for qid in qids if qid in selected)
    if candidate_policy != "dense_only":
        assert original_top100_path is not None
        original_store = OriginalTop100Store(original_top100_path)
        for qid in treatment_qids:
            original_store.verify_query(qid, query_hashes[qid])

    retrieval_path = prior_run / "round-01" / "retrieval.json"
    retrieval = _read_object(retrieval_path)
    retrieval_items = retrieval.get("items")
    if retrieval.get("status") != "retrieved" or not isinstance(retrieval_items, list):
        raise ValueError("prior original-query retrieval is incomplete")
    retrieved_hashes = {
        str(row.get("qid")): row.get("query_sha256")
        for row in retrieval_items
        if isinstance(row, Mapping)
    }
    if retrieved_hashes != query_hashes:
        raise ValueError("untouched original-query provenance mismatch")

    limits = SubresearcherLimits()
    global_limits = GlobalResearchLimits()
    treatment_count = len(treatment_qids)
    state_items = state.get("items")
    assert isinstance(state_items, list)
    by_qid = {
        str(row.get("qid")): row for row in state_items if isinstance(row, Mapping)
    }
    maximum_searches = 0
    maximum_documents = 0
    maximum_logical_calls = 0
    for qid in treatment_qids:
        item = by_qid[qid]
        prior_searches = item.get("search_count")
        raw_documents = item.get("documents")
        if type(prior_searches) is not int or prior_searches <= 0:
            raise ValueError("prior search count is invalid")
        if not isinstance(raw_documents, list):
            raise ValueError("prior document ledger is invalid")
        prior_docids = {
            str(row.get("docid")) for row in raw_documents if isinstance(row, Mapping)
        }
        remaining_searches = min(
            global_limits.max_subresearchers * limits.max_searches,
            global_limits.max_searches - prior_searches,
        )
        remaining_documents = min(
            global_limits.max_subresearchers * limits.max_documents,
            global_limits.max_documents - len(prior_docids),
            remaining_searches * limits.documents_per_search,
        )
        if remaining_searches <= 0 or remaining_documents <= 0:
            raise ValueError("prior run exhausted the coordinated research budget")
        maximum_assignments = min(
            global_limits.max_subresearchers,
            remaining_searches,
            remaining_documents,
        )
        maximum_searches += remaining_searches
        maximum_documents += remaining_documents
        maximum_logical_calls += (
            remaining_documents + remaining_searches + 3 * maximum_assignments + 3
        )
    development_reuse = len(set(treatment_qids).difference(all_treatment_qids))
    carried_forward = len(qids) - len(all_treatment_qids) - development_reuse
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "frozen_before_execution",
        "scope": "incremental_recovery_from_verified_original_search",
        "candidate_policy": candidate_policy,
        "original_top100_sha256": (
            _sha256_file(original_top100_path)
            if original_top100_path is not None
            else None
        ),
        "english_queries": len(qids),
        "carried_forward_answer_ready": carried_forward,
        "development_reuse_of_answer_ready": development_reuse,
        "treatment_queries": treatment_count,
        "treatment_qids": list(treatment_qids),
        "unselected_treatment_queries": (len(all_treatment_qids) - treatment_count),
        "query_source": (
            "separate_plaintext_file"
            if queries_path is not None
            else "verified_prior_state"
        ),
        "query_file_sha256": (
            _sha256_file(queries_path) if queries_path is not None else None
        ),
        "query_sha256": query_hashes,
        "prior_state_sha256": _sha256_file(state_path),
        "prior_original_retrieval_sha256": _sha256_file(retrieval_path),
        "index_inputs_sha256": _sha256_file(index_inputs_path),
        "models": {
            "embedding": {
                "id": "Qwen/Qwen3-Embedding-8B",
                "revision": "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
            },
            "reranker": {
                "id": "Qwen/Qwen3-Reranker-0.6B",
                "revision": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
                "runtime": "optimized_transformers_auto",
            },
            "lexical": {
                "implementation": "bm25s",
                "version": version("bm25s"),
                "method": "lucene",
                "k1": 1.5,
                "b": 0.75,
                "token_pattern": r"(?u)\b\w+\b",
                "normalization": "unicode_casefold",
                "rrf_rank_constant": RRF_RANK_CONSTANT,
            },
            "researcher": BUDGET.MODEL_REVISION,
        },
        "code_sha256": {
            "runner": _sha256_file(Path(__file__)),
            "fixed500_search": _sha256_file(
                Path(rerank_fixed_passages.__code__.co_filename)
            ),
            "subresearcher_runner": _sha256_file(Path(BUDGET.__file__)),
            "subresearch_contract": _sha256_file(
                Path(BUDGET.next_assignment_action.__code__.co_filename)
            ),
            "models_config": _sha256_file(
                Path(__file__).parents[1] / "configs/models.toml"
            ),
            "quick_screen": _sha256_file(
                Path(rank_exact_manifests.__code__.co_filename)
            ),
            "embedding_model": _sha256_file(
                Path(load_embedding_model.__code__.co_filename)
            ),
            "reranker_model": _sha256_file(
                Path(__file__).parents[1]
                / "src/mast_retrieval/models/qwen_reranker.py"
            ),
            "reranking": _sha256_file(
                Path(__file__).parents[1] / "src/mast_retrieval/reranking.py"
            ),
            "lexical": _sha256_file(
                Path(__file__).parents[1] / "src/mast_retrieval/lexical.py"
            ),
            "uv_lock": _sha256_file(Path(__file__).parents[1] / "uv.lock"),
            "mast_retrieval_tree": _sha256_python_tree(
                Path(__file__).parents[1] / "src/mast_retrieval"
            ),
        },
        "prompt_sha256": {
            "coordinator": _sha256_text(BUDGET._COORDINATOR_SYSTEM),
            "assignment": _sha256_text(BUDGET._ASSIGNMENT_SYSTEM),
            "extraction": _sha256_text(BUDGET._EXTRACTION_SYSTEM),
            "reflection": _sha256_text(BUDGET._REFLECTION_SYSTEM),
            "packet": _sha256_text(BUDGET._PACKET_SYSTEM),
            "final": _sha256_text(BUDGET._COORDINATED_FINAL_SYSTEM),
            "answer_audit": _sha256_text(BUDGET.AUDIT_SYSTEM),
        },
        "response_schema_sha256": {
            "answer_grounding_audit_v1": _sha256_bytes(
                _canonical_json(BUDGET._response_format(
                    "answer_grounding_audit_v1", BUDGET.AnswerGroundingAudit,
                )["json_schema"]["schema"])
            ),
            "coordinated_final_answer_v3": _sha256_bytes(
                _canonical_json(
                    BUDGET._response_format(
                        "coordinated_final_answer_v3",
                        BUDGET.CoordinatedAnswerPayload,
                    )["json_schema"]["schema"]
                )
            )
        },
        "structured_response_repair": {
            "maximum_attempts": BUDGET.MAX_STRUCTURED_ATTEMPTS,
            "retry_output_token_multiplier": (BUDGET.STRUCTURED_RETRY_TOKEN_MULTIPLIER),
            "retry_seed_offset": 1,
            "retryable_failures": [
                "json_decode",
                "schema_validation",
                "domain_validation",
            ],
            "fallback_after_retry": "conservative_stage_specific",
            "fallback_can_add_facts": False,
        },
        "limits": {
            "reranker_passages_per_search": FIXED_RERANK_PASSAGES,
            "max_searches_per_subresearcher": limits.max_searches,
            "documents_per_search": limits.documents_per_search,
            "max_documents_per_subresearcher": limits.max_documents,
            "max_subresearchers": global_limits.max_subresearchers,
            "max_consecutive_zero_yield_subresearchers": (
                global_limits.max_consecutive_zero_yield_subresearchers
            ),
            "scheduling": (
                "sequential_adaptive_assignment_per_unresolved_requirement"
            ),
            "global_searches_including_original": global_limits.max_searches,
            "global_documents_including_original": global_limits.max_documents,
        },
        "ceilings": {
            "searches": maximum_searches,
            "reranker_pairs": maximum_searches * FIXED_RERANK_PASSAGES,
            "document_extractions": maximum_documents,
            "logical_llm_calls": maximum_logical_calls,
            "provider_attempts": (
                maximum_logical_calls * BUDGET.MAX_STRUCTURED_ATTEMPTS
            ),
            "prompt_tokens": treatment_count
            * BUDGET.COORDINATED_PROMPT_TOKEN_CEILING_PER_QID,
            "completion_tokens": treatment_count
            * BUDGET.COORDINATED_COMPLETION_TOKEN_CEILING_PER_QID,
        },
        "max_cost_usd": float(max_cost_usd),
        "original_query_already_searched_unchanged": True,
        "reflection_after_every_search": True,
        "raw_documents_in_main_context": False,
        "privacy": {
            "plaintext_queries_committed": False,
            "raw_documents_committed": False,
            "provider_responses_committed": False,
            "private_run_dir": str(run_dir.resolve()),
        },
    }
    manifest["candidate_retrieval_identity"] = _candidate_retrieval_identity(
        manifest
    )
    return manifest


def _expected_manifest(args: argparse.Namespace) -> dict[str, Any]:
    manifest = build_freeze_manifest(
        queries_path=args.queries,
        index_inputs_path=args.index_inputs,
        prior_run=args.prior_run,
        run_dir=args.run_dir,
        max_cost_usd=args.max_cost_usd,
        selected_qids=args.qid,
        candidate_policy=getattr(args, "candidate_policy", "dense_only"),
        original_top100_path=getattr(args, "original_top100", None),
    )
    starting_pools = args.run_dir / "starting-pools.json"
    if starting_pools.exists():
        value = _read_object(starting_pools)
        if (
            value.get("schema") != SCHEMA
            or value.get("status") != "starting_pools_prepared"
            or value.get("prior_state_sha256") != manifest["prior_state_sha256"]
        ):
            raise ValueError("starting-pool artifact provenance is invalid")
        manifest["starting_pools_sha256"] = _sha256_file(starting_pools)
    return manifest


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    manifest = _expected_manifest(args)
    raw_qids = manifest.get("treatment_qids")
    if not isinstance(raw_qids, list) or any(
        not isinstance(qid, str) for qid in raw_qids
    ):
        raise ValueError("treatment qids are invalid")
    _write_starting_pools(
        prior_run=args.prior_run,
        qids=raw_qids,
        output=args.run_dir / "starting-pools.json",
    )
    manifest = _expected_manifest(args)
    BUDGET.write_frozen_manifest(args.run_dir / "frozen.json", manifest)
    store = ArtifactStore.from_env()
    cache_verified = BUDGET.verify_private_cache(store)
    summary = {
        key: value
        for key, value in manifest.items()
        if key not in {"query_sha256", "treatment_qids"}
    }
    summary["private_cache_connectivity_verified"] = cache_verified
    BUDGET._checkpoint(args.run_dir / "preflight-summary.json", summary)
    return summary


def _completed_summary(path: Path, qid: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    value = _read_object(path)
    if (
        value.get("schema") != SCHEMA
        or value.get("status") != "completed"
        or value.get("qid") != qid
    ):
        raise ValueError("completed qid summary has invalid provenance")
    return value


def _aggregate_progress(
    *,
    manifest: Mapping[str, Any],
    case_summaries: Sequence[Mapping[str, Any]],
    runtime: LocalFullCorpusRuntime | None = None,
    searcher: Fixed500DocumentSearch | StagedCandidateDocumentSearch | None = None,
) -> dict[str, Any]:
    evidence = Counter(str(row.get("evidence_status")) for row in case_summaries)
    selected = manifest.get("treatment_qids")
    if not isinstance(selected, list):
        raise ValueError("frozen treatment qids are invalid")
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "status": (
            "completed" if len(case_summaries) == len(selected) else "in_progress"
        ),
        "scope": manifest["scope"],
        "english_queries": manifest["english_queries"],
        "carried_forward_answer_ready": manifest["carried_forward_answer_ready"],
        "selected_treatment_queries": len(selected),
        "completed_treatment_queries": len(case_summaries),
        "unselected_treatment_queries": manifest["unselected_treatment_queries"],
        "new_evidence_status_counts": dict(sorted(evidence.items())),
        "searches": sum(int(row.get("searches", 0)) for row in case_summaries),
        "documents": sum(int(row.get("documents", 0)) for row in case_summaries),
        "coordinator_steps": sum(
            int(row.get("coordinator_steps", 0)) for row in case_summaries
        ),
        "subresearchers": sum(
            int(row.get("subresearchers", 0)) for row in case_summaries
        ),
        "provider_calls": sum(
            int(row.get("provider_calls", 0)) for row in case_summaries
        ),
        "cache_hits": sum(int(row.get("cache_hits", 0)) for row in case_summaries),
        "prompt_tokens": sum(
            int(row.get("prompt_tokens", 0)) for row in case_summaries
        ),
        "completion_tokens": sum(
            int(row.get("completion_tokens", 0)) for row in case_summaries
        ),
        "llm_latency_ms": sum(int(row.get("latency_ms", 0)) for row in case_summaries),
        "cost_usd": sum(float(row.get("cost_usd", 0.0)) for row in case_summaries),
        "cases": [dict(row) for row in case_summaries],
    }
    if runtime is not None:
        summary["retrieval_runtime"] = runtime.sanitized_metrics()
    if searcher is not None:
        summary["fixed500_search"] = searcher.sanitized_metrics()
    return summary


def run_regression(args: argparse.Namespace) -> dict[str, Any]:
    """Run or resume the frozen treatment subset under one shared cost cap."""

    manifest = _expected_manifest(args)
    frozen_path = args.run_dir / "frozen.json"
    expected = _canonical_json(manifest) + b"\n"
    if not frozen_path.exists() or frozen_path.read_bytes() != expected:
        raise RuntimeError("a matching immutable preflight is required")
    raw_qids = manifest.get("treatment_qids")
    if not isinstance(raw_qids, list) or any(
        not isinstance(qid, str) for qid in raw_qids
    ):
        raise ValueError("frozen treatment qids are invalid")
    qids = tuple(raw_qids)

    store = ArtifactStore.from_env()
    BUDGET.verify_private_cache(store)
    cache = LLMResponseCache(store, namespace=store.namespace)
    completed: list[dict[str, Any]] = []
    for qid in qids:
        summary = _completed_summary(
            args.run_dir / "results" / qid / "result-summary.json", qid
        )
        if summary is not None:
            completed.append(summary)
    spent = sum(float(row["cost_usd"]) for row in completed)
    if spent >= args.max_cost_usd:
        raise RuntimeError("completed work already exhausts the frozen cost cap")
    cost_budget = CostBudget(args.max_cost_usd, spent_usd=spent)
    runtime = LocalFullCorpusRuntime(
        index_inputs_path=args.index_inputs,
        device=args.device,
        artifact_store=store,
    )
    if args.candidate_policy == "dense_only":
        searcher: Fixed500DocumentSearch | StagedCandidateDocumentSearch = (
            Fixed500DocumentSearch(
                run_dir=args.run_dir / "retrieval",
                dense_candidates=runtime.dense_candidates,
                reranker=runtime.reranker,
                document_passages=runtime.document_passages,
            )
        )
    else:
        if args.original_top100 is None:
            raise ValueError("staged candidate run requires --original-top100")
        original_candidates = OriginalTop100Store(args.original_top100)
        policy: CandidatePolicy = args.candidate_policy
        searcher = StagedCandidateDocumentSearch(
            run_dir=args.run_dir / "retrieval",
            candidate_identity=str(manifest["candidate_retrieval_identity"]),
            policy=policy,
            original_candidates=original_candidates,
            dense_candidates=runtime.dense_candidates,
            lexical_candidates=(
                runtime.lexical_candidates if policy == "raw_then_hybrid" else None
            ),
            reranker=runtime.reranker,
            document_passages=runtime.document_passages,
        )

    completed_by_qid = {str(row["qid"]): row for row in completed}
    for qid in qids:
        if qid in completed_by_qid:
            continue
        started = time.monotonic()
        pool = _load_starting_pool(args.run_dir / "starting-pools.json", qid)
        result = BUDGET.run_coordinated_qid(
            pool,
            run_dir=args.run_dir / "results" / qid,
            cache=cache,
            provider_call=BUDGET._openrouter,
            cost_budget=cost_budget,
            local_limits=SubresearcherLimits(),
            global_limits=GlobalResearchLimits(),
            document_search=searcher,
        )
        summary = BUDGET.summarize_coordinated_trial(result)
        summary.update(
            {
                "schema": SCHEMA,
                "scope": manifest["scope"],
                "wall_seconds": time.monotonic() - started,
            }
        )
        BUDGET._checkpoint(
            args.run_dir / "results" / qid / "result-summary.json", summary
        )
        completed_by_qid[qid] = summary
        ordered = [completed_by_qid[item] for item in qids if item in completed_by_qid]
        BUDGET._checkpoint(
            args.run_dir / "progress-summary.json",
            _aggregate_progress(
                manifest=manifest,
                case_summaries=ordered,
                runtime=runtime,
                searcher=searcher,
            ),
        )
    result = _aggregate_progress(
        manifest=manifest,
        case_summaries=[completed_by_qid[qid] for qid in qids],
        runtime=runtime,
        searcher=searcher,
    )
    BUDGET._checkpoint(args.run_dir / "summary.json", result)
    return result


def summarize_run(args: argparse.Namespace) -> dict[str, Any]:
    manifest = _read_object(args.run_dir / "frozen.json")
    raw_qids = manifest.get("treatment_qids")
    if not isinstance(raw_qids, list) or any(
        not isinstance(qid, str) for qid in raw_qids
    ):
        raise ValueError("frozen treatment qids are invalid")
    summaries = [
        summary
        for qid in raw_qids
        if (
            summary := _completed_summary(
                args.run_dir / "results" / qid / "result-summary.json", qid
            )
        )
        is not None
    ]
    return _aggregate_progress(manifest=manifest, case_summaries=summaries)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", "run", "summary"))
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--index-inputs", type=Path, required=True)
    parser.add_argument("--prior-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--qid", action="append")
    parser.add_argument(
        "--candidate-policy",
        choices=("dense_only", "raw_then_dense", "raw_then_hybrid"),
        default="dense_only",
    )
    parser.add_argument("--original-top100", type=Path)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)
    args = parser.parse_args()
    if args.stage == "preflight":
        result = preflight(args)
    elif args.stage == "run":
        result = run_regression(args)
    else:
        result = summarize_run(args)
    print(_canonical_json(result).decode("utf-8"))


if __name__ == "__main__":
    main()
