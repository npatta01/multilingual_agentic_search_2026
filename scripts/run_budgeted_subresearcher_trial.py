#!/usr/bin/env python3
"""Run the cached-pool, budgeted-subresearcher English trial."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mast_retrieval.lexical import BM25Index
from mast_retrieval.subresearch import SubresearcherLimits
from mast_retrieval.types import Passage

SCHEMA = "mast-budgeted-subresearcher-english-v1"
MODEL_ID = "openai/gpt-5.6-luna-20260709"
CACHE_SCHEMA = "mast-budgeted-subresearcher-v1"
MAX_RAW_PASSAGES_PER_ROUND = 100
CALLS_PER_QID = 21
PROMPT_TOKEN_CEILING_PER_QID = 160_000
COMPLETION_TOKEN_CEILING_PER_QID = 14_200


@dataclass(frozen=True, slots=True)
class OriginalFact:
    fact_id: str
    claim: str
    exact_quote: str
    passage_id: str
    requirement_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CachedPassagePool:
    qid: str
    question: str
    question_sha256: str
    original_query_verified: bool
    passages: tuple[Passage, ...]
    original_fact_ids: tuple[str, ...]
    original_documents: tuple[str, ...]
    original_facts: tuple[OriginalFact, ...]


@dataclass(frozen=True, slots=True)
class CachedDocument:
    docid: str
    source_locator: str
    score: float
    best_passage_id: str
    passage_ids: tuple[str, ...]
    passages: tuple[Passage, ...]
    extraction_scope: str = "cached_passage_bundle"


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


def _require_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    return value.strip()


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON artifact: {path.name}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"artifact must contain an object: {path.name}")
    return value


def _qid_item(artifact: Mapping[str, Any], qid: str) -> dict[str, Any] | None:
    items = artifact.get("items")
    if not isinstance(items, list) or any(not isinstance(row, dict) for row in items):
        raise ValueError("artifact items are invalid")
    matches = [row for row in items if row.get("qid") == qid]
    if len(matches) > 1:
        raise ValueError(f"artifact contains duplicate qid: {qid}")
    return matches[0] if matches else None


def _repo_root() -> Path | None:
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    return Path(result.stdout.strip()).resolve()


def ensure_ignored_path(path: Path) -> None:
    """Reject a private artifact path inside Git unless ignore rules cover it."""

    root = _repo_root()
    resolved = path.resolve()
    if root is None:
        return
    try:
        resolved.relative_to(root)
    except ValueError:
        return
    result = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "check-ignore",
            "--quiet",
            "--no-index",
            str(resolved),
        ],
        check=False,
    )
    if result.returncode != 0:
        raise ValueError(f"private artifact path is not ignored by Git: {resolved}")


def _round_artifacts(prior_run: Path) -> tuple[tuple[int, Path, Path], ...]:
    rounds: list[tuple[int, Path, Path]] = []
    for directory in sorted(prior_run.glob("round-[0-9][0-9]")):
        if not directory.is_dir():
            continue
        retrieval = directory / "retrieval.json"
        reranker = directory / "reranker.json"
        if retrieval.exists() != reranker.exists():
            raise ValueError(f"incomplete round artifact pair: {directory.name}")
        if not retrieval.exists():
            continue
        try:
            number = int(directory.name.removeprefix("round-"))
        except ValueError as exc:
            raise ValueError("invalid round directory") from exc
        rounds.append((number, retrieval, reranker))
    if not rounds or rounds[0][0] != 1:
        raise ValueError("missing round-01 retrieval/reranker artifacts")
    expected = list(range(1, rounds[-1][0] + 1))
    if [number for number, _retrieval, _reranker in rounds] != expected:
        raise ValueError("missing round artifacts")
    return tuple(rounds)


def _passage_from_payload(value: object) -> Passage:
    if not isinstance(value, Mapping):
        raise ValueError("passage payload is invalid")
    text = value.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("passage text must be non-empty text")
    text_sha256 = _require_text(value.get("text_sha256"), "passage text hash")
    if text_sha256 != _sha256_text(text):
        raise ValueError("passage text hash mismatch")
    integers: dict[str, int] = {}
    for field in ("ordinal", "start_char", "end_char"):
        raw = value.get(field)
        if type(raw) is not int or raw < 0:
            raise ValueError(f"passage {field} is invalid")
        integers[field] = raw
    return Passage(
        passage_id=_require_text(value.get("passage_id"), "passage_id"),
        docid=_require_text(value.get("docid"), "docid"),
        ordinal=integers["ordinal"],
        start_char=integers["start_char"],
        end_char=integers["end_char"],
        text=text,
        text_sha256=text_sha256,
    )


def _original_facts(
    state_item: Mapping[str, Any], passages: Mapping[str, Passage]
) -> tuple[tuple[str, ...], tuple[OriginalFact, ...]]:
    documents = state_item.get("documents")
    if not isinstance(documents, list):
        raise ValueError("state documents are invalid")
    document_ids: list[str] = []
    facts: list[OriginalFact] = []
    seen_fact_ids: set[str] = set()
    seen_doc_ranks: set[int] = set()
    for document in documents:
        if not isinstance(document, Mapping) or document.get("round") != 1:
            continue
        docid = _require_text(document.get("docid"), "original document ID")
        doc_rank = document.get("doc_rank")
        if type(doc_rank) is not int or doc_rank <= 0 or doc_rank in seen_doc_ranks:
            raise ValueError("original document rank is invalid")
        seen_doc_ranks.add(doc_rank)
        if docid not in document_ids:
            document_ids.append(docid)
        raw_facts = document.get("facts", [])
        if not isinstance(raw_facts, list):
            raise ValueError("original facts are invalid")
        for raw in raw_facts:
            if not isinstance(raw, Mapping):
                raise ValueError("original fact is invalid")
            local_fact_id = _require_text(raw.get("fact_id"), "original fact ID")
            fact_id = f"D{doc_rank}{local_fact_id}"
            if fact_id in seen_fact_ids:
                raise ValueError("original fact IDs are duplicated")
            passage_id = _require_text(raw.get("passage_id"), "fact passage ID")
            passage = passages.get(passage_id)
            if passage is None:
                raise ValueError("original fact is outside the raw top-100 pool")
            if passage.docid != docid:
                raise ValueError("original fact document provenance mismatch")
            if raw.get("passage_text_sha256") != passage.text_sha256:
                raise ValueError("original fact passage provenance mismatch")
            linked = raw.get("requirement_ids")
            if not isinstance(linked, list) or any(
                not isinstance(item, str) or not item for item in linked
            ):
                raise ValueError("original fact requirement links are invalid")
            fact = OriginalFact(
                fact_id=fact_id,
                claim=_require_text(raw.get("claim"), "original fact claim"),
                exact_quote=_require_text(
                    raw.get("exact_quote"), "original fact quote"
                ),
                passage_id=passage_id,
                requirement_ids=tuple(linked),
            )
            facts.append(fact)
            seen_fact_ids.add(fact_id)
    return tuple(document_ids), tuple(facts)


def load_cached_passage_pool(prior_run: Path, qid: str) -> CachedPassagePool:
    """Load only passages retained in a prior round's raw top-100 list."""

    prior_run = prior_run.resolve()
    ensure_ignored_path(prior_run)
    qid = _require_text(qid, "qid")
    if not qid.startswith("en-"):
        raise ValueError("cached-pool trial is English-only")
    state = _read_object(prior_run / "state.json")
    state_item = _qid_item(state, qid)
    if state_item is None:
        raise ValueError(f"unknown qid in prior state: {qid}")
    question = _require_text(state_item.get("question"), "question")
    question_sha256 = _require_text(
        state_item.get("question_sha256"), "question_sha256"
    )
    if question_sha256 != _sha256_text(question):
        raise ValueError("state question hash mismatch")

    pooled: dict[str, Passage] = {}
    ordered_ids: list[str] = []
    original_verified = False
    for number, retrieval_path, reranker_path in _round_artifacts(prior_run):
        retrieval = _read_object(retrieval_path)
        reranker = _read_object(reranker_path)
        if retrieval.get("status") != "retrieved":
            raise ValueError(f"incomplete retrieval artifact: round-{number:02d}")
        if reranker.get("status") != "reranked":
            raise ValueError(f"incomplete reranker artifact: round-{number:02d}")
        if reranker.get("retrieval_sha256") != _sha256_file(retrieval_path):
            raise ValueError("reranker retrieval provenance mismatch")
        retrieval_item = _qid_item(retrieval, qid)
        reranker_item = _qid_item(reranker, qid)
        if retrieval_item is None and reranker_item is None:
            continue
        if retrieval_item is None or reranker_item is None:
            raise ValueError("qid is missing from one round artifact")
        query_hash = retrieval_item.get("query_sha256")
        if query_hash != reranker_item.get("query_sha256"):
            raise ValueError("round query provenance mismatch")
        if number == 1:
            if query_hash != question_sha256:
                raise ValueError("original-query provenance mismatch")
            original_verified = True
        raw_passages = retrieval_item.get("passages")
        top_ids = reranker_item.get("top_passage_ids")
        if not isinstance(raw_passages, Mapping):
            raise ValueError("retrieval passages are invalid")
        if (
            not isinstance(top_ids, list)
            or not top_ids
            or len(top_ids) > MAX_RAW_PASSAGES_PER_ROUND
            or len(top_ids) != len(set(top_ids))
            or any(not isinstance(item, str) or not item for item in top_ids)
        ):
            raise ValueError("reranker raw top passage IDs are invalid")
        for passage_id in top_ids:
            raw = raw_passages.get(passage_id)
            if raw is None:
                raise ValueError("reranker references an unavailable passage")
            passage = _passage_from_payload(raw)
            if passage.passage_id != passage_id:
                raise ValueError("passage map key does not match passage ID")
            prior = pooled.get(passage_id)
            if prior is not None and prior != passage:
                raise ValueError("conflicting passage content across rounds")
            if prior is None:
                pooled[passage_id] = passage
                ordered_ids.append(passage_id)
    if not original_verified:
        raise ValueError("original-query provenance is unavailable")
    if not pooled:
        raise ValueError("cached raw top-100 pool is empty")
    original_documents, facts = _original_facts(state_item, pooled)
    return CachedPassagePool(
        qid=qid,
        question=question,
        question_sha256=question_sha256,
        original_query_verified=True,
        passages=tuple(pooled[passage_id] for passage_id in ordered_ids),
        original_fact_ids=tuple(fact.fact_id for fact in facts),
        original_documents=original_documents,
        original_facts=facts,
    )


def select_cached_documents(
    pool: CachedPassagePool,
    query: str,
    *,
    seen_docids: set[str],
    limit: int = 5,
) -> tuple[CachedDocument, ...]:
    """Select distinct unseen documents by the best cached-passage BM25 score."""

    query = _require_text(query, "query")
    if type(limit) is not int or not 1 <= limit <= 5:
        raise ValueError("document selection limit must be between one and five")
    if any(not isinstance(docid, str) or not docid for docid in seen_docids):
        raise ValueError("seen_docids are invalid")
    by_document: dict[str, list[Passage]] = {}
    for passage in pool.passages:
        by_document.setdefault(passage.docid, []).append(passage)
    ranked = BM25Index(pool.passages).search(query, k=len(pool.passages))
    selected: list[CachedDocument] = []
    selected_ids = set(seen_docids)
    for scored in ranked:
        passage = scored.passage
        if passage.docid in selected_ids:
            continue
        selected_ids.add(passage.docid)
        bundle = tuple(
            sorted(
                by_document[passage.docid],
                key=lambda row: (row.ordinal, row.start_char, row.passage_id),
            )
        )
        selected.append(
            CachedDocument(
                docid=passage.docid,
                source_locator=passage.docid,
                score=scored.score,
                best_passage_id=passage.passage_id,
                passage_ids=tuple(row.passage_id for row in bundle),
                passages=bundle,
            )
        )
        if len(selected) == limit:
            break
    return tuple(selected)


def _pool_sha256(pool: CachedPassagePool) -> str:
    rows = [
        {
            "passage_id": passage.passage_id,
            "docid": passage.docid,
            "ordinal": passage.ordinal,
            "text_sha256": passage.text_sha256,
        }
        for passage in pool.passages
    ]
    return _sha256_bytes(_canonical_json(rows))


def build_freeze_manifest(
    *,
    prior_run: Path,
    pools: Sequence[CachedPassagePool],
    cache_namespace: str,
    max_cost_usd: float,
) -> dict[str, Any]:
    """Build a plaintext-free, worst-case run manifest."""

    if not pools or len({pool.qid for pool in pools}) != len(pools):
        raise ValueError("pools must contain unique qids")
    cache_namespace = _require_text(cache_namespace, "cache_namespace")
    if (
        isinstance(max_cost_usd, bool)
        or not isinstance(max_cost_usd, (int, float))
        or not math.isfinite(float(max_cost_usd))
        or max_cost_usd <= 0
    ):
        raise ValueError("max_cost_usd must be positive and finite")
    limits = SubresearcherLimits()
    qid_count = len(pools)
    return {
        "schema": SCHEMA,
        "status": "frozen_before_provider_calls",
        "scope": "cached_pool_not_full_corpus",
        "prior_state_sha256": _sha256_file(prior_run / "state.json"),
        "qids": [pool.qid for pool in pools],
        "query_sha256": {
            pool.qid: pool.question_sha256 for pool in pools
        },
        "cached_pool": {
            pool.qid: {
                "passages": len(pool.passages),
                "documents": len({row.docid for row in pool.passages}),
                "pool_sha256": _pool_sha256(pool),
                "original_query_verified": pool.original_query_verified,
                "original_fact_count": len(pool.original_fact_ids),
                "original_document_count": len(pool.original_documents),
            }
            for pool in pools
        },
        "model": MODEL_ID,
        "cache_schema": CACHE_SCHEMA,
        "cache_namespace": cache_namespace,
        "limits": {
            "max_searches_per_subresearcher": limits.max_searches,
            "documents_per_search": limits.documents_per_search,
            "max_documents_per_subresearcher": limits.max_documents,
            "reflection_after_every_search": True,
        },
        "ceilings": {
            "logical_llm_calls": qid_count * CALLS_PER_QID,
            "prompt_tokens": qid_count * PROMPT_TOKEN_CEILING_PER_QID,
            "completion_tokens": qid_count * COMPLETION_TOKEN_CEILING_PER_QID,
            "new_searches": qid_count * limits.max_searches,
            "selected_documents": qid_count * limits.max_documents,
        },
        "max_cost_usd": float(max_cost_usd),
        "privacy": {
            "plaintext_in_manifest": False,
            "raw_passages_in_manifest": False,
            "answers_in_manifest": False,
        },
    }


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_frozen_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    """Create an immutable manifest, allowing only an identical replay."""

    payload = _canonical_json(manifest) + b"\n"
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError("frozen manifest is immutable")
        return
    _atomic_write(path, payload)


def preflight_cached_trial(
    *,
    prior_run: Path,
    run_dir: Path,
    qids: Sequence[str],
    cache_namespace: str,
    hf_bucket_id: str,
    max_cost_usd: float,
) -> dict[str, Any]:
    """Freeze identities and verify local privacy before any provider call."""

    ensure_ignored_path(prior_run)
    ensure_ignored_path(run_dir)
    _require_text(hf_bucket_id, "MAST_HF_BUCKET_ID")
    if not qids or len(set(qids)) != len(qids):
        raise ValueError("qids must be a unique non-empty sequence")
    pools = tuple(load_cached_passage_pool(prior_run, qid) for qid in qids)
    manifest = build_freeze_manifest(
        prior_run=prior_run,
        pools=pools,
        cache_namespace=cache_namespace,
        max_cost_usd=max_cost_usd,
    )
    frozen_path = run_dir / "frozen.json"
    write_frozen_manifest(frozen_path, manifest)
    summary = {
        "schema": SCHEMA,
        "status": "local_preflight_passed",
        "scope": manifest["scope"],
        "qid_count": len(qids),
        "frozen_sha256": _sha256_file(frozen_path),
        "logical_llm_call_ceiling": manifest["ceilings"]["logical_llm_calls"],
        "prompt_token_ceiling": manifest["ceilings"]["prompt_tokens"],
        "completion_token_ceiling": manifest["ceilings"]["completion_tokens"],
        "max_cost_usd": manifest["max_cost_usd"],
        "private_cache_connectivity_verified": False,
    }
    _atomic_write(run_dir / "preflight-summary.json", _canonical_json(summary) + b"\n")
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight",))
    parser.add_argument("--prior-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--qid", action="append", required=True)
    parser.add_argument("--cache-namespace", default=CACHE_SCHEMA)
    parser.add_argument("--hf-bucket-id", default=os.environ.get("MAST_HF_BUCKET_ID"))
    parser.add_argument("--max-cost-usd", type=float, required=True)
    return parser


def main() -> None:
    args = _parser().parse_args()
    summary = preflight_cached_trial(
        prior_run=args.prior_run,
        run_dir=args.run_dir,
        qids=args.qid,
        cache_namespace=args.cache_namespace,
        hf_bucket_id=args.hf_bucket_id,
        max_cost_usd=args.max_cost_usd,
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
