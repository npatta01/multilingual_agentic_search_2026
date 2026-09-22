#!/usr/bin/env python3
"""Compare aligned Qwen3 and Qwen-Indic retrieval without leaking rankings."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mast_retrieval.metrics import cluster_bootstrap

INDIC_LANGUAGES = ("bn", "gu", "hi", "kn", "ml", "or", "pa", "ta", "te")
_CUTS = (10, 50, 100)
_SHA256_LENGTH = 64


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _validate_provenance(payload: Mapping[str, Any]) -> None:
    if payload.get("schema") != "mast-retrieval-candidates-v1":
        raise ValueError("unsupported retrieval candidate schema")
    model = _mapping(payload.get("model"), "model")
    index = _mapping(payload.get("index"), "index")
    if (
        model.get("id") != index.get("model_id")
        or model.get("revision") != index.get("model_revision")
    ):
        raise ValueError("model/index provenance mismatch")
    if not isinstance(model.get("id"), str) or not isinstance(
        model.get("revision"), str
    ):
        raise ValueError("model/index provenance is malformed")
    if not isinstance(index.get("sha256"), str) or len(index["sha256"]) != 64:
        raise ValueError("index hash is malformed")


def _validated_rows(payload: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    _validate_provenance(payload)
    depth = payload.get("candidate_depth")
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 100:
        raise ValueError("candidate depth must be at least 100")
    rows = payload.get("results")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise ValueError("results must be a sequence")
    by_qid: dict[str, Mapping[str, Any]] = {}
    for row_value in rows:
        row = _mapping(row_value, "result row")
        qid = row.get("qid")
        if not isinstance(qid, str) or not qid:
            raise ValueError("qid is malformed")
        if qid in by_qid:
            raise ValueError("duplicate qid")
        source_qid = row.get("source_qid")
        language = row.get("language")
        text_sha256 = row.get("text_sha256")
        docids = row.get("docids")
        if not isinstance(source_qid, str) or not source_qid:
            raise ValueError("source qid is malformed")
        if language not in INDIC_LANGUAGES:
            raise ValueError("results must contain exactly the nine Indic languages")
        if not isinstance(text_sha256, str) or len(text_sha256) != _SHA256_LENGTH:
            raise ValueError("query text hash is malformed")
        if not isinstance(docids, Sequence) or isinstance(docids, (str, bytes)):
            raise ValueError("ranked document IDs are malformed")
        if len(docids) != depth or any(not isinstance(value, str) for value in docids):
            raise ValueError("ranked document IDs do not match candidate depth")
        if len(set(docids)) != len(docids):
            raise ValueError("ranked document IDs contain duplicates")
        by_qid[qid] = row
    counts = Counter(str(row["language"]) for row in by_qid.values())
    if set(counts) != set(INDIC_LANGUAGES) or any(
        counts[language] != 50 for language in INDIC_LANGUAGES
    ):
        raise ValueError("results must contain exactly the nine Indic languages")
    return by_qid


def _positive_docs(qrels: Mapping[str, Any], source_qid: str) -> frozenset[str]:
    labels = qrels.get(source_qid)
    if isinstance(labels, Mapping):
        docs = frozenset(
            str(docid) for docid, value in labels.items() if float(value) > 0
        )
    elif isinstance(labels, Sequence) and not isinstance(labels, (str, bytes)):
        docs = frozenset(str(docid) for docid in labels)
    else:
        docs = frozenset()
    if not docs:
        raise ValueError(f"qrels missing positives for source qid {source_qid}")
    return docs


def _recall(docids: Sequence[str], positives: frozenset[str], cutoff: int) -> float:
    return len(set(docids[:cutoff]) & positives) / len(positives)


def _mean(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def _metric_summary(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    qwen = _mean(rows, f"qwen_{key}")
    indic = _mean(rows, f"indic_{key}")
    bootstrap = cluster_bootstrap(
        rows,
        lambda sample: _mean(sample, f"indic_{key}") - _mean(sample, f"qwen_{key}"),
        seed=20260920,
        replicates=1000,
    )
    return {
        "qwen": qwen,
        "indic": indic,
        "delta": indic - qwen,
        "clustered_95pct_interval": [bootstrap.lower, bootstrap.upper],
        "cluster_count": len(bootstrap.qids),
    }


def compare_payloads(
    qwen_payload: Mapping[str, Any],
    indic_payload: Mapping[str, Any],
    evidence_qrels: Mapping[str, Any],
    gold_qrels: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate aligned full-track inputs and return sanitized aggregates only."""

    if qwen_payload.get("candidate_depth") != indic_payload.get("candidate_depth"):
        raise ValueError("candidate depths do not match")
    qwen_rows = _validated_rows(qwen_payload)
    indic_rows = _validated_rows(indic_payload)
    if qwen_rows.keys() != indic_rows.keys():
        raise ValueError("query populations do not match")

    rows: list[dict[str, Any]] = []
    for qid in sorted(qwen_rows):
        qwen = qwen_rows[qid]
        indic = indic_rows[qid]
        identity = ("source_qid", "language", "text_sha256")
        if any(qwen.get(field) != indic.get(field) for field in identity):
            raise ValueError("query identities do not match")
        qwen_docids = tuple(qwen["docids"])
        indic_docids = tuple(indic["docids"])
        row: dict[str, Any] = {
            "qid": qid,
            "source_qid": qwen["source_qid"],
            "language": qwen["language"],
            "top_100_overlap": len(set(qwen_docids[:100]) & set(indic_docids[:100]))
            / 100,
            "changed_top_1": float(qwen_docids[0] != indic_docids[0]),
            "changed_top_10": float(qwen_docids[:10] != indic_docids[:10]),
        }
        for family, qrels in (("evidence", evidence_qrels), ("gold", gold_qrels)):
            positives = _positive_docs(qrels, str(qwen["source_qid"]))
            for cutoff in _CUTS:
                key = f"{family}_recall_at_{cutoff}"
                row[f"qwen_{key}"] = _recall(qwen_docids, positives, cutoff)
                row[f"indic_{key}"] = _recall(indic_docids, positives, cutoff)
        rows.append(row)

    metrics = {
        family: {
            f"recall_at_{cutoff}": _metric_summary(
                rows, f"{family}_recall_at_{cutoff}"
            )
            for cutoff in _CUTS
        }
        for family in ("evidence", "gold")
    }
    by_language: dict[str, Any] = {}
    for language in INDIC_LANGUAGES:
        selected = [row for row in rows if row["language"] == language]
        by_language[language] = {
            "query_count": len(selected),
            "mean_top_100_overlap": _mean(selected, "top_100_overlap"),
            "evidence_recall_at_100_delta": _mean(
                selected, "indic_evidence_recall_at_100"
            )
            - _mean(selected, "qwen_evidence_recall_at_100"),
            "gold_recall_at_100_delta": _mean(selected, "indic_gold_recall_at_100")
            - _mean(selected, "qwen_gold_recall_at_100"),
        }

    return {
        "schema": "mast-indic-retrieval-comparison-v1",
        "query_count": len(rows),
        "candidate_depth": qwen_payload["candidate_depth"],
        "missing_result_counts": {"qwen": 0, "indic": 0},
        "inputs": {
            "qwen_sha256": _canonical_sha256(qwen_payload),
            "indic_sha256": _canonical_sha256(indic_payload),
            "evidence_qrels_sha256": _canonical_sha256(evidence_qrels),
            "gold_qrels_sha256": _canonical_sha256(gold_qrels),
            "qwen_model": dict(_mapping(qwen_payload["model"], "model")),
            "indic_model": dict(_mapping(indic_payload["model"], "model")),
            "qwen_index_sha256": qwen_payload["index"]["sha256"],
            "indic_index_sha256": indic_payload["index"]["sha256"],
        },
        "runtime_seconds": {
            "qwen": float(qwen_payload.get("runtime_seconds", 0.0)),
            "indic": float(indic_payload.get("runtime_seconds", 0.0)),
        },
        "metrics": metrics,
        "overlap": {
            "mean_top_100": _mean(rows, "top_100_overlap"),
            "changed_top_1_rate": _mean(rows, "changed_top_1"),
            "changed_top_10_rate": _mean(rows, "changed_top_10"),
        },
        "by_language": by_language,
    }


def _load_object(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return _mapping(payload, str(path))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--indic", type=Path, required=True)
    parser.add_argument("--evidence-qrels", type=Path, required=True)
    parser.add_argument("--gold-qrels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare_payloads(
        _load_object(args.qwen),
        _load_object(args.indic),
        _load_object(args.evidence_qrels),
        _load_object(args.gold_qrels),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "ok", "query_count": report["query_count"]}))


if __name__ == "__main__":
    main()
