#!/usr/bin/env python3
"""Prepare a minimal private input bundle for the fixed-500 dstack canary."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA = "mast-fixed500-dstack-canary-input-v1"
CANARY_QIDS = ("en-798", "en-255", "en-553")
EXPECTED_QUERY_COUNT = 50
EXPECTED_SHARDS = tuple(f"{index:04d}" for index in range(7))


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _require_ignored(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", str(path)],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if result.returncode != 0:
        raise ValueError("canary inputs must be written under an ignored path")


def _rows_by_qid(value: object, *, label: str) -> dict[str, Mapping[str, Any]]:
    if not isinstance(value, list) or len(value) != EXPECTED_QUERY_COUNT:
        raise ValueError(f"{label} must contain exactly 50 query rows")
    rows: dict[str, Mapping[str, Any]] = {}
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"{label} row is invalid")
        qid = item.get("qid")
        if not isinstance(qid, str) or qid in rows:
            raise ValueError(f"{label} qid is invalid or duplicated")
        rows[qid] = item
    return rows


def _minimal_retrieval(
    retrieval: Mapping[str, Any],
    *,
    state_rows: Mapping[str, Mapping[str, Any]],
    qids: Sequence[str],
) -> dict[str, Any]:
    retrieval_rows = _rows_by_qid(retrieval.get("items"), label="retrieval")
    if set(retrieval_rows) != set(state_rows):
        raise ValueError("state and retrieval qids do not match")
    selected = set(qids)
    output_rows: list[dict[str, Any]] = []
    for qid in state_rows:
        row = retrieval_rows[qid]
        expected_hash = state_rows[qid].get("question_sha256")
        if row.get("query_sha256") != expected_hash:
            raise ValueError("original-query retrieval provenance mismatch")
        if qid in selected:
            output_rows.append(dict(row))
        else:
            output_rows.append({"qid": qid, "query_sha256": expected_hash})
    output = {
        key: value for key, value in retrieval.items() if key != "items"
    }
    output["items"] = output_rows
    return output


def _portable_index(index: Mapping[str, Any]) -> dict[str, Any]:
    raw_shards = index.get("shards")
    if not isinstance(raw_shards, list) or len(raw_shards) != 7:
        raise ValueError("full index must contain exactly seven shards")
    rows: list[dict[str, Any]] = []
    for raw in raw_shards:
        if not isinstance(raw, Mapping):
            raise ValueError("index shard row is invalid")
        shard = raw.get("shard")
        if shard not in EXPECTED_SHARDS:
            raise ValueError("index shard ID is invalid")
        row = dict(raw)
        row["embedding_manifest_path"] = (
            f"artifacts/private/embeddings/qwen3_8b/shard-{shard}/"
            "tokens-2048/embedding-manifest.json"
        )
        row["passage_path"] = (
            f"artifacts/private/passages/shard-{shard}/tokens-2048.parquet"
        )
        rows.append(row)
    if tuple(str(row["shard"]) for row in rows) != EXPECTED_SHARDS:
        raise ValueError("index shards must be ordered 0000 through 0006")
    return {"shards": rows}


def prepare_bundle(
    *,
    prior_run: Path,
    index_inputs: Path,
    output_dir: Path,
    qids: Sequence[str] = CANARY_QIDS,
) -> dict[str, Any]:
    """Write only the prior evidence needed by selected unresolved cases."""

    selected_qids = tuple(qids)
    if (
        not selected_qids
        or len(set(selected_qids)) != len(selected_qids)
        or any(
            not isinstance(qid, str) or not qid.startswith("en-")
            for qid in selected_qids
        )
    ):
        raise ValueError("selected qids must be unique English query IDs")
    _require_ignored(output_dir)
    state_path = prior_run / "state.json"
    retrieval_path = prior_run / "round-01" / "retrieval.json"
    state = _read_object(state_path)
    if state.get("schema") != "mast-agentic-doc-english-full-state-v1":
        raise ValueError("prior state schema is invalid")
    state_rows = _rows_by_qid(state.get("items"), label="state")
    missing = set(selected_qids).difference(state_rows)
    if missing:
        raise ValueError("canary qid is absent from prior state")
    for qid in selected_qids:
        if state_rows[qid].get("decision") == "answer_ready":
            raise ValueError("canary qid is not unresolved")
    retrieval = _read_object(retrieval_path)
    if retrieval.get("status") != "retrieved":
        raise ValueError("prior original-query retrieval is incomplete")
    minimal_retrieval = _minimal_retrieval(
        retrieval,
        state_rows=state_rows,
        qids=selected_qids,
    )
    portable_index = _portable_index(_read_object(index_inputs))

    if output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir / "prior-run" / "round-01").mkdir(parents=True)
    shutil.copyfile(state_path, output_dir / "prior-run" / "state.json")
    _write_json(
        output_dir / "prior-run" / "round-01" / "retrieval.json",
        minimal_retrieval,
    )
    _write_json(output_dir / "index-inputs.json", portable_index)

    data_files = (
        Path("index-inputs.json"),
        Path("prior-run/state.json"),
        Path("prior-run/round-01/retrieval.json"),
    )
    manifest = {
        "schema": SCHEMA,
        "status": "prepared",
        "qids": list(selected_qids),
        "query_count": EXPECTED_QUERY_COUNT,
        "selected_retrieval_rows": len(selected_qids),
        "original_query_already_searched_unchanged": True,
        "source_sha256": {
            "prior_state": _sha256_file(state_path),
            "prior_original_retrieval": _sha256_file(retrieval_path),
            "index_inputs": _sha256_file(index_inputs),
        },
        "bundle_sha256": {
            str(path): _sha256_file(output_dir / path) for path in data_files
        },
        "privacy": "private_hf_bucket_only",
    }
    _write_json(output_dir / "manifest.json", manifest)
    checksummed = (*data_files, Path("manifest.json"))
    checksum_lines = "".join(
        f"{_sha256_file(output_dir / path)}  {path}\n" for path in checksummed
    )
    (output_dir / "SHA256SUMS").write_text(checksum_lines, encoding="ascii")
    return manifest


def preflight_payload() -> dict[str, Any]:
    run_id = os.environ.get(
        "MAST_CANARY_RUN_ID", "mast-fixed500-sequential-canary-v1"
    )
    if not run_id.startswith("mast-fixed500-sequential-canary-v"):
        raise ValueError("MAST_CANARY_RUN_ID is invalid")
    child = [
        "python",
        "scripts/run_fixed500_english_regression.py",
        "run",
        "--index-inputs",
        "artifacts/private/fixed500-dstack-input/index-inputs.json",
        "--prior-run",
        "artifacts/private/fixed500-dstack-input/prior-run",
        "--run-dir",
        f"artifacts/private/{run_id}",
        "--device",
        "cuda",
        "--max-cost-usd",
        "0.35",
    ]
    for qid in CANARY_QIDS:
        child.extend(("--qid", qid))
    if child.count("--qid") != len(CANARY_QIDS) or "cuda" not in child:
        raise RuntimeError("nested canary argv is invalid")
    return {
        "schema": SCHEMA,
        "status": "ok",
        "qids": list(CANARY_QIDS),
        "run_id": run_id,
        "nested_child_argv": child,
        "max_cost_usd": 0.35,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="stage", required=True)
    subparsers.add_parser("preflight")
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--prior-run", type=Path, required=True)
    prepare.add_argument("--index-inputs", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--qid", action="append", dest="qids")
    args = parser.parse_args()
    if args.stage == "preflight":
        result = preflight_payload()
    else:
        result = prepare_bundle(
            prior_run=args.prior_run,
            index_inputs=args.index_inputs,
            output_dir=args.output_dir,
            qids=tuple(args.qids) if args.qids else CANARY_QIDS,
        )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
