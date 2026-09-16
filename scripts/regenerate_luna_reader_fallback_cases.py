#!/usr/bin/env python3
"""Regenerate legacy forced-fallback cases without invented citations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import msgspec

from mast_retrieval.artifact_store import ArtifactStore
from mast_retrieval.rag import (
    Answer,
    EvidenceBundle,
    GenerationRecord,
    build_submission_record,
    validate_submission_record,
)
from mast_retrieval.research.contracts import (
    ResearchCaseResult,
    validate_case_result,
)

_CASE_SCHEMA = "mast-research-case-envelope-v2"
_OUTPUT_SCHEMA = "mast-luna-reader-fallback-regeneration-v2"


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _validated_envelope(payload: bytes, *, path: Path) -> dict[str, Any]:
    try:
        envelope = _mapping(json.loads(payload), str(path))
        result_raw = _mapping(envelope["result"], f"{path} result")
        submission = _mapping(envelope["submission"], f"{path} submission")
        audit = _mapping(envelope["reader_audit"], f"{path} reader audit")
    except (KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid case envelope: {path}") from exc
    if envelope.get("schema") != _CASE_SCHEMA:
        raise ValueError(f"invalid case envelope schema: {path}")
    for field, value in (
        ("result_sha256", result_raw),
        ("submission_sha256", submission),
        ("reader_audit_sha256", audit),
    ):
        if envelope.get(field) != _sha256(_canonical(value)):
            raise ValueError(f"invalid {field}: {path}")
    try:
        result = msgspec.json.decode(_canonical(result_raw), type=ResearchCaseResult)
        validate_case_result(result)
        validate_submission_record(submission)
    except (msgspec.DecodeError, msgspec.ValidationError, ValueError) as exc:
        raise ValueError(f"case domain validation failed: {path}") from exc
    if result.qid != path.stem or submission.get("query_id") != result.qid:
        raise ValueError(f"case query identity mismatch: {path}")
    return envelope


def _fallback_reason(envelope: Mapping[str, Any]) -> str | None:
    audit = envelope.get("reader_audit")
    if not isinstance(audit, Mapping):
        return None
    reason = audit.get("answer_fallback_reason")
    return reason if isinstance(reason, str) and reason else None


def _explanation(submission: Mapping[str, Any], answer: str) -> str:
    events = submission.get("result")
    if not isinstance(events, list) or not events:
        raise ValueError("submission has no final answer event")
    output = events[-1].get("output") if isinstance(events[-1], Mapping) else None
    marker = " Exact Answer: "
    prefix = "Explanation: "
    if (
        not isinstance(output, str)
        or not output.startswith(prefix)
        or output.count(marker) != 1
    ):
        raise ValueError("submission answer text cannot be regenerated safely")
    explanation, recorded_answer = output[len(prefix) :].split(marker, 1)
    if recorded_answer != answer or not explanation.strip():
        raise ValueError("submission answer text disagrees with case result")
    return explanation


def _regenerate_envelope(envelope: dict[str, Any]) -> dict[str, Any]:
    result = msgspec.json.decode(
        _canonical(envelope["result"]), type=ResearchCaseResult
    )
    audit = _mapping(envelope["reader_audit"], "reader audit")
    reason = _fallback_reason(envelope)
    if reason is None or not result.citations:
        return envelope
    try:
        bundle = msgspec.json.decode(
            _canonical(audit["assembled_bundle"]), type=EvidenceBundle
        )
    except (KeyError, msgspec.DecodeError, msgspec.ValidationError) as exc:
        raise ValueError("reader audit has no valid assembled bundle") from exc
    submission = _mapping(envelope["submission"], "submission")
    rounds = submission.get("retrieved_docids")
    if (
        not isinstance(rounds, list)
        or len(rounds) != 1
        or not isinstance(rounds[0], list)
    ):
        raise ValueError("submission retrieval round is invalid")
    bundle = msgspec.structs.replace(bundle, retrieved_docids=tuple(rounds[0]))
    explanation = _explanation(submission, result.answer)
    answer_model = audit.get("answer_model")
    if not isinstance(answer_model, str) or not answer_model:
        raise ValueError("reader audit answer model is invalid")
    generation = GenerationRecord(
        model_requested=answer_model,
        model_returned=answer_model,
        provider="OpenAI",
        latency_seconds=0.0,
        usage={"cost": 0.0, "forced_fallback_reason": reason},
        answer=Answer(
            exact_answer=result.answer,
            explanation=explanation,
            cited_handles=(),
        ),
    )
    regenerated_submission = build_submission_record(
        bundle,
        generation,
        retriever=str(submission["retriever"]),
    )
    regenerated_result = msgspec.structs.replace(
        result,
        citations=(),
        evidence_status="best_effort",
        documents_read=tuple(
            msgspec.structs.replace(row, accepted_fact=False)
            for row in result.documents_read
        ),
    )
    validate_case_result(regenerated_result)
    result_raw = msgspec.to_builtins(regenerated_result)
    regenerated = dict(envelope)
    regenerated["result"] = result_raw
    regenerated["result_sha256"] = _sha256(_canonical(result_raw))
    regenerated["submission"] = regenerated_submission
    regenerated["submission_sha256"] = _sha256(
        _canonical(regenerated_submission)
    )
    return regenerated


def regenerate(
    source_dir: Path,
    output_dir: Path,
    *,
    expected_count: int = 6,
) -> dict[str, Any]:
    """Copy a complete run while regenerating only legacy fallback cases."""

    source = Path(source_dir).absolute().resolve(strict=True)
    output = Path(output_dir).absolute().resolve(strict=False)
    ArtifactStore.require_ignored_git_location(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("output directory must be absent or empty")
    case_paths = sorted((source / "cases").glob("*.json"))
    if not case_paths:
        raise ValueError("source contains no case envelopes")
    corrected_qids: list[str] = []
    for path in case_paths:
        envelope = _validated_envelope(path.read_bytes(), path=path)
        if _fallback_reason(envelope) is not None and envelope["result"]["citations"]:
            corrected_qids.append(path.stem)
    if len(corrected_qids) != expected_count:
        raise ValueError(
            "legacy fallback correction count disagrees with expectation: "
            f"actual={len(corrected_qids)} expected={expected_count}"
        )

    submissions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    case_hashes: dict[str, str] = {}
    corrections: dict[str, dict[str, str]] = {}
    for path in case_paths:
        source_payload = path.read_bytes()
        envelope = _validated_envelope(source_payload, path=path)
        regenerated = _regenerate_envelope(envelope)
        payload = (
            source_payload
            if regenerated is envelope
            else _canonical(regenerated) + b"\n"
        )
        _atomic_bytes(output / "cases" / path.name, payload)
        case_hashes[path.stem] = _sha256(payload)
        if regenerated is not envelope:
            corrections[path.stem] = {
                "source_case_sha256": _sha256(source_payload),
                "regenerated_case_sha256": _sha256(payload),
            }
        submission = _mapping(regenerated["submission"], "submission")
        submissions[str(submission["language"])].append(submission)

    language_files: dict[str, dict[str, int | str]] = {}
    for language, rows in sorted(submissions.items()):
        rows.sort(key=lambda row: str(row["query_id"]))
        payload = b"".join(_canonical(row) + b"\n" for row in rows)
        _atomic_bytes(output / "submission-files" / f"{language}.jsonl", payload)
        language_files[language] = {
            "row_count": len(rows),
            "sha256": _sha256(payload),
        }

    source_manifest = source / "manifest.json"
    if not source_manifest.is_file():
        raise ValueError("source manifest is missing")
    manifest: dict[str, Any] = {
        "schema": _OUTPUT_SCHEMA,
        "source_manifest_sha256": _sha256(source_manifest.read_bytes()),
        "case_count": len(case_paths),
        "corrected_qids": corrected_qids,
        "corrections": corrections,
        "case_sha256": case_hashes,
        "submission_files": language_files,
    }
    _atomic_bytes(
        output / "manifest.json",
        json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=6)
    args = parser.parse_args()
    manifest = regenerate(
        args.source_dir,
        args.output_dir,
        expected_count=args.expected_count,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "case_count": manifest["case_count"],
                "corrected_qids": manifest["corrected_qids"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
