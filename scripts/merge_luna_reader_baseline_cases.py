#!/usr/bin/env python3
"""Merge disjoint private baseline case sets into one complete private run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mast_retrieval.artifact_store import ArtifactStore
from mast_retrieval.rag import validate_submission_record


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


def _mapping(value: object, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def merge_cases(
    run_dirs: Sequence[Path],
    output_dir: Path,
    *,
    expected_languages: Sequence[str],
    expected_per_language: int = 50,
) -> dict[str, Any]:
    """Validate, deduplicate, and materialize complete language files."""

    if not run_dirs:
        raise ValueError("at least one source run directory is required")
    if expected_per_language <= 0:
        raise ValueError("expected cases per language must be positive")
    expected_language_set = set(expected_languages)
    if not expected_language_set or len(expected_language_set) != len(
        expected_languages
    ):
        raise ValueError("expected languages must be nonempty and unique")
    resolved_output = Path(output_dir).absolute().resolve(strict=False)
    ArtifactStore.require_ignored_git_location(resolved_output)

    cases: dict[str, tuple[str, bytes, Mapping[str, Any]]] = {}
    for run_dir in run_dirs:
        paths = sorted((Path(run_dir) / "cases").glob("*.json"))
        if not paths:
            raise ValueError(f"source run contains no cases: {run_dir}")
        for path in paths:
            payload = path.read_bytes()
            try:
                envelope = _mapping(json.loads(payload), label=str(path))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid case JSON: {path}") from exc
            if envelope.get("schema") != "mast-research-case-envelope-v2":
                raise ValueError(f"invalid case envelope schema: {path}")
            submission = _mapping(
                envelope.get("submission"), label=f"{path} submission"
            )
            validate_submission_record(submission)
            qid = str(submission["query_id"])
            language = str(submission["language"])
            if qid != path.stem:
                raise ValueError(f"case filename and query ID disagree: {path}")
            if qid in cases:
                raise ValueError(f"duplicate query ID across source runs: {qid}")
            if language not in expected_language_set:
                raise ValueError(f"unexpected case language: {language}")
            if not qid.startswith(f"{language}-"):
                raise ValueError(f"query ID and language disagree: {qid}")
            cases[qid] = (language, payload, submission)

    counts = Counter(language for language, _payload, _submission in cases.values())
    expected_counts = {
        language: expected_per_language for language in expected_languages
    }
    if dict(sorted(counts.items())) != dict(sorted(expected_counts.items())):
        raise ValueError(
            "merged language counts are incomplete: "
            f"actual={dict(sorted(counts.items()))} expected={expected_counts}"
        )

    case_hashes: dict[str, str] = {}
    for qid in sorted(cases):
        payload = cases[qid][1]
        _atomic_bytes(resolved_output / "cases" / f"{qid}.json", payload)
        case_hashes[qid] = _sha256(payload)

    language_files: dict[str, dict[str, int | str]] = {}
    for language in expected_languages:
        records = [
            submission
            for qid, (row_language, _payload, submission) in sorted(cases.items())
            if row_language == language
        ]
        payload = b"".join(
            json.dumps(
                record,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
            + b"\n"
            for record in records
        )
        _atomic_bytes(
            resolved_output / "submission-files" / f"{language}.jsonl", payload
        )
        language_files[language] = {
            "row_count": len(records),
            "sha256": _sha256(payload),
        }

    manifest: dict[str, Any] = {
        "schema": "mast-luna-reader-baseline-merged-cases-v1",
        "case_count": len(cases),
        "language_case_counts": dict(sorted(counts.items())),
        "case_sha256": case_hashes,
        "submission_files": language_files,
    }
    _atomic_bytes(
        resolved_output / "manifest.json",
        json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", action="append", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-languages", required=True)
    parser.add_argument("--expected-per-language", type=int, default=50)
    args = parser.parse_args()
    manifest = merge_cases(
        args.run_dir,
        args.output_dir,
        expected_languages=tuple(args.expected_languages.split(",")),
        expected_per_language=args.expected_per_language,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "case_count": manifest["case_count"],
                "language_case_counts": manifest["language_case_counts"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
