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

import msgspec

from mast_retrieval.artifact_store import ArtifactStore
from mast_retrieval.rag import validate_submission_record
from mast_retrieval.research.config import (
    AnswerConfig,
    ArtifactConfig,
    ModelConfig,
    QuerySelector,
    ReaderConfig,
    RerankingConfig,
    ResearchConfig,
    RetrievalConfig,
)
from mast_retrieval.research.contracts import ResearchCaseResult, validate_case_result
from mast_retrieval.research.runner import _validate_reader_audit

_FROZEN_RUNTIME_FIELDS = {
    "run_id",
    "frozen_manifest_sha256",
    "maximum_provider_calls",
    "maximum_reserved_cost_usd",
}
_COMPATIBILITY_FIELDS = (
    "query_source_sha256",
    "index_inputs_sha256",
    "models",
    "retrieval",
    "reranking",
    "answer",
    "reader",
    "system_prompt_sha256",
    "response_schema_sha256",
    "pricing_revision",
)
_DOCUMENTED_RECOVERY_MODULE_VARIANTS = {
    "question_aware_reader.py": {
        "38f81c78c92bc2830ff16ac72cf282c464947b053c1b05930fe08f103ae15417",
        "bfbd42187318c52428279621c42f571eb68737afb9c221d7fbbbbe6fe74ee795",
    },
    "rag.py": {
        "88a0b9c1a75999cb452fc9cd401c3a25ea78a2cc68998810b133117b423d2faf",
        "dbb1adc576ef8193a96c72593a59ea636b7a9251ca4205b723349669d78c6539",
    },
    "runner.py": {
        "1b0cd3ae968cc9973c109d1176309a07d9f8a03a0ccad6b2c18a275dfa41fcc9",
        "4dbb9c1aa45e54d1428ff954a86d1d322ab45c770dc549f12e920af62812276a",
        "f6cb0fc67e956d6c2af7e48a63413ee0a05e4560e453453b3c88ee8ea8169577",
    },
}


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


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")


def _load_frozen(run_dir: Path) -> tuple[Mapping[str, Any], str]:
    path = run_dir / "frozen.json"
    try:
        frozen = _mapping(json.loads(path.read_text(encoding="utf-8")), label=str(path))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"source run has no valid frozen preflight: {run_dir}"
        ) from exc
    payload = {
        key: value for key, value in frozen.items() if key not in _FROZEN_RUNTIME_FIELDS
    }
    expected = _sha256(_canonical_json(payload))
    if frozen.get("frozen_manifest_sha256") != expected:
        raise ValueError(f"source frozen preflight hash is invalid: {run_dir}")
    return frozen, expected


def _compatibility_identity(frozen: Mapping[str, Any]) -> dict[str, Any]:
    identity = {field: frozen.get(field) for field in _COMPATIBILITY_FIELDS}
    reader = frozen.get("reader")
    if isinstance(reader, Mapping):
        # Recovery shards deliberately raised only the host-side request byte
        # ceiling. The model, prompt inputs, and decoding contract stayed fixed.
        identity["reader"] = {
            field: reader.get(field)
            for field in ("model", "revision", "provider", "max_tokens")
        }
    return identity


def _research_config(frozen: Mapping[str, Any]) -> ResearchConfig:
    try:
        return ResearchConfig(
            schema="mast-research-v1",
            mode="luna_reader_rag",
            queries=QuerySelector(language=None, qids=("en-placeholder",)),
            retrieval=RetrievalConfig(
                **_mapping(frozen["retrieval"], label="retrieval")
            ),
            models=ModelConfig(**_mapping(frozen["models"], label="models")),
            reranking=RerankingConfig(
                **_mapping(frozen["reranking"], label="reranking")
            ),
            answer=AnswerConfig(**_mapping(frozen["answer"], label="answer")),
            artifacts=ArtifactConfig(private=True, index_inputs=Path("unused")),
            reader=ReaderConfig(**_mapping(frozen["reader"], label="reader")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("source frozen configuration is invalid") from exc


def _selected_query_hashes(frozen: Mapping[str, Any]) -> dict[str, str]:
    selected = frozen.get("selected_queries")
    if not isinstance(selected, list) or not selected:
        raise ValueError("source frozen query selection is invalid")
    result: dict[str, str] = {}
    for row in selected:
        if (
            not isinstance(row, dict)
            or set(row) != {"qid", "text_sha256"}
            or not isinstance(row["qid"], str)
            or not isinstance(row["text_sha256"], str)
            or len(row["text_sha256"]) != 64
            or row["qid"] in result
        ):
            raise ValueError("source frozen query selection is invalid")
        result[row["qid"]] = row["text_sha256"]
    return result


def _module_hashes(frozen: Mapping[str, Any]) -> dict[str, str]:
    modules = frozen.get("module_sha256")
    if not isinstance(modules, dict) or not modules:
        raise ValueError("source frozen module identity is invalid")
    if any(
        not isinstance(name, str)
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        for name, digest in modules.items()
    ):
        raise ValueError("source frozen module identity is invalid")
    return dict(modules)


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
    source_runs: list[dict[str, Any]] = []
    compatibility: dict[str, Any] | None = None
    module_variants: dict[str, set[str]] = {}
    for source_index, run_dir in enumerate(run_dirs, start=1):
        source_dir = Path(run_dir)
        frozen, frozen_hash = _load_frozen(source_dir)
        source_config = _research_config(frozen)
        selected_queries = _selected_query_hashes(frozen)
        source_modules = _module_hashes(frozen)
        for name, digest in source_modules.items():
            module_variants.setdefault(name, set()).add(digest)
        current_compatibility = _compatibility_identity(frozen)
        if compatibility is None:
            compatibility = current_compatibility
        elif current_compatibility != compatibility:
            raise ValueError(f"source run preflights are incompatible: {run_dir}")
        paths = sorted((source_dir / "cases").glob("*.json"))
        if not paths:
            raise ValueError(f"source run contains no cases: {run_dir}")
        source_runs.append(
            {
                "source_index": source_index,
                "frozen_manifest_sha256": frozen_hash,
                "case_count": len(paths),
            }
        )
        for path in paths:
            payload = path.read_bytes()
            try:
                envelope = _mapping(json.loads(payload), label=str(path))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid case JSON: {path}") from exc
            if envelope.get("schema") != "mast-research-case-envelope-v2":
                raise ValueError(f"invalid case envelope schema: {path}")
            result = _mapping(envelope.get("result"), label=f"{path} result")
            if envelope.get("result_sha256") != _sha256(_canonical_json(result)):
                raise ValueError(f"invalid result hash: {path}")
            try:
                typed_result = msgspec.json.decode(
                    _canonical_json(result), type=ResearchCaseResult
                )
                validate_case_result(typed_result)
            except (msgspec.DecodeError, msgspec.ValidationError, ValueError) as exc:
                raise ValueError(f"invalid case result: {path}") from exc
            submission = _mapping(
                envelope.get("submission"), label=f"{path} submission"
            )
            if envelope.get("submission_sha256") != _sha256(
                _canonical_json(submission)
            ):
                raise ValueError(f"invalid submission hash: {path}")
            validate_submission_record(submission)
            audit = _mapping(
                envelope.get("reader_audit"), label=f"{path} reader audit"
            )
            if envelope.get("reader_audit_sha256") != _sha256(
                _canonical_json(audit)
            ):
                raise ValueError(f"invalid reader audit hash: {path}")
            qid = str(submission["query_id"])
            language = str(submission["language"])
            selected_question_sha256 = selected_queries.get(qid)
            if selected_question_sha256 is None:
                raise ValueError(f"case is absent from source frozen selection: {path}")
            _validate_reader_audit(
                dict(audit), config=source_config, expected_submission_qid=qid
            )
            source_bundle = _mapping(
                audit.get("source_bundle"), label=f"{path} source bundle"
            )
            if source_bundle.get("question_sha256") != selected_question_sha256:
                raise ValueError(f"case question hash disagrees with preflight: {path}")
            if typed_result.qid != qid or audit.get("qid") != qid:
                raise ValueError(f"case components disagree on query ID: {path}")
            if audit.get("schema") != "mast-reader-audit-v1":
                raise ValueError(f"invalid reader audit schema: {path}")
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

    for module_name, digests in module_variants.items():
        if len(digests) <= 1:
            continue
        documented = _DOCUMENTED_RECOVERY_MODULE_VARIANTS.get(module_name, set())
        if not digests.issubset(documented):
            raise ValueError(
                f"source run module variants are not documented: {module_name}"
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
        "source_runs": source_runs,
        "source_compatibility_sha256": _sha256(
            _canonical_json(compatibility if compatibility is not None else {})
        ),
        "source_module_sha256": {
            name: sorted(digests) for name, digests in sorted(module_variants.items())
        },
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
