#!/usr/bin/env python3
"""Seal or verify one private Issue #6 passage artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import uuid
from pathlib import Path

from mast_retrieval.chunking import passage_manifest_hash
from mast_retrieval.embedding import load_validated_passages

_DOCUMENTS = {
    "0000": 14_314,
    "0001": 14_314,
    "0002": 14_314,
    "0003": 14_314,
    "0004": 14_313,
    "0005": 14_313,
    "0006": 14_313,
}
_FILES = ("tokens-2048.manifest.json", "tokens-2048.parquet")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_checksums(root: Path) -> Path:
    root = Path(root)
    lines = [f"{sha256_file(root / name)}  {name}\n" for name in _FILES]
    target = root / "SHA256SUMS"
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="ascii") as handle:
            handle.writelines(lines)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def _checksums(root: Path) -> dict[str, str]:
    try:
        lines = (root / "SHA256SUMS").read_text(encoding="ascii").splitlines()
        rows = [line.split("  ", 1) for line in lines]
        values = {name: digest for digest, name in rows}
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError("passage checksum manifest is invalid") from exc
    if set(values) != set(_FILES) or len(rows) != len(_FILES):
        raise ValueError("passage checksum manifest is invalid")
    if any(not _SHA256.fullmatch(value) for value in values.values()):
        raise ValueError("passage checksum manifest is invalid")
    return values


def verify_artifact(
    root: Path,
    *,
    expected_documents: int,
    expected_manifest_hash: str | None = None,
) -> dict[str, object]:
    root = Path(root)
    checksums = _checksums(root)
    for name, expected in checksums.items():
        try:
            actual = sha256_file(root / name)
        except OSError as exc:
            raise ValueError("passage artifact is incomplete") from exc
        if actual != expected:
            raise ValueError(f"passage artifact checksum mismatch: {name}")

    try:
        metadata = json.loads((root / _FILES[0]).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("passage manifest is invalid") from exc
    if (
        not isinstance(metadata, dict)
        or metadata.get("schema") != "mast-passage-manifest-v1"
    ):
        raise ValueError("passage manifest is invalid")

    passages = load_validated_passages(root / _FILES[1])
    document_count = len({passage.docid for passage in passages})
    passage_count = len(passages)
    manifest_hash = passage_manifest_hash(passages)
    if (
        passage_count <= 0
        or len({passage.passage_id for passage in passages}) != passage_count
        or metadata.get("passage_count") != passage_count
        or metadata.get("document_count") != document_count
        or metadata.get("manifest_sha256") != manifest_hash
        or (
            expected_manifest_hash is not None
            and manifest_hash != expected_manifest_hash
        )
        or document_count != expected_documents
    ):
        raise ValueError("passage manifest provenance mismatch")
    return {
        "status": "ok",
        "passage_count": passage_count,
        "document_count": document_count,
        "manifest_sha256": manifest_hash,
        "parquet_sha256": checksums[_FILES[1]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", required=True, choices=tuple(_DOCUMENTS))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--write-checksums", action="store_true")
    parser.add_argument("--expected-manifest-hash")
    args = parser.parse_args()
    root = args.root or Path(f"artifacts/private/passages/shard-{args.shard}")
    if args.write_checksums:
        write_checksums(root)
    print(
        json.dumps(
            verify_artifact(
                root,
                expected_documents=_DOCUMENTS[args.shard],
                expected_manifest_hash=args.expected_manifest_hash,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
