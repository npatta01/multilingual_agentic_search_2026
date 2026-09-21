#!/usr/bin/env python3
"""Assemble three private baseline partitions into two MAST archives."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import tarfile
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mast_retrieval.artifact_store import ArtifactStore
from mast_retrieval.rag import validate_submission_record

TRACK_LANGUAGES = {
    "multilingual_queries": (
        "ar",
        "bn",
        "cy",
        "de",
        "en",
        "es",
        "fi",
        "fr",
        "hi",
        "ru",
        "sw",
        "ta",
        "th",
        "ur",
        "zh",
    ),
    "indic_queries": ("bn", "gu", "hi", "kn", "ml", "or", "pa", "ta", "te"),
}
_ARTIFACT_VERSION = re.compile(r"^v[1-9][0-9]*$")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def _read_language_file(path: Path) -> tuple[str, bytes]:
    payload = path.read_bytes()
    records: list[Mapping[str, Any]] = []
    for line_number, line in enumerate(payload.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid submission JSON at line {line_number}") from exc
        if not isinstance(row, dict):
            raise ValueError("submission row must be an object")
        validate_submission_record(row)
        records.append(row)
    if len(records) != 50:
        raise ValueError(f"{path.name} must contain exactly 50 records")
    languages = {str(row["language"]) for row in records}
    if len(languages) != 1:
        raise ValueError(f"{path.name} mixes languages")
    language = languages.pop()
    if path.stem != language:
        raise ValueError(f"{path.name} does not match its record language")
    qids = [str(row["query_id"]) for row in records]
    if len(qids) != len(set(qids)):
        raise ValueError(f"{path.name} contains duplicate query IDs")
    return language, payload


def _deterministic_tar_gz(files: Mapping[str, bytes]) -> bytes:
    output = io.BytesIO()
    with gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for name in sorted(files):
                payload = files[name]
                info = tarfile.TarInfo(name=name)
                info.size = len(payload)
                info.mtime = 0
                info.mode = 0o600
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                archive.addfile(info, io.BytesIO(payload))
    return output.getvalue()


def assemble(
    run_dirs: Sequence[Path],
    output_dir: Path,
    *,
    artifact_version: str = "v1",
    track: str | None = None,
) -> dict[str, Any]:
    if not run_dirs:
        raise ValueError("at least one partition run directory is required")
    if not _ARTIFACT_VERSION.fullmatch(artifact_version):
        raise ValueError("artifact version must look like v1 or v2")
    resolved_output = Path(output_dir).absolute().resolve(strict=False)
    ArtifactStore.require_ignored_git_location(resolved_output)

    by_language: dict[str, bytes] = {}
    for run_dir in run_dirs:
        source_dir = Path(run_dir) / "submission-files"
        for path in sorted(source_dir.glob("*.jsonl")):
            language, payload = _read_language_file(path)
            if language in by_language:
                raise ValueError(f"duplicate language across partitions: {language}")
            by_language[language] = payload

    if track is None:
        expected_union = set(TRACK_LANGUAGES["multilingual_queries"]) | set(
            TRACK_LANGUAGES["indic_queries"]
        )
        if set(by_language) != expected_union:
            raise ValueError("partition outputs do not cover the 21-language union")
        tracks = {
            "multilingual": TRACK_LANGUAGES["multilingual_queries"],
            "indic": TRACK_LANGUAGES["indic_queries"],
        }
    elif track == "indic":
        if set(by_language) != set(TRACK_LANGUAGES["indic_queries"]):
            raise ValueError("Indic mode requires exactly the nine Indic languages")
        tracks = {"indic": TRACK_LANGUAGES["indic_queries"]}
    else:
        raise ValueError("track must be indic when explicitly selected")
    manifest_tracks: dict[str, Any] = {}
    for track, languages in tracks.items():
        members = {f"{language}.jsonl": by_language[language] for language in languages}
        archive = _deterministic_tar_gz(members)
        archive_name = (
            f"mast-luna-reader-indic-embedding-{artifact_version}.tar.gz"
            if track == "indic" and len(tracks) == 1
            else f"mast-luna-reader-baseline-{track}-{artifact_version}.tar.gz"
        )
        _atomic_bytes(resolved_output / archive_name, archive)
        manifest_tracks[track] = {
            "archive": archive_name,
            "archive_sha256": _sha256(archive),
            "languages": list(languages),
            "language_count": len(languages),
            "row_count": len(languages) * 50,
            "members": {
                name: {"byte_count": len(payload), "sha256": _sha256(payload)}
                for name, payload in sorted(members.items())
            },
        }

    manifest = {
        "schema": "mast-luna-reader-baseline-submissions-v1",
        "artifact_version": artifact_version,
        "tracks": manifest_tracks,
    }
    _atomic_bytes(
        resolved_output / "manifest.json",
        json.dumps(manifest, indent=2, sort_keys=True).encode() + b"\n",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", action="append", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--artifact-version", default="v1")
    parser.add_argument("--track", choices=("indic",))
    args = parser.parse_args()
    manifest = assemble(
        args.run_dir,
        args.output_dir,
        artifact_version=args.artifact_version,
        track=args.track,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "tracks": {
                    name: {
                        "archive_sha256": value["archive_sha256"],
                        "row_count": value["row_count"],
                    }
                    for name, value in manifest["tracks"].items()
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
