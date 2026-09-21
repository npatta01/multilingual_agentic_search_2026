from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from mast_retrieval.bm25_artifact import (
    build_bm25_artifact,
    load_bm25_artifact,
    read_bm25_manifest,
)
from mast_retrieval.types import Passage


def passage(pid: str, text: str) -> Passage:
    return Passage(
        passage_id=pid,
        docid=f"doc-{pid}",
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


def test_bm25_artifact_round_trip_and_identity_are_deterministic(
    tmp_path: Path,
) -> None:
    passages = (passage("p1", "alpha beta"), passage("p2", "gamma delta"))
    first = build_bm25_artifact(passages, tmp_path / "first")
    second = build_bm25_artifact(passages, tmp_path / "second")

    assert first.artifact_id == second.artifact_id
    assert first.passage_count == 2
    assert first.members == second.members
    loaded = load_bm25_artifact(passages, tmp_path / "first")
    assert loaded.search("alpha", 1)[0].passage.passage_id == "p1"


def test_bm25_artifact_rejects_reordered_passages(tmp_path: Path) -> None:
    passages = (passage("p1", "alpha beta"), passage("p2", "gamma delta"))
    build_bm25_artifact(passages, tmp_path / "index")

    with pytest.raises(ValueError, match="does not match passages"):
        load_bm25_artifact(tuple(reversed(passages)), tmp_path / "index")


def test_bm25_artifact_rejects_corrupted_member(tmp_path: Path) -> None:
    passages = (passage("p1", "alpha beta"), passage("p2", "gamma delta"))
    manifest = build_bm25_artifact(passages, tmp_path / "index")
    member = tmp_path / "index" / manifest.members[0].path
    member.write_bytes(member.read_bytes() + b"corrupt")

    with pytest.raises(ValueError, match="member integrity"):
        load_bm25_artifact(passages, tmp_path / "index")


def test_bm25_manifest_rejects_identity_tampering(tmp_path: Path) -> None:
    passages = (passage("p1", "alpha beta"),)
    build_bm25_artifact(passages, tmp_path / "index")
    path = tmp_path / "index" / "manifest.json"
    payload = json.loads(path.read_text())
    payload["artifact_id"] = "mast-bm25-" + "0" * 20
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="manifest is invalid"):
        read_bm25_manifest(path)
