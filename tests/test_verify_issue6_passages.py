from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from mast_retrieval.chunking import (
    passage_manifest_hash,
    write_passage_manifest,
    write_passage_parquet,
)
from mast_retrieval.types import Passage


def _script() -> ModuleType:
    path = Path("scripts/verify_issue6_passages.py")
    spec = importlib.util.spec_from_file_location("verify_issue6_passages", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _artifact(root: Path) -> tuple[Passage, ...]:
    passages = (
        Passage(
            passage_id="p0",
            docid="d0",
            ordinal=0,
            start_char=0,
            end_char=7,
            text="private",
            text_sha256=hashlib.sha256(b"private").hexdigest(),
        ),
        Passage(
            passage_id="p1",
            docid="d1",
            ordinal=0,
            start_char=0,
            end_char=6,
            text="secret",
            text_sha256=hashlib.sha256(b"secret").hexdigest(),
        ),
    )
    write_passage_parquet(root / "tokens-2048.parquet", passages)
    write_passage_manifest(root / "tokens-2048.manifest.json", passages)
    return passages


def test_seals_and_verifies_complete_passage_artifact(tmp_path: Path) -> None:
    script = _script()
    passages = _artifact(tmp_path)

    script.write_checksums(tmp_path)
    expected_hash = passage_manifest_hash(passages)
    result = script.verify_artifact(
        tmp_path,
        expected_documents=2,
        expected_manifest_hash=expected_hash,
    )

    assert result["passage_count"] == 2
    assert result["document_count"] == 2
    assert result["manifest_sha256"] == passage_manifest_hash(passages)
    manifest_sha = script.sha256_file(tmp_path / "tokens-2048.manifest.json")
    parquet_sha = script.sha256_file(tmp_path / "tokens-2048.parquet")
    assert set((tmp_path / "SHA256SUMS").read_text().splitlines()) == {
        f"{manifest_sha}  tokens-2048.manifest.json",
        f"{parquet_sha}  tokens-2048.parquet",
    }


def test_rejects_tampered_passage_artifact(tmp_path: Path) -> None:
    script = _script()
    _artifact(tmp_path)
    script.write_checksums(tmp_path)
    with (tmp_path / "tokens-2048.parquet").open("ab") as handle:
        handle.write(b"tampered")

    with pytest.raises(ValueError, match="checksum"):
        script.verify_artifact(tmp_path, expected_documents=2)


def test_rejects_unexpected_passage_identity(tmp_path: Path) -> None:
    script = _script()
    _artifact(tmp_path)
    script.write_checksums(tmp_path)

    with pytest.raises(ValueError, match="provenance"):
        script.verify_artifact(
            tmp_path,
            expected_documents=2,
            expected_manifest_hash="0" * 64,
        )
