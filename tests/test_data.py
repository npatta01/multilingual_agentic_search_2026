"""Synthetic source validation tests for the private data loader."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

import mast_retrieval.data as data_module
from mast_retrieval.data import (
    SourceFile,
    SourceManifest,
    iter_documents,
    load_qrels,
    validate_source_file,
)


def _source_file(path: Path, *, expected_sha256: str | None = None) -> SourceFile:
    data = path.read_bytes()
    return SourceFile(
        path=path,
        revision="a" * 40,
        sha256=expected_sha256 or hashlib.sha256(data).hexdigest(),
        byte_count=len(data),
        row_count=2,
        columns=("docid", "text", "url"),
    )


def _manifest(
    tmp_path: Path, source: SourceFile, *, query_ids: frozenset[str]
) -> SourceManifest:
    return SourceManifest(
        root=tmp_path,
        revisions={
            "mast_corpus": "a" * 40,
            "tevatron_corpus": "b" * 40,
            "multilingual_queries": "c" * 40,
            "indic_queries": "d" * 40,
            "qrels": "e" * 40,
        },
        files={"mast_corpus": (source,), "qrels": ()},
        query_ids=query_ids,
        document_ids=frozenset({"d1", "d2"}),
    )


def test_prepare_rejects_wrong_hub_revision(tmp_path: Path) -> None:
    path = tmp_path / "docs.jsonl"
    path.write_text(
        '{"docid":"d1","text":"one","url":"https://one"}\n'
        '{"docid":"d2","text":"two","url":"https://two"}\n',
        encoding="utf-8",
    )
    source = SourceFile(
        path=path,
        revision="f" * 40,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        byte_count=path.stat().st_size,
        row_count=2,
        columns=("docid", "text", "url"),
    )
    with pytest.raises(ValueError, match="revision"):
        validate_source_file(source, expected_revision="a" * 40)


def test_prepare_rejects_wrong_shard_sha256(tmp_path: Path) -> None:
    path = tmp_path / "docs.jsonl"
    path.write_text(
        '{"docid":"d1","text":"one","url":"https://one"}\n'
        '{"docid":"d2","text":"two","url":"https://two"}\n',
        encoding="utf-8",
    )
    source = _source_file(path, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        validate_source_file(source, expected_revision="a" * 40)


def test_iter_documents_rejects_duplicate_docid(tmp_path: Path) -> None:
    path = tmp_path / "docs.jsonl"
    path.write_text(
        '{"docid":"d1","text":"one","url":"https://one"}\n'
        '{"docid":"d1","text":"duplicate","url":"https://two"}\n',
        encoding="utf-8",
    )
    source = _source_file(path)
    manifest = _manifest(tmp_path, source, query_ids=frozenset({"1"}))
    with pytest.raises(ValueError, match="duplicate docid"):
        tuple(iter_documents(manifest))


def test_load_qrels_rejects_malformed_four_column_rows(tmp_path: Path) -> None:
    docs = tmp_path / "docs.jsonl"
    docs.write_text(
        '{"docid":"d1","text":"one","url":"https://one"}\n'
        '{"docid":"d2","text":"two","url":"https://two"}\n',
        encoding="utf-8",
    )
    qrels = tmp_path / "qrel_evidence.txt"
    qrels.write_text("1 Q0 d1\n", encoding="utf-8")
    source = _source_file(docs)
    manifest = _manifest(tmp_path, source, query_ids=frozenset({"1"}))
    manifest = SourceManifest(
        root=manifest.root,
        revisions=manifest.revisions,
        files={"mast_corpus": (source,), "qrels": (qrels,)},
        query_ids=manifest.query_ids,
        document_ids=manifest.document_ids,
    )
    with pytest.raises(ValueError, match="four columns"):
        load_qrels(manifest, "evidence")


def test_load_qrels_rejects_missing_query_id(tmp_path: Path) -> None:
    docs = tmp_path / "docs.jsonl"
    docs.write_text(
        '{"docid":"d1","text":"one","url":"https://one"}\n'
        '{"docid":"d2","text":"two","url":"https://two"}\n',
        encoding="utf-8",
    )
    qrels = tmp_path / "qrel_evidence.txt"
    qrels.write_text("missing Q0 d1 1\n", encoding="utf-8")
    source = _source_file(docs)
    manifest = _manifest(tmp_path, source, query_ids=frozenset({"1"}))
    manifest = SourceManifest(
        root=manifest.root,
        revisions=manifest.revisions,
        files={"mast_corpus": (source,), "qrels": (qrels,)},
        query_ids=manifest.query_ids,
        document_ids=manifest.document_ids,
    )
    with pytest.raises(ValueError, match="missing query"):
        load_qrels(manifest, "evidence")


def test_download_rejects_wrong_resolved_hub_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    revisions = {
        "mast_corpus": "a" * 40,
        "tevatron_corpus": "b" * 40,
        "multilingual_queries": "c" * 40,
        "indic_queries": "d" * 40,
        "qrels": "e" * 40,
    }
    config = SimpleNamespace(source_revisions=revisions)
    monkeypatch.setattr(
        data_module,
        "_hf_files",
        lambda repo, revision, paths: (
            SourceFile(path=tmp_path / "missing", revision="f" * 40),
        ),
    )
    monkeypatch.setattr(data_module, "snapshot_download", lambda **kwargs: tmp_path)

    with pytest.raises(ValueError, match="resolved Hub revision"):
        data_module._download_files(config, tmp_path)
