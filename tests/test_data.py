"""Synthetic source validation tests for the private data loader."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import mast_retrieval.data as data_module
from mast_retrieval.data import (
    SourceFile,
    SourceManifest,
    iter_documents,
    load_qrels,
    validate_qrel_source,
    validate_query_source,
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


def test_iter_documents_rejects_extra_corpus_columns(tmp_path: Path) -> None:
    path = tmp_path / "docs.jsonl"
    path.write_text(
        '{"docid":"d1","text":"one","url":"https://one","extra":"no"}\n',
        encoding="utf-8",
    )
    source = SourceFile(
        path=path,
        revision="a" * 40,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        byte_count=path.stat().st_size,
        row_count=1,
        columns=("docid", "text", "url", "extra"),
    )
    manifest = SourceManifest(
        root=tmp_path,
        revisions={"mast_corpus": "a" * 40},
        files={"mast_corpus": (source,)},
    )
    with pytest.raises(ValueError, match="exactly"):
        tuple(iter_documents(manifest))


def test_validate_source_file_rejects_missing_pinned_metadata(tmp_path: Path) -> None:
    path = tmp_path / "source.jsonl"
    path.write_text("{}\n", encoding="utf-8")
    source = SourceFile(path=path, revision="a" * 40)
    with pytest.raises(ValueError, match="metadata"):
        validate_source_file(
            source,
            expected_revision="a" * 40,
            require_metadata=True,
        )


def test_validate_query_source_rejects_schema_and_duplicate_qid(tmp_path: Path) -> None:
    path = tmp_path / "queries.jsonl"
    path.write_text(
        json.dumps({"qid": "en-1", "query": "cipher", "extra": "no"})
        + "\n"
        + json.dumps({"qid": "en-1", "query": "cipher"})
        + "\n",
        encoding="utf-8",
    )
    source = SourceFile(
        path=path,
        revision="a" * 40,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        byte_count=path.stat().st_size,
        row_count=2,
        columns=("qid", "query"),
    )
    with pytest.raises(ValueError, match="schema"):
        validate_query_source(source, expected_revision="a" * 40)


def test_validate_query_source_rejects_missing_row_count(tmp_path: Path) -> None:
    path = tmp_path / "queries.jsonl"
    path.write_text('{"qid":"en-1","query":"cipher"}\n', encoding="utf-8")
    source = SourceFile(
        path=path,
        revision="a" * 40,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        byte_count=path.stat().st_size,
        columns=("qid", "query"),
    )
    with pytest.raises(ValueError, match="metadata"):
        validate_query_source(source, expected_revision="a" * 40)


def test_validate_qrel_source_rejects_missing_pinned_metadata(tmp_path: Path) -> None:
    path = tmp_path / "qrel_evidence.txt"
    path.write_text("1 Q0 d1 1\n", encoding="utf-8")
    source = SourceFile(path=path, revision="a" * 40)
    with pytest.raises(ValueError, match="metadata"):
        validate_qrel_source(source, expected_revision="a" * 40)


def test_load_qrels_rejects_query_with_no_positive_judgment(tmp_path: Path) -> None:
    docs = tmp_path / "docs.jsonl"
    docs.write_text(
        '{"docid":"d1","text":"one","url":"https://one"}\n'
        '{"docid":"d2","text":"two","url":"https://two"}\n',
        encoding="utf-8",
    )
    qrels = tmp_path / "qrel_evidence.txt"
    qrels.write_text("1 Q0 d1 0\n", encoding="utf-8")
    source = _source_file(docs)
    manifest = SourceManifest(
        root=tmp_path,
        revisions={"mast_corpus": "a" * 40, "qrels": "e" * 40},
        files={"mast_corpus": (source,), "qrels": (qrels,)},
        query_ids=frozenset({"1"}),
        document_ids=frozenset({"d1", "d2"}),
    )
    with pytest.raises(ValueError, match="positive"):
        load_qrels(manifest, "evidence")


def test_tevatron_and_mast_source_metadata_must_match() -> None:
    mast = SourceFile(
        path=Path("mast.parquet"),
        revision="a" * 40,
        sha256="1" * 64,
        byte_count=10,
        row_count=1,
        columns=("docid", "text", "url"),
    )
    tevatron = SourceFile(
        path=Path("tevatron.parquet"),
        revision="b" * 40,
        sha256="2" * 64,
        byte_count=10,
        row_count=1,
        columns=("docid", "text", "url"),
    )
    with pytest.raises(ValueError, match="parity"):
        data_module.validate_corpus_parity((mast,), (tevatron,))


def test_parquet_documents_use_batch_iteration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow.parquet as parquet

    path = tmp_path / "docs.parquet"
    path.write_bytes(b"synthetic parquet placeholder")
    source = SourceFile(
        path=path,
        revision="a" * 40,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        byte_count=path.stat().st_size,
        row_count=1,
        columns=("docid", "text", "url"),
    )

    class Batch:
        def to_pylist(self) -> list[dict[str, str]]:
            return [{"docid": "d1", "text": "one", "url": "https://one"}]

    class ParquetFile:
        def __init__(self, ignored_path: Path) -> None:
            pass

        def iter_batches(self, **kwargs: object) -> list[Batch]:
            return [Batch()]

    monkeypatch.setattr(parquet, "ParquetFile", ParquetFile)
    monkeypatch.setattr(
        parquet,
        "read_table",
        lambda path: (_ for _ in ()).throw(AssertionError("whole-file read")),
    )
    manifest = SourceManifest(
        root=tmp_path,
        revisions={"mast_corpus": "a" * 40},
        files={"mast_corpus": (source,)},
    )
    assert [document.docid for document in iter_documents(manifest)] == ["d1"]


def test_artifact_root_rejects_tracked_repo_path() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config = SimpleNamespace(artifact_root=repo_root / "tracked")
    with pytest.raises(ValueError, match="private"):
        data_module.secure_artifact_root(config)


def test_metadata_only_manifest_stays_metadata_only_with_stale_files(
    tmp_path: Path,
) -> None:
    stale = tmp_path / "existing.jsonl"
    stale.write_text("{}\n", encoding="utf-8")
    manifest = SourceManifest(
        root=tmp_path,
        revisions={"mast_corpus": "a" * 40},
        files={"mast_corpus": (stale,)},
        validation_mode="metadata-only",
    )
    data_module._write_manifest(manifest)
    payload = json.loads((tmp_path / "source-manifest.json").read_text())
    assert payload["validation"] == "metadata-only"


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
