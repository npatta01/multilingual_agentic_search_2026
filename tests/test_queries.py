"""Deterministic, privacy-safe query catalog tests."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import pytest
from typer.testing import CliRunner

import mast_retrieval.cli as cli_module
import mast_retrieval.queries as queries_module
from mast_retrieval.data import SourceFile, SourceManifest
from mast_retrieval.queries import (
    QueryCatalog,
    QueryPartition,
    build_query_catalog,
    qid_partition,
)


def encrypt_for_test(plaintext: str, canary: str) -> str:
    key = hashlib.sha256(canary.encode()).digest()
    raw = plaintext.encode()
    return base64.b64encode(
        bytes(value ^ key[index % len(key)] for index, value in enumerate(raw))
    ).decode()


def synthetic_rows(
    qids: Iterable[int], languages: Iterable[str], *, canary: str = "test-canary"
) -> list[dict[str, str]]:
    return [
        {
            "qid": str(qid),
            "query": encrypt_for_test(f"{language} query {qid}", canary),
            "language": language,
            "source_dataset": "synthetic",
        }
        for qid in qids
        for language in languages
    ]


def synthetic_catalog(
    qids: Iterable[int], languages: Iterable[str]
) -> QueryCatalog:
    return build_query_catalog(synthetic_rows(qids, languages), canary="test-canary")


def test_split_is_by_qid_and_keeps_languages_together() -> None:
    catalog = synthetic_catalog(qids=range(50), languages=("en", "de", "hi"))
    partition = qid_partition(catalog.qids, "mast-2026-pilot-v1")
    assert len(partition.development) == 30
    assert len(partition.holdout) == 20
    assert partition.development.isdisjoint(partition.holdout)
    assert all(catalog.rows_for(qid) for qid in partition.development)
    for qid in partition.development | partition.holdout:
        assert catalog.rows_for(qid)


def test_identical_indic_cross_track_rows_collapse() -> None:
    rows = synthetic_rows((1,), ("bn", "hi", "ta"))
    # These are the same released rows appearing in both source tracks.
    catalog = build_query_catalog(
        {"multilingual_queries": rows, "indic_queries": rows}, canary="test-canary"
    )
    assert catalog.record_count == 3
    assert catalog.rows_for(1)[0].source_dataset == "indic_queries|multilingual_queries"


def test_live_shape_has_1050_unique_language_qid_rows() -> None:
    languages = (
        "ar",
        "bn",
        "cy",
        "de",
        "en",
        "es",
        "fi",
        "fr",
        "gu",
        "hi",
        "kn",
        "ml",
        "or",
        "pa",
        "ru",
        "sw",
        "ta",
        "te",
        "th",
        "ur",
        "zh",
    )
    multilingual = synthetic_rows(range(1, 51), languages)
    indic = [row for row in multilingual if row["language"] in {"bn", "hi", "ta"}]
    catalog = build_query_catalog(
        {"multilingual_queries": multilingual, "indic_queries": indic},
        canary="test-canary",
    )
    assert catalog.record_count == 1_050
    assert len(catalog.qids) == 50
    assert len(catalog.languages) == 21


def test_conflicting_cross_track_duplicate_fails() -> None:
    left = synthetic_rows((1,), ("bn",))[0]
    right = dict(left)
    right["query"] = encrypt_for_test("different Bengali query", "test-canary")
    with pytest.raises(ValueError, match="conflicting duplicate"):
        build_query_catalog(
            {"multilingual_queries": [left], "indic_queries": [right]},
            canary="test-canary",
        )


def test_native_condition_never_substitutes_oracle_text() -> None:
    rows = [
        {
            "qid": "1",
            "query": encrypt_for_test("released English", "test-canary"),
            "language": "en",
            "source_dataset": "synthetic",
        }
    ]
    catalog = build_query_catalog(rows, canary="test-canary")
    partition = QueryPartition(frozenset({1}), frozenset())
    assert [
        record.text for record in catalog.iter_condition("oracle_en", partition)
    ] == ["released English"]


def test_native_uses_native_variant_instead_of_oracle() -> None:
    rows = [
        {
            "qid": "1",
            "query": encrypt_for_test("released English", "test-canary"),
            "language": "en",
            "source_dataset": "synthetic",
        },
        {
            "qid": "1",
            "query": encrypt_for_test("native German", "test-canary"),
            "language": "de",
            "source_dataset": "synthetic",
        },
    ]
    catalog = build_query_catalog(rows, canary="test-canary")
    native = list(
        catalog.iter_condition("native", QueryPartition(frozenset({1}), frozenset()))
    )
    assert [(row.language, row.text) for row in native] == [("de", "native German")]


def test_native_english_only_qid_is_rejected() -> None:
    row = {
        "qid": "1",
        "query": encrypt_for_test("released English", "test-canary"),
        "language": "en",
        "source_dataset": "synthetic",
    }
    catalog = build_query_catalog([row], canary="test-canary")
    with pytest.raises(ValueError, match="native"):
        list(
            catalog.iter_condition(
                "native", QueryPartition(frozenset({1}), frozenset())
            )
        )


def test_catalog_metadata_never_serializes_plaintext(tmp_path: Path) -> None:
    secret = "a query that must stay private"
    row = {
        "qid": "1",
        "query": encrypt_for_test(secret, "test-canary"),
        "language": "de",
        "source_dataset": "synthetic",
    }
    catalog = build_query_catalog([row], canary="test-canary")
    output = tmp_path / "query-manifest.json"
    catalog.write_manifest(output, qid_partition(catalog.qids, "seed"))
    payload = output.read_text()
    assert secret not in payload
    assert '"text"' not in payload
    assert '"plaintext"' not in payload
    json.loads(payload)


def test_decryption_is_lazy_until_condition_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = {
        "qid": "1",
        "query": encrypt_for_test("lazy query", "test-canary"),
        "language": "de",
        "source_dataset": "synthetic",
    }
    calls: list[str] = []
    original = queries_module.decrypt_string

    def observe(ciphertext: str, canary: str) -> str:
        calls.append(ciphertext)
        return original(ciphertext, canary)

    monkeypatch.setattr(queries_module, "decrypt_string", observe)
    catalog = build_query_catalog([row], canary="test-canary")
    assert calls == []
    assert catalog.rows_for(1)[0].text_sha256 is None
    list(catalog.iter_condition("native", QueryPartition(frozenset({1}), frozenset())))
    assert len(calls) == 1


def test_source_row_without_language_is_rejected() -> None:
    row = {"qid": "1", "query": encrypt_for_test("query", "test-canary")}
    with pytest.raises(ValueError, match="language"):
        build_query_catalog([row], canary="test-canary")


def test_prepare_queries_cli_persists_private_metadata_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    query_path = tmp_path / "multilingual_queries" / "data" / "de" / "queries.jsonl"
    query_path.parent.mkdir(parents=True)
    query_path.write_text(
        json.dumps(
            {
                "qid": "1",
                "query": encrypt_for_test("private query", "test-canary"),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = SourceManifest(
        root=tmp_path,
        revisions={},
        files={
            "multilingual_queries": (
                SourceFile(path=query_path, revision=""),
            )
        },
    )
    config = type("Config", (), {"split_seed": "seed"})()
    config_path = tmp_path / "config.toml"
    config_path.write_text("# synthetic\n", encoding="utf-8")
    monkeypatch.setattr(cli_module, "load_config", lambda _path: config)
    monkeypatch.setattr(
        cli_module, "_load_query_source_manifest", lambda _config: manifest
    )
    result = CliRunner().invoke(
        cli_module.app,
        ["prepare-queries", "--config", str(config_path), "--canary", "test-canary"],
    )
    assert result.exit_code == 0, result.stdout
    query_manifest = (tmp_path / "query-manifest.json").read_text()
    partition = (tmp_path / "qid-partition.json").read_text()
    assert "private query" not in query_manifest + partition
    assert '"text"' not in query_manifest
    assert '"text_sha256":' in query_manifest
    assert '"development":' in partition and '"holdout":' in partition


def test_prepare_queries_cli_can_freeze_metadata_without_decryption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    query_path = tmp_path / "multilingual_queries" / "data" / "de" / "queries.jsonl"
    query_path.parent.mkdir(parents=True)
    query_path.write_text(
        json.dumps({"qid": "1", "query": "ciphertext-only"}) + "\n",
        encoding="utf-8",
    )
    manifest = SourceManifest(
        root=tmp_path,
        revisions={},
        files={
            "multilingual_queries": (
                SourceFile(path=query_path, revision=""),
            )
        },
    )
    config = type("Config", (), {"split_seed": "seed"})()
    config_path = tmp_path / "config.toml"
    config_path.write_text("# synthetic\n", encoding="utf-8")
    monkeypatch.setattr(cli_module, "load_config", lambda _path: config)
    monkeypatch.setattr(
        cli_module, "_load_query_source_manifest", lambda _config: manifest
    )
    result = CliRunner().invoke(
        cli_module.app,
        [
            "prepare-queries",
            "--config",
            str(config_path),
            "--metadata-only",
        ],
    )
    assert result.exit_code == 0, result.stdout
    query_manifest = json.loads((tmp_path / "query-manifest.json").read_text())
    assert query_manifest["rows"][0]["text_sha256"] is None
