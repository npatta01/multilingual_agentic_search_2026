"""Deterministic paragraph-aware passage construction tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import mast_retrieval.chunking as chunking_module
import mast_retrieval.cli as cli_module
from mast_retrieval.chunking import (
    ChunkSpec,
    chunk_document,
    passage_manifest_hash,
    validate_passage_coverage,
    write_passage_manifest,
)
from mast_retrieval.data import SourceFile
from mast_retrieval.types import Document, Passage


class FakeTokenizer:
    """Whitespace tokenizer exposing Hugging Face-style offset mappings."""

    def __call__(self, text: str, **kwargs: object) -> dict[str, list[tuple[int, int]]]:
        assert kwargs.get("return_offsets_mapping") is True
        assert kwargs.get("add_special_tokens") is False
        assert kwargs.get("truncation") is False
        offsets: list[tuple[int, int]] = []
        start = None
        for index, char in enumerate(text + " "):
            if not char.isspace() and start is None:
                start = index
            elif char.isspace() and start is not None:
                offsets.append((start, index))
                start = None
        return {"offset_mapping": offsets}


@pytest.fixture()
def tokenizer() -> FakeTokenizer:
    return FakeTokenizer()


def test_long_paragraph_has_overlap_and_complete_coverage(
    tokenizer: FakeTokenizer,
) -> None:
    doc = Document("d1", "one two three four five six seven eight", "u")
    passages = chunk_document(doc, tokenizer, ChunkSpec(tokens=4, overlap=1))
    validate_passage_coverage(doc, passages)
    assert [(p.start_char, p.end_char) for p in passages] == [
        (0, 18),
        (14, 33),
        (28, 39),
    ]
    assert [p.text for p in passages] == [
        "one two three four",
        "four five six seven",
        "seven eight",
    ]


def test_empty_text_has_no_passages(tokenizer: FakeTokenizer) -> None:
    assert chunk_document(Document("empty", "", "u"), tokenizer, ChunkSpec(4, 1)) == ()


def test_exact_token_limit_is_one_passage(tokenizer: FakeTokenizer) -> None:
    doc = Document("exact", "one two three four", "u")
    passages = chunk_document(doc, tokenizer, ChunkSpec(4, 1))
    assert len(passages) == 1
    assert passages[0].text == doc.text
    assert passages[0].text_sha256 == hashlib.sha256(doc.text.encode()).hexdigest()


def test_paragraph_boundary_is_preferred_when_it_fits(tokenizer: FakeTokenizer) -> None:
    doc = Document("paragraphs", "one two.\n\nthree four.", "u")
    passages = chunk_document(doc, tokenizer, ChunkSpec(3, 1))
    validate_passage_coverage(doc, passages)
    assert passages[0].text == "one two."
    assert passages[0].end_char == 8
    assert passages[1].text == "two.\n\nthree four."


def test_oversized_paragraph_falls_back_to_sentence_boundary(
    tokenizer: FakeTokenizer,
) -> None:
    doc = Document("sentences", "one two. three four. five six.", "u")
    passages = chunk_document(doc, tokenizer, ChunkSpec(4, 1))
    validate_passage_coverage(doc, passages)
    assert [p.text for p in passages] == ["one two. three four.", "four. five six."]


def test_arabic_and_indic_sentence_punctuation_with_closing_marks(
    tokenizer: FakeTokenizer,
) -> None:
    doc = Document(
        "scripts",
        "هذا سؤال؟» التالي نص عربي طويل. यह प्रश्न।” अगला वाक्य लंबा है",
        "u",
    )
    passages = chunk_document(doc, tokenizer, ChunkSpec(4, 1))
    assert passages[0].text == "هذا سؤال؟»"
    assert passages[1].text.startswith("سؤال؟» التالي نص عربي")
    assert any("प्रश्न।”" in passage.text for passage in passages)


def test_mixed_newlines_unicode_and_repeated_paragraphs_are_stable(
    tokenizer: FakeTokenizer,
) -> None:
    text = "你好 世界\r\n\r\n你好 世界\n\nemoji 🧪 test"
    doc = Document("unicode", text, "u")
    first = chunk_document(doc, tokenizer, ChunkSpec(2, 1))
    second = chunk_document(doc, tokenizer, ChunkSpec(2, 1))
    validate_passage_coverage(doc, first)
    assert first == second
    assert len({p.passage_id for p in first}) == len(first)
    assert [p.text for p in first] == [
        "你好 世界",
        "世界\r\n\r\n你好",
        "你好 世界",
        "世界\n\nemoji",
        "emoji 🧪",
        "🧪 test",
    ]


def test_manifest_contains_hashes_and_counts_but_never_text(
    tokenizer: FakeTokenizer, tmp_path: Path
) -> None:
    path = tmp_path / "passage-manifest.json"
    passages = chunk_document(
        Document("d1", "private text", "u"), tokenizer, ChunkSpec(4, 1)
    )
    digest = passage_manifest_hash(passages)
    write_passage_manifest(path, passages)
    payload = json.loads(path.read_text())
    assert payload["passage_count"] == len(passages)
    assert payload["manifest_sha256"] == digest
    assert "private text" not in path.read_text()
    assert "text" not in payload
    assert set(payload) == {
        "document_count",
        "manifest_sha256",
        "passage_count",
        "schema",
    }


def test_chunk_cli_uses_selected_size_and_writes_private_artifacts(
    tokenizer: FakeTokenizer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Config:
        artifact_root = tmp_path
        chunks = ((8, 1),)

    monkeypatch.setattr(cli_module, "load_config", lambda _path: Config())
    monkeypatch.setattr(
        cli_module,
        "_load_document_source_manifest",
        lambda _config: SimpleNamespace(
            files={
                "mast_corpus": (
                    SourceFile(
                        path=Path("train-00000-of-00007.parquet"),
                        revision="",
                    ),
                )
            },
            root=tmp_path,
            revisions={},
        ),
    )
    monkeypatch.setattr(cli_module, "_load_qwen_tokenizer", lambda: tokenizer)
    monkeypatch.setattr(
        cli_module,
        "iter_documents",
        lambda _manifest: iter((Document("d1", "one two", "u"),)),
    )
    written: list[Path] = []
    monkeypatch.setattr(
        cli_module,
        "write_passage_parquet",
        lambda path, _passages: written.append(path),
    )
    monkeypatch.setattr(
        cli_module,
        "write_passage_manifest",
        lambda path, _passages: written.append(path),
    )
    result = CliRunner().invoke(
        cli_module.app,
        [
            "chunk",
            "--config",
            "configs/pilot.toml",
            "--shard",
            "0000",
            "--tokens",
            "8",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert [path.suffix for path in written] == [".parquet", ".json"]


def test_coverage_rejects_nonmonotonic_end_offsets(tokenizer: FakeTokenizer) -> None:
    doc = Document("d1", "one two three", "u")
    first = chunk_document(doc, tokenizer, ChunkSpec(2, 1))[0]
    malformed = Passage(
        passage_id=hashlib.sha256(
            f"d1{4}{6}{hashlib.sha256(b'tw').hexdigest()}".encode()
        ).hexdigest(),
        docid=first.docid,
        ordinal=1,
        start_char=4,
        end_char=6,
        text=doc.text[4:6],
        text_sha256=hashlib.sha256(doc.text[4:6].encode()).hexdigest(),
    )
    with pytest.raises(ValueError, match="monotonic"):
        validate_passage_coverage(doc, (first, malformed))


def test_internal_overlap_postcondition_rejects_drift() -> None:
    with pytest.raises(AssertionError, match="overlap"):
        chunking_module._assert_token_overlap(
            ((0, 4), (1, 5), (4, 8)), ChunkSpec(4, 1)
        )
