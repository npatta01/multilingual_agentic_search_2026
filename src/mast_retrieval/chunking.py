"""Deterministic semantic construction of canonical passage spans."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from semantic_text_splitter import TextSplitter

from mast_retrieval.data import secure_artifact_root
from mast_retrieval.types import Document, Passage


@dataclass(frozen=True, slots=True)
class ChunkSpec:
    """Token target and overlap for one canonical chunk configuration."""

    tokens: int
    overlap: int

    def __post_init__(self) -> None:
        if self.tokens <= 0 or self.overlap <= 0 or self.overlap >= self.tokens:
            raise ValueError("chunk tokens and overlap must be positive and ordered")


def _token_offsets(tokenizer: Any, text: str) -> tuple[tuple[int, int], ...]:
    """Call a tokenizer without permitting silent truncation.

    The Qwen3 tokenizer and the fake tokenizer used by unit tests both expose
    Hugging Face's ``offset_mapping`` interface.  Special tokens and empty
    mappings are discarded because canonical spans contain source text only.
    """

    try:
        encoded = tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=False,
            truncation=False,
        )
    except TypeError as exc:
        raise ValueError(
            "tokenizer must support offset mappings with truncation disabled"
        ) from exc
    if not isinstance(encoded, Mapping) or "offset_mapping" not in encoded:
        raise ValueError("tokenizer did not return offset_mapping")
    raw: Any = encoded["offset_mapping"]
    try:
        entries = list(raw)
    except TypeError as exc:
        raise ValueError("tokenizer offset_mapping is malformed") from exc
    # Batched tokenizers sometimes return [offsets] even for one input.
    if entries and _is_nested_offset_mapping(entries[0]):
        if len(entries) != 1:
            raise ValueError("tokenizer returned batched offset mappings")
        entries = list(entries[0])

    offsets: list[tuple[int, int]] = []
    previous_start = 0
    previous_end = 0
    for entry in entries:
        try:
            values = list(entry)
        except TypeError as exc:
            raise ValueError("tokenizer offset_mapping is malformed") from exc
        if len(values) != 2:
            raise ValueError("tokenizer offset_mapping entries must have two values")
        start, end = values
        if type(start) is not int or type(end) is not int:
            raise ValueError("tokenizer offsets must be integer character positions")
        if start == end == 0:
            continue
        if start < 0 or end <= start or end > len(text):
            raise ValueError("tokenizer offset is outside document text")
        if offsets and (start < previous_start or end < previous_end):
            raise ValueError("tokenizer offsets must be monotonic")
        offsets.append((start, end))
        previous_start, previous_end = start, end
    return tuple(offsets)


def _is_nested_offset_mapping(value: Any) -> bool:
    if isinstance(value, (str, bytes)):
        return False
    try:
        values = list(value)
    except TypeError:
        return False
    return bool(values) and not isinstance(values[0], int)


def _semantic_splitter(tokenizer: Any, spec: ChunkSpec) -> TextSplitter:
    """Build the package splitter without enabling its parallel batch API."""

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        disable_truncation = getattr(backend, "no_truncation", None)
        if callable(disable_truncation):
            disable_truncation()
        return TextSplitter.from_huggingface_tokenizer(
            backend,
            spec.tokens,
            overlap=spec.overlap,
            trim=False,
        )
    return TextSplitter.from_callback(
        lambda text: len(_token_offsets(tokenizer, text)),
        spec.tokens,
        overlap=spec.overlap,
        trim=False,
    )


def _passage_id(docid: str, start_char: int, end_char: int, text_sha256: str) -> str:
    value = f"{docid}{start_char}{end_char}{text_sha256}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _make_passage(
    document: Document,
    ordinal: int,
    start_char: int,
    end_char: int,
) -> Passage:
    text = document.text[start_char:end_char]
    text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return Passage(
        passage_id=_passage_id(document.docid, start_char, end_char, text_sha256),
        docid=document.docid,
        ordinal=ordinal,
        start_char=start_char,
        end_char=end_char,
        text=text,
        text_sha256=text_sha256,
    )


class PassageChunker:
    """Reusable semantic splitter for one tokenizer and chunk specification."""

    __slots__ = ("_splitter",)

    def __init__(self, tokenizer: Any, spec: ChunkSpec) -> None:
        self._splitter = _semantic_splitter(tokenizer, spec)

    def chunk(self, document: Document) -> tuple[Passage, ...]:
        """Construct stable source-text passages for one document."""

        if not document.text or document.text.isspace():
            return ()
        chunks = self._splitter.chunk_indices(document.text)
        passages: list[Passage] = []
        for start_char, text in chunks:
            if not text:
                raise AssertionError("semantic splitter returned an empty chunk")
            end_char = start_char + len(text)
            passages.append(
                _make_passage(document, len(passages), start_char, end_char)
            )
        result = tuple(passages)
        validate_passage_coverage(document, result)
        return result


def chunk_document(
    document: Document, tokenizer: Any, spec: ChunkSpec
) -> tuple[Passage, ...]:
    """Construct stable, package-segmented source-text passages for one document."""

    return PassageChunker(tokenizer, spec).chunk(document)


def validate_passage_coverage(
    document: Document, passages: Sequence[Passage]
) -> None:
    """Validate offsets, source hashes, IDs, ordering, and text coverage."""

    previous_start = -1
    previous_end = -1
    covered = [False] * len(document.text)
    seen_ids: set[str] = set()
    for expected_ordinal, passage in enumerate(passages):
        if passage.docid != document.docid:
            raise ValueError("passage belongs to a different document")
        if passage.ordinal != expected_ordinal:
            raise ValueError("passage ordinals must be contiguous")
        if not (0 <= passage.start_char < passage.end_char <= len(document.text)):
            raise ValueError("passage offsets are outside document text")
        if passage.start_char < previous_start or passage.end_char < previous_end:
            raise ValueError("passage offsets are not monotonic")
        expected_text = document.text[passage.start_char : passage.end_char]
        if passage.text != expected_text:
            raise ValueError("passage text does not match source offsets")
        expected_hash = hashlib.sha256(passage.text.encode("utf-8")).hexdigest()
        if passage.text_sha256 != expected_hash:
            raise ValueError("passage text hash does not match passage text")
        expected_id = _passage_id(
            document.docid,
            passage.start_char,
            passage.end_char,
            expected_hash,
        )
        if passage.passage_id != expected_id:
            raise ValueError("passage ID does not match canonical identity")
        if passage.passage_id in seen_ids:
            raise ValueError("duplicate passage ID")
        seen_ids.add(passage.passage_id)
        for index, char in enumerate(passage.text, passage.start_char):
            if not char.isspace():
                covered[index] = True
        previous_start = passage.start_char
        previous_end = passage.end_char

    if any(
        not char.isspace() and not covered[index]
        for index, char in enumerate(document.text)
    ):
        raise ValueError("passages leave non-whitespace source text uncovered")


def _manifest_rows(passages: Sequence[Passage]) -> list[dict[str, object]]:
    return [
        {
            "passage_id": passage.passage_id,
            "docid": passage.docid,
            "ordinal": passage.ordinal,
            "start_char": passage.start_char,
            "end_char": passage.end_char,
            "text_sha256": passage.text_sha256,
        }
        for passage in passages
    ]


def passage_manifest_hash(passages: Sequence[Passage]) -> str:
    """Hash passage metadata only; source text never enters the manifest."""

    payload = json.dumps(
        _manifest_rows(passages), ensure_ascii=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_passage_manifest(path: Path, passages: Sequence[Passage]) -> Path:
    """Write a metadata-only manifest suitable for tracking."""

    payload = {
        "schema": "mast-passage-manifest-v1",
        "passage_count": len(passages),
        "document_count": len({passage.docid for passage in passages}),
        "manifest_sha256": passage_manifest_hash(passages),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def write_passage_parquet(path: Path, passages: Sequence[Passage]) -> Path:
    """Write passage text and metadata only below the private artifact root."""

    resolved = path.resolve()
    secure_artifact_root(resolved)
    try:
        import pyarrow as pa  # type: ignore[import-untyped]
        import pyarrow.parquet as parquet  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - dependency is project runtime.
        raise RuntimeError("pyarrow is required to write passage Parquet") from exc
    rows = [
        {
            **row,
            "text": passage.text,
        }
        for row, passage in zip(_manifest_rows(passages), passages, strict=True)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    parquet.write_table(pa.Table.from_pylist(rows), temporary)
    temporary.replace(path)
    return path


__all__ = [
    "ChunkSpec",
    "PassageChunker",
    "chunk_document",
    "passage_manifest_hash",
    "validate_passage_coverage",
    "write_passage_manifest",
    "write_passage_parquet",
]
