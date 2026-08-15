"""Deterministic, paragraph-aware construction of canonical passage spans."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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


_PARAGRAPH_BREAK = re.compile(
    r"(?:\r\n|\r|\n)[^\S\r\n]*(?:(?:\r\n|\r|\n))"
)
_SENTENCE_END = re.compile(
    r"[.!?。！？؟۔।॥]+[\"'’”‘“»«)\]}⟩〉》」』）】〕〗〙〛]*"
    r"(?=\s|$)"
)


def _token_end_at_or_before(
    offsets: Sequence[tuple[int, int]], character_end: int
) -> int:
    index = 0
    for index, (_start, end) in enumerate(offsets, 1):
        if end > character_end:
            return index - 1
    return index


def _paragraph_ends(text: str, offsets: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    ends: set[int] = set()
    for match in _PARAGRAPH_BREAK.finditer(text):
        token_end = _token_end_at_or_before(offsets, match.start())
        if token_end:
            ends.add(token_end)
    if offsets:
        ends.add(len(offsets))
    return tuple(sorted(ends))


def _sentence_ends(text: str, offsets: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    ends: set[int] = set()
    for match in _SENTENCE_END.finditer(text):
        token_end = _token_end_at_or_before(offsets, match.end())
        if token_end:
            ends.add(token_end)
    return tuple(sorted(ends))


def _choose_end(
    start: int,
    token_count: int,
    spec: ChunkSpec,
    paragraph_ends: Sequence[int],
    sentence_ends: Sequence[int],
) -> int:
    maximum = min(token_count, start + spec.tokens)
    # A short boundary that would be wholly swallowed by overlap cannot make
    # progress.  Prefer the next useful boundary or the hard token boundary.
    minimum_useful = start + spec.overlap
    for boundaries in (paragraph_ends, sentence_ends):
        candidates = [
            end
            for end in boundaries
            if start < end <= maximum and (end > minimum_useful or end == token_count)
        ]
        if candidates:
            return max(candidates)
    return maximum


def _assert_token_overlap(
    token_spans: Sequence[tuple[int, int]], spec: ChunkSpec
) -> None:
    """Assert that every eligible neighboring span has configured overlap."""

    for (previous_start, previous_end), (start, end) in zip(
        token_spans, token_spans[1:], strict=False
    ):
        if previous_end <= previous_start or end <= start:
            raise AssertionError("invalid token span while checking overlap")
        previous_length = previous_end - previous_start
        if previous_length > spec.overlap:
            expected_start = previous_end - spec.overlap
            if start != expected_start:
                raise AssertionError(
                    "configured token overlap was not preserved between passages"
                )
        elif start <= previous_start:
            # A boundary-shortened span cannot carry the configured overlap;
            # it must nevertheless make forward progress.
            raise AssertionError("boundary-shortened passage did not advance")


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


def chunk_document(
    document: Document, tokenizer: Any, spec: ChunkSpec
) -> tuple[Passage, ...]:
    """Construct stable source-text passages for one document.

    Paragraph and sentence ends are selected only when they fit within the
    target token window.  Every other boundary is a token offset, so source
    character offsets remain reproducible across runs and Unicode scripts.
    """

    if not document.text or document.text.isspace():
        return ()
    offsets = _token_offsets(tokenizer, document.text)
    if not offsets:
        raise ValueError("tokenizer returned no offsets for non-empty document")
    paragraph_ends = _paragraph_ends(document.text, offsets)
    sentence_ends = _sentence_ends(document.text, offsets)

    passages: list[Passage] = []
    token_spans: list[tuple[int, int]] = []
    start = 0
    while start < len(offsets):
        end = _choose_end(
            start,
            len(offsets),
            spec,
            paragraph_ends,
            sentence_ends,
        )
        if end <= start:
            raise AssertionError("chunking failed to advance token position")
        start_char = offsets[start][0]
        end_char = offsets[end - 1][1]
        token_spans.append((start, end))
        passages.append(_make_passage(document, len(passages), start_char, end_char))
        if end == len(offsets):
            break
        # Keep the configured token overlap whenever there are enough fresh
        # tokens in this (possibly boundary-shortened) passage.
        overlap = min(spec.overlap, max(0, end - start - 1))
        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start

    _assert_token_overlap(token_spans, spec)
    result = tuple(passages)
    validate_passage_coverage(document, result)
    return result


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
    "chunk_document",
    "passage_manifest_hash",
    "validate_passage_coverage",
    "write_passage_manifest",
    "write_passage_parquet",
]
