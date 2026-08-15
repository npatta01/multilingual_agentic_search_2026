"""Privacy-safe paired query conditions and the immutable qid split.

The catalog keeps encrypted rows and non-sensitive metadata.  Query plaintext is
created only by :meth:`QueryCatalog.iter_condition` while a caller is about to
pass a query to a model.  The manifest writer intentionally knows nothing about
the resulting ``QueryRecord.text`` field.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from mast_retrieval.privacy import decrypt_string, safe_sha256
from mast_retrieval.types import QueryRecord

type Condition = Literal["native", "mt_en", "oracle_en"]
type Qid = int | str


@dataclass(frozen=True, slots=True)
class QueryPartition:
    """Disjoint, immutable development and holdout numeric qid sets."""

    development: frozenset[Qid]
    holdout: frozenset[Qid]

    def __post_init__(self) -> None:
        development = frozenset(self.development)
        holdout = frozenset(self.holdout)
        if development & holdout:
            raise ValueError("qid partition development and holdout sets overlap")
        object.__setattr__(self, "development", development)
        object.__setattr__(self, "holdout", holdout)

    @property
    def all(self) -> frozenset[Qid]:
        """Return every qid in this partition."""

        return self.development | self.holdout


def _decimal_qid(qid: object) -> int:
    """Parse a qid carrying a numeric source id.

    Upstream files have appeared with both ``"17"`` and language-prefixed
    identifiers such as ``"de-17"``.  The split always uses the trailing
    decimal source id, while preserving no upstream text in any artifact.
    """

    if isinstance(qid, bool):
        raise ValueError("query qid must be numeric")
    if isinstance(qid, int):
        value = qid
    elif isinstance(qid, str):
        value_text = qid.rsplit("-", 1)[-1].strip()
        if not value_text.isdecimal():
            raise ValueError("query qid must end in a decimal source id")
        value = int(value_text, 10)
    else:
        raise ValueError("query qid must be numeric")
    if value < 0:
        raise ValueError("query qid must be non-negative")
    return value


def qid_partition(qids: Iterable[Qid], seed: str) -> QueryPartition:
    """Split qids by SHA-256 of ``seed:decimal_qid``.

    The pilot has 50 source qids, producing exactly 30 development and 20
    holdout ids.  The function also handles smaller synthetic sets using the
    same 60/40 boundary, which keeps tests and fixture stages convenient while
    preserving the live split contract.
    """

    if not isinstance(seed, str) or not seed:
        raise ValueError("split seed must be a non-empty string")
    original: dict[int, Qid] = {}
    for qid in qids:
        numeric = _decimal_qid(qid)
        if numeric in original and original[numeric] != qid:
            raise ValueError("qid aliases resolve to the same numeric source id")
        original[numeric] = qid
    ordered = sorted(
        original,
        key=lambda numeric: hashlib.sha256(
            f"{seed}:{numeric}".encode()
        ).digest(),
    )
    development_count = (len(ordered) * 3) // 5
    development = frozenset(
        original[numeric] for numeric in ordered[:development_count]
    )
    holdout = frozenset(
        original[numeric] for numeric in ordered[development_count:]
    )
    return QueryPartition(development, holdout)


@dataclass(frozen=True, slots=True)
class QueryMetadata:
    """Non-plaintext metadata for one unique language-by-qid row."""

    source_qid: int
    language: str
    source_dataset: str
    ciphertext_sha256: str
    text_sha256: str | None
    conditions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _EncryptedQuery:
    source_qid: int
    language: str
    source_dataset: tuple[str, ...]
    ciphertext: str
    ciphertext_sha256: str


def _source_language(path: Path) -> str:
    parts = path.parts
    for index, part in enumerate(parts):
        if part == "data" and index + 1 < len(parts):
            return parts[index + 1]
    if path.parent.name:
        return path.parent.name
    raise ValueError("query source row is missing language")


def _row_iter(
    rows: Any,
    *,
    source_dataset: str | None = None,
    source_language: str | None = None,
) -> Iterator[tuple[Mapping[str, Any], str | None, str | None]]:
    """Normalize supported row containers without touching query values."""

    if isinstance(rows, Mapping):
        # A single query row has the exact source schema plus optional metadata.
        if "qid" in rows or "query" in rows:
            yield rows, source_dataset, source_language
            return
        # A mapping keyed by source dataset is accepted for the two-track input.
        for dataset, values in rows.items():
            if not isinstance(dataset, str):
                raise ValueError("query source dataset must be a string")
            yield from _row_iter(values, source_dataset=dataset)
        return

    if isinstance(rows, (str, bytes)):
        raise ValueError("query rows must be an iterable of row objects")
    for value in rows:
        if isinstance(value, Mapping):
            yield value, source_dataset, source_language
            continue
        if (
            isinstance(value, tuple)
            and len(value) == 2
            and isinstance(value[1], Mapping)
        ):
            language, row = value
            if not isinstance(language, str):
                raise ValueError("query language must be a string")
            yield row, source_dataset, language
            continue
        raise ValueError("query rows must contain mapping records")


def _manifest_rows(
    manifest: Any,
) -> Iterator[tuple[Mapping[str, Any], str | None, str | None]]:
    """Read query rows from a Task 2 ``SourceManifest`` lazily."""

    # Keep this import private: synthetic catalog use does not need data's
    # optional parquet dependency, and avoids an import cycle at module load.
    from mast_retrieval.data import _read_rows, _source_file

    for dataset in ("multilingual_queries", "indic_queries"):
        for value in manifest.files.get(dataset, ()):
            source = _source_file(value)
            language = _source_language(source.path)
            for row in _read_rows(source.path):
                yield row, dataset, language


class QueryCatalog:
    """An in-memory encrypted catalog with lazy, condition-specific materialization."""

    __slots__ = ("_entries", "_text_hashes", "_canary")

    def __init__(self, entries: Iterable[_EncryptedQuery], canary: str) -> None:
        if not isinstance(canary, str) or not canary:
            raise ValueError("query canary must be a non-empty string")
        by_key: dict[tuple[int, str], _EncryptedQuery] = {}
        for entry in entries:
            key = (entry.source_qid, entry.language)
            previous = by_key.get(key)
            if previous is None:
                by_key[key] = entry
                continue
            if previous.ciphertext != entry.ciphertext:
                raise ValueError("conflicting duplicate query row")
            datasets = tuple(
                sorted(set(previous.source_dataset + entry.source_dataset))
            )
            by_key[key] = _EncryptedQuery(
                source_qid=previous.source_qid,
                language=previous.language,
                source_dataset=datasets,
                ciphertext=previous.ciphertext,
                ciphertext_sha256=previous.ciphertext_sha256,
            )
        self._entries = MappingProxyType(dict(sorted(by_key.items())))
        self._text_hashes: dict[tuple[int, str], str] = {}
        self._canary = canary

    @property
    def qids(self) -> frozenset[int]:
        return frozenset(qid for qid, _language in self._entries)

    @property
    def record_count(self) -> int:
        return len(self._entries)

    @property
    def languages(self) -> frozenset[str]:
        return frozenset(language for _qid, language in self._entries)

    def rows_for(self, qid: Qid) -> tuple[QueryMetadata, ...]:
        """Return metadata rows for a qid, never decrypted query text."""

        numeric = _decimal_qid(qid)
        return tuple(
            QueryMetadata(
                source_qid=entry.source_qid,
                language=entry.language,
                source_dataset="|".join(entry.source_dataset),
                ciphertext_sha256=entry.ciphertext_sha256,
                text_sha256=self._text_hashes.get((entry.source_qid, entry.language)),
                conditions=("oracle_en",) if entry.language == "en" else ("native",),
            )
            for (entry_qid, _language), entry in self._entries.items()
            if entry_qid == numeric
        )

    def _record(
        self, entry: _EncryptedQuery, condition: Condition
    ) -> QueryRecord:
        # This is the sole decryption point.  The resulting text is returned
        # only in the immutable model-input record and is never serialized.
        text = decrypt_string(entry.ciphertext, self._canary)
        text_hash = safe_sha256(text)
        self._text_hashes[(entry.source_qid, entry.language)] = text_hash
        return QueryRecord(
            qid=f"{entry.language}-{entry.source_qid}",
            source_qid=str(entry.source_qid),
            language=entry.language,
            condition=condition,
            text=text,
            text_sha256=text_hash,
        )

    def iter_condition(
        self,
        condition: Condition,
        partition: QueryPartition,
        *,
        translation_manifest: Any = None,
        canary: str | None = None,
    ) -> Iterator[QueryRecord]:
        """Yield model-ready records for one condition and immutable qid split."""

        if condition not in {"native", "oracle_en", "mt_en"}:
            raise ValueError("unknown query condition")
        if condition == "mt_en":
            if (
                translation_manifest is None
                or not isinstance(canary, str)
                or not canary
            ):
                raise ValueError(
                    "mt_en requires a completed translation manifest and canary"
                )
            # Keep the import lazy: query catalog construction and synthetic
            # native/oracle tests must not import an optional translation model.
            from mast_retrieval.translation import iter_mt_queries

            yield from iter_mt_queries(
                translation_manifest,
                canary=canary,
                partition=partition,
            )
            return
        selected = {_decimal_qid(qid) for qid in partition.all}
        unknown = selected - self.qids
        if unknown:
            raise ValueError("qid partition contains unknown source qid")

        for qid in sorted(selected):
            if condition == "oracle_en":
                entry = self._entries.get((qid, "en"))
                if entry is None:
                    raise ValueError(f"oracle_en counterpart missing for qid {qid}")
                yield self._record(entry, "oracle_en")
                continue
            entries = [
                entry
                for (entry_qid, _language), entry in self._entries.items()
                if entry_qid == qid and entry.language != "en"
            ]
            if not entries:
                raise ValueError(
                    f"native condition has no released non-English query for qid {qid}"
                )
            for entry in sorted(entries, key=lambda item: item.language):
                yield self._record(entry, "native")

    def iter_native(self, partition: QueryPartition) -> Iterator[QueryRecord]:
        """Yield released native records for one frozen qid partition."""

        yield from self.iter_condition("native", partition)

    def write_manifest(self, path: Path, partition: QueryPartition) -> None:
        """Write metadata only; no QueryRecord or plaintext field is serialized."""

        payload = {
            "schema": "mast-query-manifest-v1",
            "record_count": self.record_count,
            "languages": sorted(self.languages),
            "qids": sorted(self.qids),
            "partition": {
                "development": sorted(
                    _decimal_qid(qid) for qid in partition.development
                ),
                "holdout": sorted(_decimal_qid(qid) for qid in partition.holdout),
            },
            "rows": [
                {
                    "source_qid": entry.source_qid,
                    "language": entry.language,
                    "source_dataset": "|".join(entry.source_dataset),
                    "ciphertext_sha256": entry.ciphertext_sha256,
                    "text_sha256": self._text_hashes.get(
                        (entry.source_qid, entry.language)
                    ),
                    "condition_provenance": (
                        ["oracle_en"] if entry.language == "en" else ["native"]
                    ),
                }
                for (_qid, _language), entry in self._entries.items()
            ],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    @staticmethod
    def write_partition(path: Path, partition: QueryPartition, *, seed: str) -> None:
        """Persist only numeric qids and the split seed."""

        payload = {
            "schema": "mast-qid-partition-v1",
            "seed": seed,
            "development": sorted(_decimal_qid(qid) for qid in partition.development),
            "holdout": sorted(_decimal_qid(qid) for qid in partition.holdout),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def build_query_catalog(rows: Any, *, canary: str) -> QueryCatalog:
    """Build a deduplicated encrypted catalog from source rows or a manifest."""

    if not isinstance(canary, str) or not canary:
        raise ValueError("query canary must be a non-empty string")
    iterator = _manifest_rows(rows) if hasattr(rows, "files") else _row_iter(rows)
    entries: list[_EncryptedQuery] = []
    for row, dataset_hint, language_hint in iterator:
        qid = row.get("qid")
        ciphertext = row.get("query")
        language = row.get("language", language_hint)
        # A dataset mapping is authoritative provenance.  This prevents a
        # copied row's optional metadata from hiding that it appeared in both
        # upstream tracks (the required Bengali/Hindi/Tamil dedup case).
        dataset = dataset_hint or row.get("source_dataset")
        if not isinstance(language, str) or not language.strip():
            raise ValueError("query source row is missing language")
        if not isinstance(dataset, str) or not dataset.strip():
            raise ValueError("query source row is missing source dataset")
        if not isinstance(ciphertext, str) or not ciphertext:
            raise ValueError("query source row is missing encrypted query value")
        numeric = _decimal_qid(qid)
        entries.append(
            _EncryptedQuery(
                source_qid=numeric,
                language=language.strip().lower(),
                source_dataset=(dataset.strip(),),
                ciphertext=ciphertext,
                ciphertext_sha256=safe_sha256(ciphertext),
            )
        )
    if not entries:
        raise ValueError("query catalog must contain at least one row")
    return QueryCatalog(entries, canary)
