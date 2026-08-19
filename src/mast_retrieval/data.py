"""Revision-pinned benchmark acquisition and privacy-safe validation."""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from mast_retrieval.config import ExperimentConfig
from mast_retrieval.types import Document

_hf_snapshot_download: Any
try:  # Optional at import time so synthetic tests need no network dependency.
    from huggingface_hub import snapshot_download as _hf_snapshot_download
except ImportError:  # pragma: no cover - exercised only in minimal environments.
    _hf_snapshot_download = None

snapshot_download: Any = _hf_snapshot_download

_CORPUS_FILES = tuple(f"data/train-{index:05d}-of-00007.parquet" for index in range(7))
_SOURCE_REPOS = MappingProxyType(
    {
        "mast_corpus": "mast-benchmark/100k-corpus-2026",
        "tevatron_corpus": "Tevatron/browsecomp-plus-corpus",
        "multilingual_queries": "mast-benchmark/multilingual-queries-2026",
        "indic_queries": "mast-benchmark/indic-queries-2026",
    }
)
_QUERY_PATHS = MappingProxyType(
    {
        "multilingual_queries": tuple(
            f"data/{language}/queries.jsonl"
            for language in (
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
            )
        ),
        "indic_queries": tuple(
            f"data/{language}/queries.jsonl"
            for language in ("bn", "gu", "hi", "kn", "ml", "or", "pa", "ta", "te")
        ),
    }
)
_QREL_PATHS = MappingProxyType(
    {
        "evidence": "topics-qrels/qrel_evidence.txt",
        "gold": "topics-qrels/qrel_golds.txt",
    }
)
_GITHUB_REPO = "texttron/BrowseComp-Plus"
_DOCUMENT_COLUMNS = ("docid", "text", "url")
_QUERY_COLUMNS = ("qid", "query")
_QREL_COLUMNS = ("qid", "iteration", "docid", "relevance")
_CORPUS_ROW_COUNTS = (14314, 14314, 14314, 14314, 14313, 14313, 14313)
_QREL_METADATA = MappingProxyType(
    {
        "evidence": (
            "a6f594975be57339de9e4e9f67f13c044f647feda77c0b84c45a1581e3041bd1",
            76162,
            5064,
        ),
        "gold": (
            "b875af4a745712bee7a94f464ed989232f8c77977c31824428470e11dcb28c73",
            36336,
            2407,
        ),
    }
)
_QUERY_METADATA = MappingProxyType(
    {
        "mast-benchmark/multilingual-queries-2026": MappingProxyType(
            {
                "data/ar/queries.jsonl": (
                    "d190790d2ae6c6f842a76cea5db090f3aa0384f92f0d6fb1295a8b2b9b1fb3cf",
                    55537,
                    50,
                ),
                "data/bn/queries.jsonl": (
                    "53cee12661cf863af5cb80ed2ac289076e58756e3a07e21b4bafed4e0d424021",
                    105589,
                    50,
                ),
                "data/cy/queries.jsonl": (
                    "736fbb82f172125488873b48d43f99311c6f25c6a142591f522933499cebf06a",
                    39493,
                    50,
                ),
                "data/de/queries.jsonl": (
                    "4c4be295e8292f77a3e747fa782219e7d67e0f8e719a2444f35aef1f62e749da",
                    43637,
                    50,
                ),
                "data/en/queries.jsonl": (
                    "02a6ffecb18abe145dcd2e33a5dbd33bd366ce3afe60ad5a3265a4c2a180b903",
                    40365,
                    50,
                ),
                "data/es/queries.jsonl": (
                    "a53b5b1275f3d4d8c71d744283143705bc7f76cffb852b73a6d9ea3658b51d2c",
                    42893,
                    50,
                ),
                "data/fi/queries.jsonl": (
                    "cb0f1bebe4f3e4afd6409728ee668f074d466458d13d48b56eba1cc881b00ad9",
                    41241,
                    50,
                ),
                "data/fr/queries.jsonl": (
                    "4cdca3153fe685364718c6b5a6e39b2215340e182db50aaa1237f81416e84cd1",
                    42177,
                    50,
                ),
                "data/hi/queries.jsonl": (
                    "03b0ce3c324442a7741382657974b626cac87dd8689883a1bf73f8c10e9f2dbd",
                    95297,
                    50,
                ),
                "data/ru/queries.jsonl": (
                    "cafb973832df80c5ba1f023edabd1e5988d0dc9fd8efe17b5ea82ae4473f93e0",
                    70237,
                    50,
                ),
                "data/sw/queries.jsonl": (
                    "8a0a471f3abd3c84ac5c2209d13d77b9ec41b6e837a0e1dce002aa0a465e6031",
                    42013,
                    50,
                ),
                "data/ta/queries.jsonl": (
                    "8c9c115b3c3e7dc3e0c2dd5074bcd98995ab1600fe4ad152401ee37bf08fad6e",
                    126541,
                    50,
                ),
                "data/th/queries.jsonl": (
                    "93e361a5d2b30c71f30be53cda6e154722d4d5475127911d913a4954afe82827",
                    95461,
                    50,
                ),
                "data/ur/queries.jsonl": (
                    "a9b94e672ae24dafb536a25fd9cd0a47cd4a6f2f6d6d3908db83cf7e65b5cebd",
                    64185,
                    50,
                ),
                "data/zh/queries.jsonl": (
                    "a718cebda842124da90f3926f6c9e496067e9178a50e3fba3b0043e1241dfefc",
                    34845,
                    50,
                ),
            }
        ),
        "mast-benchmark/indic-queries-2026": MappingProxyType(
            {
                "data/bn/queries.jsonl": (
                    "53cee12661cf863af5cb80ed2ac289076e58756e3a07e21b4bafed4e0d424021",
                    105589,
                    50,
                ),
                "data/gu/queries.jsonl": (
                    "c3bbb712051fc641e5a3a0ed57384a68daf47866738b3a178fbcd123f9c0c7a7",
                    96149,
                    50,
                ),
                "data/hi/queries.jsonl": (
                    "03b0ce3c324442a7741382657974b626cac87dd8689883a1bf73f8c10e9f2dbd",
                    95297,
                    50,
                ),
                "data/kn/queries.jsonl": (
                    "6f656b6142fa7eb2772c615ae810cbea87757bb8b4a380d7e42544901aeb8522",
                    103549,
                    50,
                ),
                "data/ml/queries.jsonl": (
                    "3a213cb1901c077adae6795ddd4926366e582e9b97be766944fa13b75ed8b3fd",
                    109885,
                    50,
                ),
                "data/or/queries.jsonl": (
                    "60057d041f0e460f731830d6490db3c1f7b8c296dd0cb867bc9d63494b4c766d",
                    102997,
                    50,
                ),
                "data/pa/queries.jsonl": (
                    "7bef9e3dc409f27b7f438e491e2bdbc06587a827e5448a522406af0c7153dcc9",
                    97333,
                    50,
                ),
                "data/ta/queries.jsonl": (
                    "8c9c115b3c3e7dc3e0c2dd5074bcd98995ab1600fe4ad152401ee37bf08fad6e",
                    126541,
                    50,
                ),
                "data/te/queries.jsonl": (
                    "fd1894ca85e1f10a288154ea697e6fcea4ad250638902b627d3a17e3994f6db3",
                    103433,
                    50,
                ),
            }
        ),
    }
)
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_PRIVATE_ARTIFACT_ROOT = (_REPOSITORY_ROOT / "artifacts" / "private").resolve()


@dataclass(frozen=True, slots=True)
class SourceFile:
    """A downloaded file and the metadata it was validated against."""

    path: Path
    revision: str
    sha256: str = ""
    byte_count: int | None = None
    row_count: int | None = None
    columns: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SourceManifest:
    """Validated private source inventory.

    ``files`` maps source keys to local files.  Query IDs are stored as opaque
    identifiers and their numeric aliases only; query/corpus plaintext never
    appears in this record or its JSON serialization.
    """

    root: Path
    revisions: Mapping[str, str]
    files: Mapping[str, tuple[SourceFile | Path, ...]]
    query_ids: frozenset[str] = frozenset()
    document_ids: frozenset[str] = frozenset()
    validation_mode: Literal["metadata-only", "validated"] = "validated"

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))
        object.__setattr__(self, "revisions", MappingProxyType(dict(self.revisions)))
        normalized: dict[str, tuple[SourceFile | Path, ...]] = {}
        for key, values in self.files.items():
            normalized[key] = tuple(values)
        object.__setattr__(self, "files", MappingProxyType(normalized))
        object.__setattr__(self, "query_ids", frozenset(self.query_ids))
        object.__setattr__(self, "document_ids", frozenset(self.document_ids))
        if self.validation_mode not in {"metadata-only", "validated"}:
            raise ValueError("invalid source-manifest validation mode")

    @property
    def document_files(self) -> tuple[SourceFile | Path, ...]:
        """Return organizer corpus files, preferring the MAST mirror."""

        return self.files.get("mast_corpus") or self.files.get("tevatron_corpus", ())


def _source_file(value: SourceFile | Path) -> SourceFile:
    if isinstance(value, SourceFile):
        return value
    return SourceFile(path=Path(value), revision="")


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    byte_count = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            byte_count += len(block)
    return digest.hexdigest(), byte_count


def secure_artifact_root(config: ExperimentConfig | Any) -> Path:
    """Resolve a private artifact root without allowing tracked in-repo paths."""

    raw_value = getattr(config, "artifact_root", config)
    raw = Path(str(raw_value))
    resolved = (
        raw.resolve() if raw.is_absolute() else (_REPOSITORY_ROOT / raw).resolve()
    )
    if resolved.is_relative_to(_REPOSITORY_ROOT) and not resolved.is_relative_to(
        _PRIVATE_ARTIFACT_ROOT
    ):
        raise ValueError("artifact root must be under ignored artifacts/private")
    return resolved


def validate_source_file(
    source: SourceFile,
    *,
    expected_revision: str,
    require_metadata: bool = False,
) -> SourceFile:
    """Validate revision, path, byte count, and SHA-256 for one local file."""

    if source.revision and source.revision != expected_revision:
        raise ValueError("source revision does not match pinned revision")
    if require_metadata and (
        not source.sha256
        or source.byte_count is None
        or source.row_count is None
        or not source.columns
    ):
        raise ValueError("source metadata is incomplete")
    if not source.path.is_file():
        raise ValueError(f"source path does not exist: {source.path}")
    actual_sha256, actual_bytes = _hash_file(source.path)
    if source.sha256 and actual_sha256 != source.sha256:
        raise ValueError("source SHA-256 does not match pinned metadata")
    if source.byte_count is not None and actual_bytes != source.byte_count:
        raise ValueError("source byte count does not match pinned metadata")
    return SourceFile(
        path=source.path,
        revision=expected_revision,
        sha256=actual_sha256,
        byte_count=actual_bytes,
        row_count=source.row_count,
        columns=source.columns,
    )


def _read_rows(path: Path) -> Iterator[Mapping[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"malformed JSON row at {path}:{line_number}"
                    ) from exc
                if not isinstance(row, dict):
                    raise ValueError(
                        f"source row at {path}:{line_number} is not an object"
                    )
                yield row
        return
    if suffix == ".json":
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed JSON source: {path}") from exc
        if not isinstance(raw, list):
            raise ValueError(f"JSON source must contain a list: {path}")
        for row in raw:
            if not isinstance(row, dict):
                raise ValueError(f"source row is not an object: {path}")
            yield row
        return
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as parquet  # type: ignore[import-untyped]
        except (
            ImportError
        ) as exc:  # pragma: no cover - dependency is optional in unit tests.
            raise RuntimeError(
                "pyarrow is required to read Parquet benchmark sources"
            ) from exc
        parquet_file = parquet.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=4096, use_threads=False):
            for row in batch.to_pylist():
                yield row
        return
    raise ValueError(f"unsupported source format: {path.suffix}")


def iter_documents(manifest: SourceManifest) -> Iterator[Document]:
    """Stream validated corpus documents without logging document text."""

    sources = manifest.document_files
    if not sources:
        raise ValueError("source manifest has no corpus files")
    if manifest.files.get("mast_corpus"):
        expected_revision = manifest.revisions.get("mast_corpus", "")
    else:
        expected_revision = manifest.revisions.get("tevatron_corpus", "")
    seen: set[str] = set()
    count = 0
    for value in sources:
        source = _source_file(value)
        if source.path.suffix.lower() in {".jsonl", ".ndjson", ".json", ".parquet"}:
            # Synthetic manifests often already contain validated metadata; this
            # second check catches a changed file before rows are consumed.
            source = validate_source_file(source, expected_revision=expected_revision)
        source_count = 0
        for row in _read_rows(source.path):
            if set(row) != set(_DOCUMENT_COLUMNS) or len(row) != len(_DOCUMENT_COLUMNS):
                raise ValueError(
                    "corpus schema must contain exactly docid, text, and url"
                )
            docid = row.get("docid")
            text = row.get("text")
            url = row.get("url")
            if (
                not isinstance(docid, str)
                or not isinstance(text, str)
                or not isinstance(url, str)
            ):
                raise ValueError("corpus docid, text, and url must be strings")
            if not docid:
                raise ValueError("corpus docid must not be empty")
            if docid in seen:
                raise ValueError(f"duplicate docid: {docid}")
            seen.add(docid)
            count += 1
            source_count += 1
            yield Document(docid=docid, text=text, url=url)
        if source.row_count is None or source_count != source.row_count:
            raise ValueError("corpus row count does not match pinned metadata")
        if source.columns and tuple(source.columns) != _DOCUMENT_COLUMNS:
            raise ValueError("corpus schema metadata does not match pinned schema")
    if manifest.document_ids and seen != manifest.document_ids:
        raise ValueError("corpus document ID set does not match pinned metadata")


def _validate_query_row(row: Mapping[str, Any]) -> tuple[str, str]:
    if set(row) != set(_QUERY_COLUMNS) or len(row) != len(_QUERY_COLUMNS):
        raise ValueError("query schema must contain exactly qid and query")
    qid = row.get("qid")
    query = row.get("query")
    if not isinstance(qid, str) or not qid:
        raise ValueError("query row is missing qid")
    if not isinstance(query, str) or not query:
        raise ValueError("query row is missing encrypted query value")
    return qid, query


def validate_query_source(source: SourceFile, *, expected_revision: str) -> SourceFile:
    """Validate one encrypted query file without decrypting its values."""

    validated = validate_source_file(
        source, expected_revision=expected_revision, require_metadata=True
    )
    seen: set[str] = set()
    count = 0
    for row in _read_rows(validated.path):
        qid, _ = _validate_query_row(row)
        if qid in seen:
            raise ValueError(f"duplicate query ID: {qid}")
        seen.add(qid)
        count += 1
    if count != validated.row_count:
        raise ValueError("query row count does not match pinned metadata")
    if tuple(validated.columns) != _QUERY_COLUMNS:
        raise ValueError("query schema metadata does not match pinned schema")
    return validated


def _iter_qrel_rows(path: Path) -> Iterator[tuple[str, str, str, int]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.split()
            if len(fields) != 4:
                raise ValueError(f"qrels must use four columns at {path}:{line_number}")
            qid, iteration, docid, relevance = fields
            if iteration != "Q0":
                raise ValueError(
                    f"qrels second column must be Q0 at {path}:{line_number}"
                )
            try:
                score = int(relevance)
            except ValueError as exc:
                raise ValueError(
                    f"qrels relevance must be an integer at {path}:{line_number}"
                ) from exc
            if score < 0:
                raise ValueError(
                    f"qrels relevance must be non-negative at {path}:{line_number}"
                )
            yield qid, iteration, docid, score


def validate_qrel_source(source: SourceFile, *, expected_revision: str) -> SourceFile:
    """Validate qrel file metadata and all four-column rows."""

    validated = validate_source_file(
        source, expected_revision=expected_revision, require_metadata=True
    )
    count = sum(1 for _ in _iter_qrel_rows(validated.path))
    if count != validated.row_count:
        raise ValueError("qrel row count does not match pinned metadata")
    if tuple(validated.columns) != _QREL_COLUMNS:
        raise ValueError("qrel schema metadata does not match pinned schema")
    return validated


def validate_corpus_parity(
    mast_sources: Sequence[SourceFile],
    tevatron_sources: Sequence[SourceFile],
) -> None:
    """Assert organizer and Tevatron shards match pinned blob metadata."""

    if len(mast_sources) != len(tevatron_sources):
        raise ValueError("corpus source parity mismatch: shard count")
    for mast, tevatron in zip(mast_sources, tevatron_sources, strict=True):
        if (
            mast.sha256 != tevatron.sha256
            or mast.byte_count != tevatron.byte_count
            or mast.row_count != tevatron.row_count
            or tuple(mast.columns) != tuple(tevatron.columns)
        ):
            raise ValueError("corpus source parity mismatch")


def _qid_aliases(qid: str) -> frozenset[str]:
    if "-" in qid:
        return frozenset({qid, qid.split("-", 1)[1]})
    return frozenset({qid})


def _qrel_file(manifest: SourceManifest, kind: str) -> Path:
    if kind not in _QREL_PATHS:
        raise ValueError("qrel kind must be evidence or gold")
    values = manifest.files.get("qrels", ())
    target = _QREL_PATHS[kind]
    for value in values:
        path = _source_file(value).path
        if path.name == Path(target).name or kind in path.name:
            return path
    if len(values) == 1:
        return _source_file(values[0]).path
    raise ValueError(f"source manifest has no {kind} qrels")


def load_qrels(manifest: SourceManifest, kind: str) -> dict[str, frozenset[str]]:
    """Load positive qrels and enforce selected-query/document coverage."""

    path = _qrel_file(manifest, kind)
    expected_aliases = {
        alias for qid in manifest.query_ids for alias in _qid_aliases(qid)
    }
    values: dict[str, set[str]] = {}
    positive_qids: set[str] = set()
    for qid, _iteration, docid, score in _iter_qrel_rows(path):
        if expected_aliases and not (_qid_aliases(qid) & expected_aliases):
            # The upstream qrels include the complete BrowseComp-Plus set;
            # this run only retains the released MAST query IDs.
            continue
        if manifest.document_ids and docid not in manifest.document_ids:
            raise ValueError(f"qrels references missing document: {docid}")
        values.setdefault(qid, set())
        if score > 0:
            values[qid].add(docid)
            positive_qids.add(qid)
    if expected_aliases:
        present = {alias for qid in values for alias in _qid_aliases(qid)}
        missing = sorted(
            qid for qid in manifest.query_ids if not (_qid_aliases(qid) & present)
        )
        if missing:
            raise ValueError(f"qrels references missing query coverage: {missing[0]}")
        missing_positive = sorted(
            qid
            for qid in manifest.query_ids
            if not any(
                _qid_aliases(qid) & _qid_aliases(positive) for positive in positive_qids
            )
        )
        if missing_positive:
            raise ValueError(
                f"qrels query has no positive judgment: {missing_positive[0]}"
            )
    return {qid: frozenset(docids) for qid, docids in values.items()}


def _http_json(url: str) -> Any:
    request = urllib.request.Request(
        url, headers={"User-Agent": "mast-retrieval-pilot"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"could not resolve pinned source metadata: {url}") from exc


def _hf_files(repo: str, revision: str, paths: Sequence[str]) -> tuple[SourceFile, ...]:
    encoded_repo = urllib.parse.quote(repo, safe="/")
    info = _http_json(
        f"https://huggingface.co/api/datasets/{encoded_repo}/revision/{revision}"
    )
    if info.get("sha") != revision:
        raise ValueError(f"Hub revision mismatch for {repo}")
    tree = _http_json(
        f"https://huggingface.co/api/datasets/{encoded_repo}/tree/{revision}/data?recursive=true"
    )
    by_path = {item.get("path"): item for item in tree if item.get("type") == "file"}
    result: list[SourceFile] = []
    for path in paths:
        item = by_path.get(path)
        if item is None:
            raise ValueError(f"pinned source path is missing: {repo}/{path}")
        lfs = item.get("lfs") or {}
        columns: tuple[str, ...]
        if repo in _QUERY_METADATA:
            expected_sha, expected_bytes, expected_rows = _QUERY_METADATA[repo][path]
            if int(item.get("size", expected_bytes)) != expected_bytes:
                raise ValueError(f"pinned query byte count changed: {repo}/{path}")
            sha256, byte_count, row_count = (
                expected_sha,
                expected_bytes,
                expected_rows,
            )
            columns = _QUERY_COLUMNS
        else:
            index = _CORPUS_FILES.index(path)
            sha256 = str(lfs.get("oid", ""))
            byte_count = int(lfs.get("size", item.get("size", 0)))
            row_count = _CORPUS_ROW_COUNTS[index]
            columns = _DOCUMENT_COLUMNS
        result.append(
            SourceFile(
                path=Path(path),
                revision=revision,
                sha256=sha256,
                byte_count=byte_count,
                row_count=row_count,
                columns=columns,
            )
        )
    return tuple(result)


def _github_revision(revision: str) -> None:
    info = _http_json(f"https://api.github.com/repos/{_GITHUB_REPO}/commits/{revision}")
    if info.get("sha") != revision:
        raise ValueError("GitHub qrels revision mismatch")


def _metadata_files(
    config: ExperimentConfig, root: Path
) -> dict[str, tuple[SourceFile, ...]]:
    files: dict[str, tuple[SourceFile, ...]] = {}
    for kind, repo in _SOURCE_REPOS.items():
        revision = config.source_revisions[kind]
        paths = _CORPUS_FILES if kind.endswith("corpus") else _QUERY_PATHS[kind]
        metadata = _hf_files(repo, revision, paths)
        files[kind] = tuple(
            SourceFile(
                path=root / kind / item.path,
                revision=item.revision,
                sha256=item.sha256,
                byte_count=item.byte_count,
                row_count=item.row_count,
                columns=item.columns,
            )
            for item in metadata
        )
    qrel_revision = config.source_revisions["qrels"]
    _github_revision(qrel_revision)
    files["qrels"] = tuple(
        SourceFile(
            path=root / "qrels" / Path(relative).name,
            revision=qrel_revision,
            sha256=_QREL_METADATA[kind][0],
            byte_count=_QREL_METADATA[kind][1],
            row_count=_QREL_METADATA[kind][2],
            columns=_QREL_COLUMNS,
        )
        for kind, relative in _QREL_PATHS.items()
    )
    return files


def _download_files(
    config: ExperimentConfig, root: Path
) -> dict[str, tuple[SourceFile, ...]]:
    if snapshot_download is None:
        raise RuntimeError("huggingface_hub is required for source downloads")
    files: dict[str, tuple[SourceFile, ...]] = {}
    for kind, repo in _SOURCE_REPOS.items():
        revision = config.source_revisions[kind]
        paths = _CORPUS_FILES if kind.endswith("corpus") else _QUERY_PATHS[kind]
        metadata = _hf_files(repo, revision, paths)
        if any(item.revision != revision for item in metadata):
            raise ValueError(
                f"resolved Hub revision does not match pinned revision for {repo}"
            )
        local = Path(
            snapshot_download(
                repo_id=repo,
                revision=revision,
                repo_type="dataset",
                local_dir=root / kind,
                allow_patterns=list(paths),
            )
        )
        values = []
        metadata_by_path = {str(item.path): item for item in metadata}
        for relative in paths:
            path = local / relative
            expected = metadata_by_path.get(relative)
            if expected is None:
                raise ValueError(f"pinned source path is missing: {repo}/{relative}")
            values.append(
                SourceFile(
                    path=path,
                    revision=revision,
                    sha256=expected.sha256,
                    byte_count=expected.byte_count,
                    row_count=expected.row_count,
                    columns=expected.columns,
                )
            )
        files[kind] = tuple(values)
    qrel_revision = config.source_revisions["qrels"]
    _github_revision(qrel_revision)
    qrel_values: list[SourceFile] = []
    for relative in _QREL_PATHS.values():
        path = root / "qrels" / Path(relative).name
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{_GITHUB_REPO}/{qrel_revision}/{relative}"
        request = urllib.request.Request(
            url, headers={"User-Agent": "mast-retrieval-pilot"}
        )
        try:
            with (
                urllib.request.urlopen(request, timeout=60) as response,
                path.open("wb") as out,
            ):
                out.write(response.read())
        except OSError as exc:
            raise RuntimeError("could not download pinned qrels") from exc
        kind = next(name for name, value in _QREL_PATHS.items() if value == relative)
        expected_sha, expected_bytes, expected_rows = _QREL_METADATA[kind]
        qrel_values.append(
            SourceFile(
                path=path,
                revision=qrel_revision,
                sha256=expected_sha,
                byte_count=expected_bytes,
                row_count=expected_rows,
                columns=_QREL_COLUMNS,
            )
        )
    files["qrels"] = tuple(qrel_values)
    return files


def _query_ids(files: Mapping[str, tuple[SourceFile | Path, ...]]) -> frozenset[str]:
    ids: set[str] = set()
    for kind in ("multilingual_queries", "indic_queries"):
        for value in files.get(kind, ()):
            for row in _read_rows(_source_file(value).path):
                qid = row.get("qid")
                query = row.get("query")
                if not isinstance(qid, str) or not qid:
                    raise ValueError("query row is missing qid")
                if not isinstance(query, str) or not query:
                    raise ValueError("query row is missing encrypted query value")
                ids.add(qid)
    aliases = set(ids)
    for qid in ids:
        aliases.update(_qid_aliases(qid))
    return frozenset(aliases)


def _validated_files(
    files: Mapping[str, tuple[SourceFile | Path, ...]],
    revisions: Mapping[str, str],
    *,
    require_metadata: bool = False,
) -> dict[str, tuple[SourceFile, ...]]:
    validated: dict[str, tuple[SourceFile, ...]] = {}
    for kind, values in files.items():
        expected_revision = revisions.get(kind, "")
        validated[kind] = tuple(
            validate_source_file(
                _source_file(value),
                expected_revision=expected_revision,
                require_metadata=require_metadata,
            )
            for value in values
        )
    return validated


def _write_manifest(manifest: SourceManifest) -> None:
    target = manifest.root / "source-manifest.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "revisions": dict(manifest.revisions),
        "files": {
            kind: [
                {
                    "path": str(_source_file(source).path),
                    "revision": _source_file(source).revision,
                    "sha256": _source_file(source).sha256,
                    "byte_count": _source_file(source).byte_count,
                    "row_count": _source_file(source).row_count,
                    "columns": list(_source_file(source).columns),
                }
                for source in values
            ]
            for kind, values in manifest.files.items()
        },
        "query_id_count": len(manifest.query_ids),
        "document_id_count": len(manifest.document_ids),
        "validation": manifest.validation_mode,
    }
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def prepare_sources(
    config: ExperimentConfig,
    *,
    metadata_only: bool = False,
) -> SourceManifest:
    """Resolve or download all pinned sources and validate their metadata.

    Metadata-only mode performs only revision/path metadata requests and never
    downloads model weights or benchmark file contents.
    """

    root = secure_artifact_root(config) / "sources"
    root.mkdir(parents=True, exist_ok=True)
    revisions = dict(config.source_revisions)
    files = (
        _metadata_files(config, root)
        if metadata_only
        else _download_files(config, root)
    )
    if metadata_only:
        manifest = SourceManifest(
            root=root,
            revisions=revisions,
            files=files,
            validation_mode="metadata-only",
        )
        _write_manifest(manifest)
        return manifest
    validated = _validated_files(files, revisions, require_metadata=True)
    validated["multilingual_queries"] = tuple(
        validate_query_source(
            source, expected_revision=revisions["multilingual_queries"]
        )
        for source in validated["multilingual_queries"]
    )
    validated["indic_queries"] = tuple(
        validate_query_source(source, expected_revision=revisions["indic_queries"])
        for source in validated["indic_queries"]
    )
    validated["qrels"] = tuple(
        validate_qrel_source(source, expected_revision=revisions["qrels"])
        for source in validated["qrels"]
    )
    mast_manifest = SourceManifest(
        root=root,
        revisions=revisions,
        files={"mast_corpus": validated["mast_corpus"]},
    )
    tevatron_manifest = SourceManifest(
        root=root,
        revisions=revisions,
        files={"tevatron_corpus": validated["tevatron_corpus"]},
    )
    mast_ids = frozenset(document.docid for document in iter_documents(mast_manifest))
    tevatron_ids = frozenset(
        document.docid for document in iter_documents(tevatron_manifest)
    )
    validate_corpus_parity(validated["mast_corpus"], validated["tevatron_corpus"])
    if mast_ids != tevatron_ids:
        raise ValueError("corpus source parity mismatch: document IDs")
    query_ids = _query_ids(validated)
    document_ids = mast_ids
    manifest = SourceManifest(
        root=root,
        revisions=revisions,
        files=validated,
        query_ids=query_ids,
        document_ids=document_ids,
    )
    # Validate qrels against both selected query aliases and the corpus IDs.
    load_qrels(manifest, "evidence")
    load_qrels(manifest, "gold")
    _write_manifest(manifest)
    return manifest
