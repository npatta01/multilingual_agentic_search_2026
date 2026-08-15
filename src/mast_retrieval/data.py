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
from typing import Any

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

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))
        object.__setattr__(self, "revisions", MappingProxyType(dict(self.revisions)))
        normalized: dict[str, tuple[SourceFile | Path, ...]] = {}
        for key, values in self.files.items():
            normalized[key] = tuple(values)
        object.__setattr__(self, "files", MappingProxyType(normalized))
        object.__setattr__(self, "query_ids", frozenset(self.query_ids))
        object.__setattr__(self, "document_ids", frozenset(self.document_ids))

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


def validate_source_file(source: SourceFile, *, expected_revision: str) -> SourceFile:
    """Validate revision, path, byte count, and SHA-256 for one local file."""

    if source.revision and source.revision != expected_revision:
        raise ValueError("source revision does not match pinned revision")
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
        table = parquet.read_table(path)
        for row in table.to_pylist():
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
        for row in _read_rows(source.path):
            if tuple(row.keys()) != _DOCUMENT_COLUMNS and not set(
                _DOCUMENT_COLUMNS
            ).issubset(row):
                raise ValueError("corpus schema must contain docid, text, and url")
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
            yield Document(docid=docid, text=text, url=url)
    expected_count = sum(_source_file(value).row_count or 0 for value in sources)
    if expected_count and count != expected_count:
        raise ValueError("corpus row count does not match pinned metadata")
    if manifest.document_ids and seen != manifest.document_ids:
        raise ValueError("corpus document ID set does not match pinned metadata")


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
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.split()
            if len(fields) != 4:
                raise ValueError(f"qrels must use four columns at {path}:{line_number}")
            qid, q0, docid, relevance = fields
            if q0 != "Q0":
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
            if expected_aliases and not (_qid_aliases(qid) & expected_aliases):
                # The upstream qrels include the complete BrowseComp-Plus set;
                # this run only retains the released MAST query IDs.
                continue
            if manifest.document_ids and docid not in manifest.document_ids:
                raise ValueError(f"qrels references missing document: {docid}")
            values.setdefault(qid, set())
            if score > 0:
                values[qid].add(docid)
    if expected_aliases:
        present = {alias for qid in values for alias in _qid_aliases(qid)}
        missing = sorted(
            qid for qid in manifest.query_ids if not (_qid_aliases(qid) & present)
        )
        if missing:
            raise ValueError(f"qrels references missing query coverage: {missing[0]}")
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
        result.append(
            SourceFile(
                path=Path(path),
                revision=revision,
                sha256=str(lfs.get("oid", "")),
                byte_count=int(lfs.get("size", item.get("size", 0))),
                columns=_DOCUMENT_COLUMNS if path.endswith(".parquet") else (),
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
        )
        for relative in _QREL_PATHS.values()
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
        qrel_values.append(SourceFile(path=path, revision=qrel_revision))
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
) -> dict[str, tuple[SourceFile, ...]]:
    validated: dict[str, tuple[SourceFile, ...]] = {}
    for kind, values in files.items():
        expected_revision = revisions.get(kind, "")
        validated[kind] = tuple(
            validate_source_file(
                _source_file(value), expected_revision=expected_revision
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
        "validation": "metadata-only"
        if not any(
            _source_file(value).path.is_file()
            for values in manifest.files.values()
            for value in values
        )
        else "validated",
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

    root = config.artifact_root / "sources"
    root.mkdir(parents=True, exist_ok=True)
    revisions = dict(config.source_revisions)
    files = (
        _metadata_files(config, root)
        if metadata_only
        else _download_files(config, root)
    )
    if metadata_only:
        manifest = SourceManifest(root=root, revisions=revisions, files=files)
        _write_manifest(manifest)
        return manifest
    validated = _validated_files(files, revisions)
    query_ids = _query_ids(validated)
    # Metadata alone cannot safely infer a local corpus ID set; row-level
    # validation below establishes it without persisting text.
    docs = tuple(
        iter_documents(SourceManifest(root, revisions, validated, query_ids=query_ids))
    )
    document_ids = frozenset(document.docid for document in docs)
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
