"""Private, resumable embedding artifacts and exact passage search."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mast_retrieval.chunking import passage_manifest_hash as hash_passages
from mast_retrieval.models.base import EmbeddingModel, FloatArray
from mast_retrieval.types import Passage, QueryRecord, ScoredPassage


@dataclass(frozen=True, slots=True)
class EmbeddingBatch:
    """One atomically completed vector batch."""

    batch_index: int
    row_start: int
    row_end: int
    path: str
    shape: tuple[int, int]
    dtype: str
    sha256: str
    elapsed_seconds: float
    peak_memory_bytes: int
    device: str

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["shape"] = list(self.shape)
        return value


@dataclass(frozen=True, slots=True)
class EmbeddingManifest:
    """Resumability metadata; it intentionally contains no input plaintext."""

    path: Path
    schema: str
    model_id: str
    model_revision: str
    tokenizer_revision: str
    config_hash: str
    passage_manifest_hash: str
    dimension: int
    dtype: str
    total_rows: int
    batch_size: int
    device: str
    batches: tuple[EmbeddingBatch, ...]

    @property
    def complete(self) -> bool:
        return self.total_rows == 0 or (
            bool(self.batches) and self.batches[-1].row_end == self.total_rows
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "config_hash": self.config_hash,
            "passage_manifest_hash": self.passage_manifest_hash,
            "dimension": self.dimension,
            "dtype": self.dtype,
            "total_rows": self.total_rows,
            "batch_size": self.batch_size,
            "device": self.device,
            "batches": [batch.as_dict() for batch in self.batches],
        }


_SCHEMA = "mast-embedding-manifest-v1"


def embed_shards(
    model: Any,
    passages: Sequence[Passage] | Iterable[Passage] | Path | str,
    output_dir: Path,
    *,
    batch_size: int | None = None,
    passage_manifest_hash: str | None = None,
    model_revision: str | None = None,
    tokenizer_revision: str | None = None,
    config_hash: str | None = None,
    resume: bool = True,
    stop_after_batches: int | None = None,
) -> EmbeddingManifest:
    """Embed passages into atomic ``.npy`` batches and resume safely.

    ``output_dir`` is expected to live below the private artifact root.  The
    function does not write passage text anywhere; only vector metadata and
    checksums enter the manifest.
    """

    if type(batch_size) is not int and batch_size is not None:
        raise ValueError("batch_size must be a positive integer")
    actual_batch_size = batch_size or int(getattr(model, "batch_size", 32))
    if actual_batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if stop_after_batches is not None and (
        type(stop_after_batches) is not int or stop_after_batches <= 0
    ):
        raise ValueError("stop_after_batches must be positive")
    passage_values = _load_passages(passages)
    _validate_passage_text_hashes(passage_values)
    total_rows = len(passage_values)
    computed_passage_hash = hash_passages(passage_values)
    if (
        passage_manifest_hash is not None
        and passage_manifest_hash != computed_passage_hash
    ):
        raise ValueError("passage manifest hash mismatch")
    passage_hash = computed_passage_hash
    resolved_model_revision = model_revision or _revision(model, "model_revision")
    resolved_tokenizer_revision = tokenizer_revision or _revision(
        model, "tokenizer_revision", fallback=resolved_model_revision
    )
    model_id = str(getattr(model, "model_id", "unknown"))
    dimension = int(getattr(model, "dimension", 0))
    if dimension < 0:
        raise ValueError("embedding dimension must be non-negative")
    device = str(getattr(model, "device", "cpu"))
    dtype = "float32"
    resolved_config_hash = config_hash or _config_hash(model, actual_batch_size, dtype)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "embedding-manifest.json"
    existing: EmbeddingManifest | None = None
    if manifest_path.exists():
        if not resume:
            raise ValueError("embedding manifest already exists; pass resume=True")
        existing = read_embedding_manifest(manifest_path)
        _assert_compatible(
            existing,
            model_id=model_id,
            model_revision=resolved_model_revision,
            tokenizer_revision=resolved_tokenizer_revision,
            config_hash=resolved_config_hash,
            passage_hash=passage_hash,
            dimension=dimension or existing.dimension,
            batch_size=actual_batch_size,
        )
        _validate_existing_batches(existing, root)
        batches = list(existing.batches)
        if dimension == 0:
            dimension = existing.dimension
    else:
        orphaned = tuple(root.glob("batch-*.npy"))
        if orphaned:
            raise ValueError("vector batches exist without an embedding manifest")
        batches = []
    completed = {batch.row_start: batch for batch in batches}
    for row_start in range(0, total_rows, actual_batch_size):
        row_end = min(total_rows, row_start + actual_batch_size)
        if row_start in completed:
            batch = completed[row_start]
            if batch.row_end != row_end:
                raise ValueError(
                    "existing embedding batch row range does not match input"
                )
            continue
        started = time.monotonic()
        vectors = np.asarray(
            model.embed_passages(
                [item.text for item in passage_values[row_start:row_end]]
            ),
            dtype=np.float32,
        )
        if vectors.shape != (
            row_end - row_start,
            vectors.shape[1] if vectors.ndim == 2 else -1,
        ):
            raise ValueError("model returned malformed embedding batch")
        if vectors.ndim != 2 or vectors.shape[0] != row_end - row_start:
            raise ValueError("model returned malformed embedding batch")
        if dimension and vectors.shape[1] != dimension:
            raise ValueError("model returned a different embedding dimension")
        dimension = vectors.shape[1]
        if not np.isfinite(vectors).all():
            raise ValueError("embedding vectors must contain only finite values")
        final_path = root / f"batch-{row_start // actual_batch_size:06d}.npy"
        _atomic_save_npy(final_path, vectors)
        checksum = _sha256_file(final_path)
        record = EmbeddingBatch(
            batch_index=row_start // actual_batch_size,
            row_start=row_start,
            row_end=row_end,
            path=final_path.name,
            shape=(int(vectors.shape[0]), int(vectors.shape[1])),
            dtype=str(vectors.dtype),
            sha256=checksum,
            elapsed_seconds=time.monotonic() - started,
            peak_memory_bytes=0,
            device=device,
        )
        batches.append(record)
        batches.sort(key=lambda item: item.row_start)
        manifest = EmbeddingManifest(
            path=manifest_path,
            schema=_SCHEMA,
            model_id=model_id,
            model_revision=resolved_model_revision,
            tokenizer_revision=resolved_tokenizer_revision,
            config_hash=resolved_config_hash,
            passage_manifest_hash=passage_hash,
            dimension=dimension,
            dtype="float32",
            total_rows=total_rows,
            batch_size=actual_batch_size,
            device=device,
            batches=tuple(batches),
        )
        _atomic_write_json(manifest_path, manifest.as_dict())
        if stop_after_batches is not None and len(batches) >= stop_after_batches:
            raise RuntimeError("interrupt requested after completed embedding batches")
    if not batches and total_rows == 0:
        dimension = dimension or 0
    final = EmbeddingManifest(
        path=manifest_path,
        schema=_SCHEMA,
        model_id=model_id,
        model_revision=resolved_model_revision,
        tokenizer_revision=resolved_tokenizer_revision,
        config_hash=resolved_config_hash,
        passage_manifest_hash=passage_hash,
        dimension=dimension,
        dtype="float32",
        total_rows=total_rows,
        batch_size=actual_batch_size,
        device=device,
        batches=tuple(sorted(batches, key=lambda item: item.row_start)),
    )
    _atomic_write_json(manifest_path, final.as_dict())
    return final


def read_embedding_manifest(path: Path) -> EmbeddingManifest:
    """Read and structurally validate a resumable embedding manifest."""

    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read embedding manifest: {exc}") from exc
    if payload.get("schema") != _SCHEMA:
        raise ValueError("unsupported embedding manifest schema")
    batches: list[EmbeddingBatch] = []
    for value in payload.get("batches", []):
        if not isinstance(value, dict):
            raise ValueError("embedding batch metadata is malformed")
        batches.append(
            EmbeddingBatch(
                batch_index=int(value["batch_index"]),
                row_start=int(value["row_start"]),
                row_end=int(value["row_end"]),
                path=str(value["path"]),
                shape=_shape(value["shape"]),
                dtype=str(value["dtype"]),
                sha256=str(value["sha256"]),
                elapsed_seconds=float(value["elapsed_seconds"]),
                peak_memory_bytes=int(value["peak_memory_bytes"]),
                device=str(value["device"]),
            )
        )
    return EmbeddingManifest(
        path=Path(path),
        schema=str(payload["schema"]),
        model_id=str(payload["model_id"]),
        model_revision=str(payload["model_revision"]),
        tokenizer_revision=str(payload["tokenizer_revision"]),
        config_hash=str(payload["config_hash"]),
        passage_manifest_hash=str(payload["passage_manifest_hash"]),
        dimension=int(payload["dimension"]),
        dtype=str(payload["dtype"]),
        total_rows=int(payload["total_rows"]),
        batch_size=int(payload["batch_size"]),
        device=str(payload["device"]),
        batches=tuple(sorted(batches, key=lambda item: item.row_start)),
    )


def _shape(value: Any) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("embedding batch shape is malformed")
    return int(value[0]), int(value[1])


def iter_embedding_batches(
    source: EmbeddingManifest | Path,
) -> Iterator[np.ndarray]:
    """Stream verified vector batches from a manifest."""

    manifest = (
        source
        if isinstance(source, EmbeddingManifest)
        else read_embedding_manifest(source)
    )
    root = manifest.path.parent
    for batch in manifest.batches:
        path = root / batch.path
        if _sha256_file(path) != batch.sha256:
            raise ValueError(f"embedding batch checksum mismatch: {batch.path}")
        values = np.load(path, allow_pickle=False)
        if values.shape != batch.shape or str(values.dtype) != batch.dtype:
            raise ValueError(f"embedding batch shape or dtype mismatch: {batch.path}")
        if not np.isfinite(values).all():
            raise ValueError("embedding vectors must contain only finite values")
        yield np.asarray(values, dtype=np.float32)


def exact_search(
    query: Sequence[float] | np.ndarray,
    passage_vectors: (
        np.ndarray | Iterable[np.ndarray] | EmbeddingManifest | Path | str
    ),
    passages: Sequence[Passage],
    top_k: int,
    *,
    normalized: bool = False,
    batch_size: int | None = None,
) -> Iterator[ScoredPassage]:
    """Return deterministic top-k exact inner-product passage scores.

    Vector batches are consumed once and only a growing top-k candidate set is
    retained.  When ``normalized`` is true, both query and every passage batch
    are checked before treating inner product as cosine similarity.
    """

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    query_array = np.asarray(query, dtype=np.float32)
    if query_array.ndim != 1:
        raise ValueError("query vector must be one-dimensional")
    if not np.isfinite(query_array).all():
        raise ValueError("query vector must contain only finite values")
    if normalized:
        _assert_unit_norm(query_array, "query")
    if isinstance(passage_vectors, str):
        passage_vectors = Path(passage_vectors)
    if isinstance(passages, np.ndarray) and isinstance(passage_vectors, Sequence):
        if all(isinstance(item, Passage) for item in passage_vectors):
            passage_vectors, passages = passages, passage_vectors
    if isinstance(passage_vectors, (EmbeddingManifest, Path)):
        batches = iter_embedding_batches(passage_vectors)
    elif isinstance(passage_vectors, np.ndarray):
        if passage_vectors.ndim != 2:
            raise ValueError("passage vectors must be two-dimensional")
        if batch_size is None or batch_size <= 0:
            batches = iter((np.asarray(passage_vectors, dtype=np.float32),))
        else:
            batches = (
                np.asarray(
                    passage_vectors[start : start + batch_size], dtype=np.float32
                )
                for start in range(0, len(passage_vectors), batch_size)
            )
    else:
        batches = (np.asarray(batch, dtype=np.float32) for batch in passage_vectors)
    candidates: list[tuple[float, int]] = []
    offset = 0
    for vectors in batches:
        if vectors.ndim != 2 or vectors.shape[1] != query_array.shape[0]:
            raise ValueError("passage vectors have an incompatible dimension")
        if not np.isfinite(vectors).all():
            raise ValueError("passage vectors must contain only finite values")
        if normalized:
            for row in vectors:
                _assert_unit_norm(row, "passage")
        scores = _inner_product(query_array, vectors)
        candidates.extend(
            (float(score), offset + index) for index, score in enumerate(scores)
        )
        candidates = _rank_candidates(candidates, passages, top_k)
        offset += len(vectors)
    if offset != len(passages):
        raise ValueError("passage vector rows do not match passage records")
    for score, index in _rank_candidates(candidates, passages, top_k):
        yield ScoredPassage(passage=passages[index], score=score)


def search_query_record(
    query: QueryRecord,
    model: EmbeddingModel,
    passage_vectors: (
        np.ndarray | Iterable[np.ndarray] | EmbeddingManifest | Path | str
    ),
    passages: Sequence[Passage],
    top_k: int,
    *,
    normalized: bool | None = None,
    batch_size: int | None = None,
) -> Iterator[ScoredPassage]:
    """Embed one in-memory query record and run exact passage search.

    Query plaintext is passed directly to the model and never enters an
    artifact, manifest, log, or exception generated by this boundary.  The
    caller can request a deeper page by calling this function again with a
    larger ``top_k``; this keeps it compatible with adaptive unique-document
    collection.
    """

    if not isinstance(query, QueryRecord):
        raise TypeError("query must be a QueryRecord")
    vectors = np.asarray(model.embed_queries([query.text]), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != 1:
        raise ValueError("query embedding model must return one vector")
    if hasattr(model, "dimension") and vectors.shape[1] != model.dimension:
        raise ValueError("query embedding has an incompatible dimension")
    require_normalized = (
        bool(getattr(model, "normalize", False)) if normalized is None else normalized
    )
    return exact_search(
        vectors[0],
        passage_vectors,
        passages,
        top_k,
        normalized=require_normalized,
        batch_size=batch_size,
    )


def _load_passages(
    value: Sequence[Passage] | Iterable[Passage] | Path | str,
) -> tuple[Passage, ...]:
    if isinstance(value, str):
        value = Path(value)
    if isinstance(value, Path):
        try:
            import pyarrow.parquet as parquet  # type: ignore[import-untyped]
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("pyarrow is required to read passage Parquet") from exc
        rows = parquet.read_table(value).to_pylist()
        return tuple(
            Passage(
                passage_id=str(row["passage_id"]),
                docid=str(row["docid"]),
                ordinal=int(row["ordinal"]),
                start_char=int(row["start_char"]),
                end_char=int(row["end_char"]),
                text=str(row["text"]),
                text_sha256=str(row["text_sha256"]),
            )
            for row in rows
        )
    result = tuple(value)
    if any(not isinstance(item, Passage) for item in result):
        raise TypeError("passages must contain Passage records")
    return result


def _revision(model: Any, name: str, fallback: str | None = None) -> str:
    value = getattr(model, name, fallback)
    if not isinstance(value, str) or not value:
        raise ValueError(f"embedding model has no {name}")
    return value


def _validate_passage_text_hashes(passages: Sequence[Passage]) -> None:
    for passage in passages:
        expected = hashlib.sha256(passage.text.encode("utf-8")).hexdigest()
        if passage.text_sha256 != expected:
            raise ValueError(f"passage text hash mismatch for {passage.passage_id}")


def _config_hash(model: Any, batch_size: int, dtype: str) -> str:
    payload = {
        "batch_size": batch_size,
        "dtype": dtype,
        "query_instruction": getattr(model, "query_instruction", ""),
        "query_template": getattr(model, "query_template", None),
        "document_prefix": getattr(model, "document_prefix", ""),
        "pooling": getattr(model, "pooling", ""),
        "normalize": getattr(model, "normalize", False),
        "max_input_tokens": getattr(model, "max_input_tokens", None),
        "dimension": getattr(model, "dimension", 0),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _assert_compatible(
    manifest: EmbeddingManifest,
    *,
    model_id: str,
    model_revision: str,
    tokenizer_revision: str,
    config_hash: str,
    passage_hash: str,
    dimension: int,
    batch_size: int,
) -> None:
    if manifest.model_id != model_id:
        raise ValueError("embedding model mismatch")
    if (
        manifest.model_revision != model_revision
        or manifest.tokenizer_revision != tokenizer_revision
    ):
        raise ValueError("model revision mismatch")
    if manifest.config_hash != config_hash:
        raise ValueError("embedding configuration mismatch")
    if manifest.passage_manifest_hash != passage_hash:
        raise ValueError("passage manifest hash mismatch")
    if manifest.batch_size != batch_size:
        raise ValueError("embedding batch size mismatch")
    if dimension and manifest.dimension != dimension:
        raise ValueError("embedding dimension mismatch")


def _validate_existing_batches(manifest: EmbeddingManifest, root: Path) -> None:
    expected_start = 0
    for batch in manifest.batches:
        if batch.row_start != expected_start or batch.row_end <= batch.row_start:
            raise ValueError("embedding manifest has non-contiguous batches")
        path = root / batch.path
        if _sha256_file(path) != batch.sha256:
            raise ValueError(f"embedding batch checksum mismatch: {batch.path}")
        expected_start = batch.row_end


def _atomic_save_npy(path: Path, values: np.ndarray) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _fsync_directory(path.parent)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _fsync_directory(path.parent)


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:  # pragma: no cover - platform-specific directory support.
        pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inner_product(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return np.asarray(vectors @ query, dtype=np.float32)
    query_tensor = torch.as_tensor(query, dtype=torch.float32)
    vector_tensor = torch.as_tensor(vectors, dtype=torch.float32)
    result = vector_tensor.matmul(query_tensor).detach().cpu().numpy()
    return np.asarray(result, dtype=np.float32)


def _assert_unit_norm(vector: np.ndarray, name: str) -> None:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or abs(norm - 1.0) > 1e-4:
        raise ValueError(
            f"{name} vectors must be normalized before inner-product search"
        )


def _rank_candidates(
    candidates: Iterable[tuple[float, int]], passages: Sequence[Passage], top_k: int
) -> list[tuple[float, int]]:
    result = list(candidates)
    result.sort(key=lambda item: (-item[0], passages[item[1]].passage_id))
    return result[:top_k]


__all__ = [
    "EmbeddingBatch",
    "EmbeddingModel",
    "EmbeddingManifest",
    "FloatArray",
    "embed_shards",
    "exact_search",
    "iter_embedding_batches",
    "read_embedding_manifest",
    "search_query_record",
]
