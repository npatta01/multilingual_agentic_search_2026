#!/usr/bin/env python3
"""Run the private shard-0000 regression gate without serializing plaintext."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import resource
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

HEADLINE_METRICS = (
    "evidence_ndcg_at_10",
    "evidence_recall_at_100",
    "gold_ndcg_at_10",
    "gold_recall_at_100",
)
METRIC_TOLERANCE = 0.005
TOP10_OVERLAP_THRESHOLD = 0.95
MAXIMUM_TOP10_BOUNDARY_MARGIN = 0.001
MAXIMUM_TOP10_BOUNDARY_RANK = 12
MINIMUM_PASSAGE_JACCARD = 0.95
SAMPLE_SEED = "mast-issue8-vector-sample-v1"
REGRESSION_PASSAGES_PER_DOCUMENT = 2
EXPECTED_DOCUMENTS = 14_314
EXPECTED_PASSAGES = 63_228
EXPECTED_DIMENSION = 4_096
EXPECTED_PASSAGE_HASH = (
    "91eb860cf289942e347e96e8fe4328094bea63598d55c8da2b1d077e30d4e94c"
)
MINIMUM_VECTOR_COSINE = 0.9999
MAXIMUM_VECTOR_ABSOLUTE_DELTA = 0.001
EXPECTED_CACHE_IDENTITY = (
    "e90a0157d126747164403812449ed476a8534baa7868d4bd36c057af811c235e"
)
EXPECTED_CACHE_URI = (
    "hf://buckets/Npatta01/mast-2026-artifacts/"
    "multilingual_agentic_search_2026/mast-2026-v1/embeddings/"
    f"mast-embedding-cache-v1/{EXPECTED_CACHE_IDENTITY}"
)
EXPECTED_CURRENT_MANIFEST_SHA256 = (
    "e9364f11aeb8b938173955fc8698b37d56725c83ec7c0579ca637870f9e22e33"
)
EXPECTED_LEGACY_MANIFEST_SHA256 = (
    "78abce4e589c67e406d313ebe9b01b9924a370c93ce51581f52cd3778e418ed7"
)
EXPECTED_LEGACY_RESULT_SHA256 = (
    "80cba39354bd44bfd0e58614aa75af66e751bf4936d7a38f1b8687bfdbc13eaa"
)
EXPECTED_MODEL_REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
EXPECTED_EVIDENCE_QRELS_SHA256 = (
    "a6f594975be57339de9e4e9f67f13c044f647feda77c0b84c45a1581e3041bd1"
)
EXPECTED_GOLD_QRELS_SHA256 = (
    "b875af4a745712bee7a94f464ed989232f8c77977c31824428470e11dcb28c73"
)
EXPECTED_CONFIG_HASH = (
    "5e117b6aa5df00002ca6509165b5b0219c8938d1bd3c68ec26568ab7bf9d4ff3"
)
EXPECTED_NATIVE_METRICS = {
    "evidence_ndcg_at_10": 0.30420935751783884,
    "evidence_recall_at_100": 0.6463362840862841,
    "gold_ndcg_at_10": 0.26616846573882647,
    "gold_recall_at_100": 0.7486904761904762,
}


def _native_metrics(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    try:
        native = payload["by_condition"]["native"]
    except (KeyError, TypeError) as exc:
        raise ValueError("metrics have no native condition") from exc
    if not isinstance(native, Mapping):
        raise ValueError("native metrics are malformed")
    return native


def compare_headline_metrics(
    current: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    tolerance: float,
) -> dict[str, Any]:
    """Compare the four predeclared native headline metrics."""

    if tolerance < 0:
        raise ValueError("metric tolerance must be non-negative")
    current_native = _native_metrics(current)
    baseline_native = _native_metrics(baseline)
    deltas: dict[str, float] = {}
    for name in HEADLINE_METRICS:
        try:
            delta = float(current_native[name]) - float(baseline_native[name])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"missing headline metric: {name}") from exc
        deltas[name] = round(delta, 12)
    maximum = max(abs(value) for value in deltas.values())
    return {
        "passed": maximum <= tolerance,
        "tolerance": tolerance,
        "maximum_absolute_delta": maximum,
        "deltas": deltas,
    }


def _candidate_docids(row: Mapping[str, Any]) -> tuple[str, ...]:
    documents = row.get("documents")
    if not isinstance(documents, Sequence) or isinstance(documents, (str, bytes)):
        raise ValueError("candidate documents are malformed")
    result: list[str] = []
    for document in documents[:10]:
        if not isinstance(document, Mapping) or not isinstance(
            document.get("docid"), str
        ):
            raise ValueError("candidate document is malformed")
        result.append(str(document["docid"]))
    if len(result) != 10 or len(set(result)) != 10:
        raise ValueError("candidate row must contain ten unique documents")
    return tuple(result)


def _candidate_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        qid = row.get("qid")
        if not isinstance(qid, str) or not qid or qid in result:
            raise ValueError("candidate qids are malformed or duplicated")
        result[qid] = row
    return result


def compare_top10_overlap(
    current: Sequence[Mapping[str, Any]],
    baseline: Sequence[Mapping[str, Any]],
    *,
    threshold: float,
) -> dict[str, Any]:
    """Measure mean set overlap for aligned top-10 document rankings."""

    if not 0 <= threshold <= 1:
        raise ValueError("overlap threshold must be between zero and one")
    current_by_qid = _candidate_rows(current)
    baseline_by_qid = _candidate_rows(baseline)
    if current_by_qid.keys() != baseline_by_qid.keys() or not current_by_qid:
        raise ValueError("candidate qid populations do not match")
    overlaps = {
        qid: len(
            set(_candidate_docids(current_by_qid[qid]))
            & set(_candidate_docids(baseline_by_qid[qid]))
        )
        / 10.0
        for qid in sorted(current_by_qid)
    }
    mean_overlap = round(sum(overlaps.values()) / len(overlaps), 12)
    mean_passed = mean_overlap >= threshold
    return {
        "passed": mean_passed
        and all(value >= threshold for value in overlaps.values()),
        "mean_passed": mean_passed,
        "mean_overlap": mean_overlap,
        "minimum_overlap": min(overlaps.values()),
        "rows_below_threshold": [
            qid for qid, value in overlaps.items() if value < threshold
        ],
        "threshold": threshold,
    }


def _candidate_documents(row: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    documents = row.get("documents")
    if not isinstance(documents, Sequence) or isinstance(documents, (str, bytes)):
        raise ValueError("candidate documents are malformed")
    if any(not isinstance(document, Mapping) for document in documents):
        raise ValueError("candidate document is malformed")
    return tuple(documents)


def investigate_top10_deviations(
    current: Sequence[Mapping[str, Any]],
    baseline: Sequence[Mapping[str, Any]],
    *,
    threshold: float,
    maximum_boundary_margin: float,
) -> dict[str, Any]:
    """Explain below-threshold rows only when one near-tied boundary doc moved."""

    if maximum_boundary_margin < 0:
        raise ValueError("boundary margin must be non-negative")
    current_by_qid = _candidate_rows(current)
    baseline_by_qid = _candidate_rows(baseline)
    if current_by_qid.keys() != baseline_by_qid.keys() or not current_by_qid:
        raise ValueError("candidate qid populations do not match")
    margins: list[float] = []
    swaps: list[int] = []
    entering_baseline_ranks: list[int] = []
    leaving_current_ranks: list[int] = []
    for qid in sorted(current_by_qid):
        current_documents = _candidate_documents(current_by_qid[qid])
        baseline_documents = _candidate_documents(baseline_by_qid[qid])
        current_ids = tuple(str(row.get("docid")) for row in current_documents)
        baseline_ids = tuple(str(row.get("docid")) for row in baseline_documents)
        if len(set(current_ids)) != len(current_ids) or len(set(baseline_ids)) != len(
            baseline_ids
        ):
            raise ValueError("candidate documents contain duplicate docids")
        current_top10 = set(current_ids[:10])
        baseline_top10 = set(baseline_ids[:10])
        overlap = len(current_top10 & baseline_top10) / 10.0
        if overlap >= threshold:
            continue
        entering = current_top10 - baseline_top10
        leaving = baseline_top10 - current_top10
        if len(entering) != 1 or len(leaving) != 1:
            return {
                "passed": False,
                "investigated_rows": len(margins) + 1,
                "maximum_boundary_margin": None,
                "maximum_doc_swaps": None,
                "maximum_entering_baseline_rank": None,
                "maximum_leaving_current_rank": None,
                "allowed_boundary_margin": maximum_boundary_margin,
                "allowed_boundary_rank": MAXIMUM_TOP10_BOUNDARY_RANK,
            }
        entering_docid = next(iter(entering))
        leaving_docid = next(iter(leaving))
        try:
            entering_baseline_index = baseline_ids.index(entering_docid)
            leaving_current_index = current_ids.index(leaving_docid)
            baseline_margin = float(
                baseline_documents[baseline_ids.index(leaving_docid)]["score"]
            ) - float(baseline_documents[entering_baseline_index]["score"])
            current_margin = float(
                current_documents[current_ids.index(entering_docid)]["score"]
            ) - float(current_documents[leaving_current_index]["score"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("changed candidate scores are malformed") from exc
        if (
            not math.isfinite(baseline_margin)
            or not math.isfinite(current_margin)
            or baseline_margin < 0
            or current_margin < 0
        ):
            raise ValueError("changed candidate scores are not ordered")
        margins.append(max(baseline_margin, current_margin))
        swaps.append(1)
        entering_baseline_ranks.append(entering_baseline_index + 1)
        leaving_current_ranks.append(leaving_current_index + 1)
    maximum_observed = max(margins, default=0.0)
    maximum_swaps = max(swaps, default=0)
    maximum_entering_rank = max(entering_baseline_ranks, default=0)
    maximum_leaving_rank = max(leaving_current_ranks, default=0)
    return {
        "passed": maximum_swaps <= 1
        and maximum_observed <= maximum_boundary_margin
        and maximum_entering_rank <= MAXIMUM_TOP10_BOUNDARY_RANK
        and maximum_leaving_rank <= MAXIMUM_TOP10_BOUNDARY_RANK,
        "investigated_rows": len(margins),
        "maximum_boundary_margin": maximum_observed,
        "maximum_doc_swaps": maximum_swaps,
        "maximum_entering_baseline_rank": maximum_entering_rank,
        "maximum_leaving_current_rank": maximum_leaving_rank,
        "allowed_boundary_margin": maximum_boundary_margin,
        "allowed_boundary_rank": MAXIMUM_TOP10_BOUNDARY_RANK,
    }


def validate_qrel_controls(
    source_root: Path,
    *,
    expected_evidence_sha256: str,
    expected_gold_sha256: str,
) -> dict[str, str]:
    """Bind metric evaluation to the exact pinned qrel bytes."""

    return {
        "evidence_qrels_sha256": validate_pinned_file(
            source_root / "qrels" / "qrel_evidence.txt",
            expected_evidence_sha256,
            "evidence qrels",
        ),
        "gold_qrels_sha256": validate_pinned_file(
            source_root / "qrels" / "qrel_golds.txt",
            expected_gold_sha256,
            "gold qrels",
        ),
    }


def validate_query_adapter(adapter: Any) -> dict[str, Any]:
    """Reject a query encoder that differs from the frozen experiment model."""

    expected = {
        "model_id": "Qwen/Qwen3-Embedding-8B",
        "model_revision": EXPECTED_MODEL_REVISION,
        "tokenizer_revision": EXPECTED_MODEL_REVISION,
        "query_instruction": (
            "Given a web search query, retrieve relevant passages that answer the query"
        ),
        "query_template": "Instruct: {instruction}\nQuery:{text}",
        "document_prefix": "",
        "pooling": "model_card",
        "normalize": True,
        "inference_dtype": "float16",
        "batch_size": 4,
        "_max_input_tokens": 40960,
        "_dimension": EXPECTED_DIMENSION,
    }
    actual = {name: getattr(adapter, name, None) for name in expected}
    if actual != expected:
        raise ValueError("query adapter provenance does not match frozen control")
    return {
        "verified": True,
        "model_id": actual["model_id"],
        "model_revision": actual["model_revision"],
        "tokenizer_revision": actual["tokenizer_revision"],
        "dimension": actual["_dimension"],
    }


def _validated_candidate_shape(
    row: Mapping[str, Any], *, candidate_depth: int, maximum_passages: int
) -> dict[str, frozenset[str]]:
    documents = _candidate_documents(row)
    if len(documents) < candidate_depth:
        raise ValueError("candidate document depth does not match")
    result: dict[str, frozenset[str]] = {}
    for document in documents[:candidate_depth]:
        docid = document.get("docid")
        passages = document.get("passages")
        if (
            not isinstance(docid, str)
            or not docid
            or docid in result
            or not isinstance(passages, Sequence)
            or isinstance(passages, (str, bytes))
            or not 0 < len(passages) <= maximum_passages
        ):
            raise ValueError("candidate document contract is malformed")
        passage_ids: list[str] = []
        for passage in passages:
            if not isinstance(passage, Mapping) or not isinstance(
                passage.get("passage_id"), str
            ):
                raise ValueError("candidate passage contract is malformed")
            passage_ids.append(str(passage["passage_id"]))
        if len(set(passage_ids)) != len(passage_ids):
            raise ValueError("candidate passage IDs are duplicated")
        result[docid] = frozenset(passage_ids)
    return result


def compare_candidate_contract(
    current: Sequence[Mapping[str, Any]],
    baseline: Sequence[Mapping[str, Any]],
    *,
    candidate_depth: int,
    maximum_passages: int,
    minimum_passage_jaccard: float,
) -> dict[str, Any]:
    """Verify query identity, candidate depth, and retained passage behavior."""

    if not 0 <= minimum_passage_jaccard <= 1:
        raise ValueError("passage Jaccard threshold must be between zero and one")
    current_by_qid = _candidate_rows(current)
    baseline_by_qid = _candidate_rows(baseline)
    if current_by_qid.keys() != baseline_by_qid.keys() or not current_by_qid:
        raise ValueError("candidate qid populations do not match")
    metadata_fields = ("source_qid", "language", "condition", "text_sha256")
    metadata_match = True
    count_match = True
    intersection = 0
    union = 0
    shared_documents = 0
    for qid in sorted(current_by_qid):
        current_row = current_by_qid[qid]
        baseline_row = baseline_by_qid[qid]
        metadata_match = metadata_match and all(
            current_row.get(name) == baseline_row.get(name)
            and isinstance(current_row.get(name), str)
            for name in metadata_fields
        )
        current_docs = _validated_candidate_shape(
            current_row,
            candidate_depth=candidate_depth,
            maximum_passages=maximum_passages,
        )
        baseline_docs = _validated_candidate_shape(
            baseline_row,
            candidate_depth=candidate_depth,
            maximum_passages=maximum_passages,
        )
        for docid in current_docs.keys() & baseline_docs.keys():
            current_passages = current_docs[docid]
            baseline_passages = baseline_docs[docid]
            shared_documents += 1
            count_match = count_match and len(current_passages) == len(
                baseline_passages
            )
            intersection += len(current_passages & baseline_passages)
            union += len(current_passages | baseline_passages)
    passage_jaccard = intersection / union if union else 0.0
    return {
        "passed": metadata_match
        and count_match
        and passage_jaccard >= minimum_passage_jaccard,
        "query_metadata_match": metadata_match,
        "shared_document_passage_counts_match": count_match,
        "shared_documents": shared_documents,
        "passage_id_jaccard": passage_jaccard,
        "minimum_passage_id_jaccard": minimum_passage_jaccard,
    }


def deterministic_sample_indexes(
    total: int, count: int, seed: str
) -> tuple[int, ...]:
    """Select stable row indexes without replacement."""

    if type(total) is not int or total <= 0:
        raise ValueError("sample population must be positive")
    if type(count) is not int or not 0 < count <= total:
        raise ValueError("sample count must fit the population")
    if not seed:
        raise ValueError("sample seed is required")
    return tuple(
        sorted(
            range(total),
            key=lambda index: hashlib.sha256(
                f"{seed}:{index}".encode()
            ).digest(),
        )[:count]
    )


def _validated_sample_vectors(
    manifest_path: Path,
    indexes: Sequence[int],
    *,
    normalization_atol: float,
) -> np.ndarray:
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("embedding manifest is unreadable") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("embedding manifest is malformed")
    try:
        total_rows = int(payload["total_rows"])
        dimension = int(payload["dimension"])
        dtype = str(payload["dtype"])
        batches = payload["batches"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("embedding manifest is malformed") from exc
    if (
        total_rows <= 0
        or dimension <= 0
        or dtype != "float32"
        or not isinstance(batches, Sequence)
        or isinstance(batches, (str, bytes))
    ):
        raise ValueError("embedding manifest metadata is invalid")
    if any(type(index) is not int or not 0 <= index < total_rows for index in indexes):
        raise ValueError("vector sample index is outside the artifact")
    if len(set(indexes)) != len(indexes):
        raise ValueError("vector sample indexes must be unique")

    selected: dict[int, np.ndarray] = {}
    expected_start = 0
    for expected_batch_index, batch in enumerate(batches):
        if not isinstance(batch, Mapping):
            raise ValueError("embedding batch metadata is malformed")
        try:
            batch_index = int(batch["batch_index"])
            row_start = int(batch["row_start"])
            row_end = int(batch["row_end"])
            relative = str(batch["path"])
            shape = tuple(int(value) for value in batch["shape"])
            batch_dtype = str(batch["dtype"])
            expected_sha256 = str(batch["sha256"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("embedding batch metadata is malformed") from exc
        expected_name = f"batch-{expected_batch_index:06d}.npy"
        if (
            batch_index != expected_batch_index
            or row_start != expected_start
            or row_end <= row_start
            or relative != expected_name
            or Path(relative).name != relative
            or shape != (row_end - row_start, dimension)
            or batch_dtype != dtype
            or len(expected_sha256) != 64
        ):
            raise ValueError("embedding batch layout is invalid")
        path = manifest_path.parent / relative
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise ValueError("embedding batch is missing") from exc
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("embedding batch checksum mismatch")
        try:
            values = np.load(path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise ValueError("embedding batch array is invalid") from exc
        if (
            values.shape != shape
            or str(values.dtype) != dtype
            or not np.isfinite(values).all()
        ):
            raise ValueError("embedding batch values are invalid")
        norms = np.linalg.norm(values.astype(np.float32), axis=1)
        if not np.allclose(norms, 1.0, rtol=0.0, atol=normalization_atol):
            raise ValueError("embedding batch vectors are not unit-normalized")
        for index in indexes:
            if row_start <= index < row_end:
                selected[index] = np.asarray(
                    values[index - row_start], dtype=np.float32
                )
        expected_start = row_end
    if expected_start != total_rows or len(selected) != len(indexes):
        raise ValueError("embedding batch rows are incomplete")
    return np.stack([selected[index] for index in indexes])


def compare_vector_samples(
    current_manifest: Path,
    legacy_manifest: Path,
    *,
    indexes: Sequence[int],
    minimum_cosine: float,
    maximum_absolute_delta: float,
) -> dict[str, Any]:
    """Validate two complete artifacts, then compare predeclared vector rows."""

    if not indexes:
        raise ValueError("at least one vector sample index is required")
    if not -1 <= minimum_cosine <= 1 or maximum_absolute_delta < 0:
        raise ValueError("vector comparison tolerances are invalid")
    current = _validated_sample_vectors(
        Path(current_manifest), indexes, normalization_atol=1e-4
    )
    legacy = _validated_sample_vectors(
        Path(legacy_manifest), indexes, normalization_atol=1e-3
    )
    if current.shape != legacy.shape:
        raise ValueError("embedding sample shapes do not match")
    cosines = np.sum(current * legacy, axis=1) / (
        np.linalg.norm(current, axis=1) * np.linalg.norm(legacy, axis=1)
    )
    observed_minimum_cosine = round(
        float(np.clip(cosines, -1.0, 1.0).min()), 12
    )
    observed_maximum_delta = round(float(np.max(np.abs(current - legacy))), 12)
    return {
        "passed": observed_minimum_cosine >= minimum_cosine
        and observed_maximum_delta <= maximum_absolute_delta,
        "sample_count": len(indexes),
        "minimum_cosine": observed_minimum_cosine,
        "maximum_absolute_delta": observed_maximum_delta,
        "required_minimum_cosine": minimum_cosine,
        "allowed_maximum_absolute_delta": maximum_absolute_delta,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_pinned_file(path: Path, expected_sha256: str, description: str) -> str:
    """Reject a regression control unless its complete bytes are pinned."""

    actual = _sha256(path)
    if actual != expected_sha256:
        raise ValueError(f"{description} checksum does not match the frozen control")
    return actual


def validate_baseline_metrics(payload: Mapping[str, Any]) -> None:
    """Require the retained native metrics embedded in issue #8."""

    native = _native_metrics(payload)
    if native.get("query_count") != 600:
        raise ValueError("baseline metrics do not match the frozen reference")
    for name, expected in EXPECTED_NATIVE_METRICS.items():
        try:
            value = float(native[name])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "baseline metrics do not match the frozen reference"
            ) from exc
        if not math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-15):
            raise ValueError("baseline metrics do not match the frozen reference")


def validate_canonical_manifest(manifest: Any, manifest_sha256: str) -> None:
    """Require the exact canonical artifact and all frozen provenance fields."""

    expected = {
        "schema": "mast-embedding-manifest-v2",
        "model_id": "Qwen/Qwen3-Embedding-8B",
        "model_revision": EXPECTED_MODEL_REVISION,
        "tokenizer_revision": EXPECTED_MODEL_REVISION,
        "config_hash": EXPECTED_CONFIG_HASH,
        "passage_manifest_hash": EXPECTED_PASSAGE_HASH,
        "inference_dtype": "float16",
        "model_batch_size": 4,
        "dimension": EXPECTED_DIMENSION,
        "dtype": "float32",
        "total_rows": EXPECTED_PASSAGES,
        "batch_size": 256,
        "complete": True,
    }
    if manifest_sha256 != EXPECTED_CURRENT_MANIFEST_SHA256 or any(
        getattr(manifest, name, None) != value for name, value in expected.items()
    ):
        raise ValueError("canonical provenance does not match the frozen artifact")


def validate_cache_proof(
    embed_log_path: Path,
    cache_list_path: Path,
    *,
    cache_identity: str,
    expected_batch_count: int,
) -> dict[str, Any]:
    """Validate the CLI cache hit and the remotely listed completed object set."""

    if cache_identity != EXPECTED_CACHE_IDENTITY:
        raise ValueError("cache identity does not match the canonical artifact")
    try:
        embed_log = embed_log_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError("embedding cache-hit log is unreadable") from exc
    expected_line = (
        f"embedded shard=0000 tokens=2048 rows={EXPECTED_PASSAGES} "
        f"batches={expected_batch_count} cache=hit"
    )
    if not any(
        line == expected_line or line.startswith(expected_line + " ")
        for line in embed_log.splitlines()
    ):
        raise ValueError("embedding cache hit was not proven")
    try:
        rows = json.loads(cache_list_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("remote cache listing is unreadable") from exc
    if not isinstance(rows, list):
        raise ValueError("remote cache listing is malformed")
    paths: list[str] = []
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("path"), str):
            raise ValueError("remote cache listing is malformed")
        paths.append(str(row["path"]))
    marker = f"/{cache_identity}/"
    scoped = [path for path in paths if marker in f"/{path.lstrip('/')}"]
    batch_pattern = re.compile(
        rf"/{cache_identity}/batches/[0-9a-f]{{64}}\.npy$"
    )
    checkpoint_pattern = re.compile(
        rf"/{cache_identity}/checkpoints/[0-9a-f]{{64}}\.mpk$"
    )
    batch_paths = {path for path in scoped if batch_pattern.search(f"/{path}")}
    completions = {
        path
        for path in scoped
        if f"/{path}".endswith(f"/{cache_identity}/complete.mpk")
    }
    checkpoints = {
        path for path in scoped if checkpoint_pattern.search(f"/{path}")
    }
    if (
        len(batch_paths) != expected_batch_count
        or len(completions) != 1
        or not checkpoints
    ):
        raise ValueError("remote cache completion is incomplete")
    return {
        "passed": True,
        "batch_objects": len(batch_paths),
        "completion_objects": len(completions),
        "content_addressed_checkpoints": len(checkpoints),
    }


@contextmanager
def independent_manifest_addresses(
    manifest_path: Path, count: int
) -> Iterator[tuple[Path, ...]]:
    """Create distinct manifest paths beside their shared verified batches."""

    payload = manifest_path.read_bytes()
    addresses: list[Path] = []
    try:
        for _index in range(count):
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".issue8-manifest-address-",
                suffix=".json",
                dir=manifest_path.parent,
                delete=False,
            ) as handle:
                handle.write(payload)
                addresses.append(Path(handle.name))
        yield tuple(addresses)
    finally:
        for address in addresses:
            address.unlink(missing_ok=True)


def _required_path(
    parser: argparse.ArgumentParser, value: Path | None, name: str
) -> Path:
    if value is None:
        parser.error(f"{name} is required")
    return value


def _peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


def _load_mapping(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{description} is unreadable") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{description} is malformed")
    return value


def _run_regression(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from run_quick_shard import (  # type: ignore[import-not-found]
        _candidate_rows,
        _qrels,
        _selected_queries,
    )

    from mast_retrieval.chunking import passage_manifest_hash
    from mast_retrieval.embedding import (
        load_validated_passages,
        read_embedding_manifest,
    )
    from mast_retrieval.models.hf_embedding import load_embedding_model
    from mast_retrieval.quick_screen import (
        rank_exact_manifests,
        summarize_rankings,
    )

    passages_path = _required_path(parser, args.passages, "--passages")
    current_manifest_path = _required_path(
        parser, args.embedding_manifest, "--embedding-manifest"
    )
    source_root = _required_path(parser, args.source_root, "--source-root")
    legacy_root = _required_path(parser, args.legacy_root, "--legacy-root")
    output_dir = _required_path(parser, args.output_dir, "--output-dir")
    embed_log_path = _required_path(parser, args.embed_log, "--embed-log")
    cache_list_path = _required_path(parser, args.cache_list, "--cache-list")
    if (
        args.cache_identity != EXPECTED_CACHE_IDENTITY
        or args.cache_uri.rstrip("/") != EXPECTED_CACHE_URI
    ):
        parser.error("canonical --cache-uri and --cache-identity are required")
    if args.passages_per_document != REGRESSION_PASSAGES_PER_DOCUMENT:
        parser.error("the retained regression requires two passages per document")
    if args.manifest_copies != 7:
        parser.error("the orchestration gate requires seven manifest addresses")
    if args.model != "qwen3_8b":
        parser.error("the retained regression requires the pinned qwen3_8b model")

    started = time.monotonic()
    passages = load_validated_passages(passages_path)
    current_manifest_sha256 = validate_pinned_file(
        current_manifest_path,
        EXPECTED_CURRENT_MANIFEST_SHA256,
        "canonical embedding manifest",
    )
    current_manifest = read_embedding_manifest(current_manifest_path)
    validate_canonical_manifest(current_manifest, current_manifest_sha256)
    legacy_result_path = legacy_root / "result.json"
    legacy_manifest_path = legacy_root / "embeddings" / "embedding-manifest.json"
    legacy_result_sha256 = validate_pinned_file(
        legacy_result_path, EXPECTED_LEGACY_RESULT_SHA256, "legacy result"
    )
    legacy_manifest_sha256 = validate_pinned_file(
        legacy_manifest_path,
        EXPECTED_LEGACY_MANIFEST_SHA256,
        "legacy embedding manifest",
    )
    legacy_result = _load_mapping(legacy_result_path, "legacy result")
    legacy_manifest = _load_mapping(legacy_manifest_path, "legacy manifest")
    baseline_metrics = legacy_result.get("metrics")
    if not isinstance(baseline_metrics, Mapping):
        raise ValueError("legacy regression metrics are malformed")
    validate_baseline_metrics(baseline_metrics)
    cache_proof = validate_cache_proof(
        embed_log_path,
        cache_list_path,
        cache_identity=args.cache_identity,
        expected_batch_count=len(current_manifest.batches),
    )
    actual_passage_hash = passage_manifest_hash(passages)
    document_count = len({passage.docid for passage in passages})
    identity_passed = (
        document_count == EXPECTED_DOCUMENTS
        and len(passages) == EXPECTED_PASSAGES
        and actual_passage_hash == EXPECTED_PASSAGE_HASH
        and legacy_manifest.get("passage_manifest_hash") == EXPECTED_PASSAGE_HASH
    )
    sample_indexes = deterministic_sample_indexes(
        EXPECTED_PASSAGES, args.vector_sample_count, SAMPLE_SEED
    )
    vector_comparison = compare_vector_samples(
        current_manifest_path,
        legacy_manifest_path,
        indexes=sample_indexes,
        minimum_cosine=MINIMUM_VECTOR_COSINE,
        maximum_absolute_delta=MAXIMUM_VECTOR_ABSOLUTE_DELTA,
    )

    languages = tuple(sorted(set(args.languages.split(","))))
    queries = _selected_queries(source_root, 30, languages)
    if len(queries) != 630:
        raise ValueError("regression query population must contain 630 rows")
    qids = frozenset(query.source_qid for query in queries)
    qrel_controls = validate_qrel_controls(
        source_root,
        expected_evidence_sha256=EXPECTED_EVIDENCE_QRELS_SHA256,
        expected_gold_sha256=EXPECTED_GOLD_QRELS_SHA256,
    )
    evidence = _qrels(source_root, qids, "evidence")
    gold = _qrels(source_root, qids, "gold")
    adapter = load_embedding_model(args.model, device="cuda")
    query_adapter_provenance = validate_query_adapter(adapter)
    query_vectors = np.asarray(
        adapter.embed_queries([query.text for query in queries]), dtype=np.float32
    )
    query_norms = np.linalg.norm(query_vectors, axis=1)
    if (
        query_vectors.shape != (len(queries), EXPECTED_DIMENSION)
        or not np.isfinite(query_vectors).all()
        or not np.allclose(query_norms, 1.0, rtol=0.0, atol=1e-4)
    ):
        raise ValueError("query embeddings failed shape or normalization checks")

    single_stats: dict[str, int | bool] = {}
    single_started = time.monotonic()
    single_rankings = rank_exact_manifests(
        query_vectors,
        ((current_manifest_path, passages),),
        top_documents=args.top_documents,
        passages_per_document=args.passages_per_document,
        device="cuda",
        query_batch_size=args.query_batch_size,
        normalized=True,
        stats=single_stats,
    )
    single_seconds = time.monotonic() - single_started
    seven_stats: dict[str, int | bool] = {}
    with independent_manifest_addresses(
        current_manifest_path, args.manifest_copies
    ) as manifest_addresses:
        seven_started = time.monotonic()
        seven_rankings = rank_exact_manifests(
            query_vectors,
            tuple((address, passages) for address in manifest_addresses),
            top_documents=args.top_documents,
            passages_per_document=args.passages_per_document,
            device="cuda",
            query_batch_size=args.query_batch_size,
            normalized=True,
            stats=seven_stats,
        )
    seven_seconds = time.monotonic() - seven_started
    current_metrics = summarize_rankings(
        queries,
        single_rankings,
        evidence_qrels=evidence,
        gold_qrels=gold,
    )
    current_candidates = _candidate_rows(queries, single_rankings)
    baseline_candidates = legacy_result.get("candidates")
    if not isinstance(baseline_candidates, list):
        raise ValueError("legacy regression controls are malformed")
    metric_comparison = compare_headline_metrics(
        current_metrics,
        baseline_metrics,
        tolerance=METRIC_TOLERANCE,
    )
    overlap_comparison = compare_top10_overlap(
        current_candidates,
        baseline_candidates,
        threshold=TOP10_OVERLAP_THRESHOLD,
    )
    deviation_investigation = investigate_top10_deviations(
        current_candidates,
        baseline_candidates,
        threshold=TOP10_OVERLAP_THRESHOLD,
        maximum_boundary_margin=MAXIMUM_TOP10_BOUNDARY_MARGIN,
    )
    candidate_contract = compare_candidate_contract(
        current_candidates,
        baseline_candidates,
        candidate_depth=100,
        maximum_passages=args.passages_per_document,
        minimum_passage_jaccard=MINIMUM_PASSAGE_JACCARD,
    )
    passage_by_id = {passage.passage_id: passage for passage in passages}
    mapping_passed = all(
        passage_by_id.get(scored.passage.passage_id) == scored.passage
        for ranking in single_rankings
        for document in ranking
        for scored in document.passages
    )
    query_batches = math.ceil(len(queries) / args.query_batch_size)
    seven_equal = seven_rankings == single_rankings
    expected_single_batch_reads = len(current_manifest.batches) * query_batches
    expected_seven_batch_reads = expected_single_batch_reads * args.manifest_copies
    maximum_batch_bytes = (
        current_manifest.batch_size * current_manifest.dimension * 4
    )
    streaming_verified = (
        single_stats.get("manifest_reads") == 1
        and single_stats.get("distinct_manifest_addresses") == 1
        and single_stats.get("batch_reads") == expected_single_batch_reads
        and seven_stats.get("manifest_reads") == args.manifest_copies
        and seven_stats.get("distinct_manifest_addresses") == args.manifest_copies
        and seven_stats.get("batch_reads") == expected_seven_batch_reads
        and int(seven_stats.get("maximum_vector_batch_rows", 0))
        <= current_manifest.batch_size
        and int(seven_stats.get("maximum_vector_batch_bytes", 0))
        <= maximum_batch_bytes
        and seven_stats.get("streaming") is True
        and seven_stats.get("concatenated_vector_matrix") is False
    )
    gate_a = {
        "passed": identity_passed
        and vector_comparison["passed"]
        and mapping_passed
        and cache_proof["passed"],
        "document_count": document_count,
        "passage_count": len(passages),
        "passage_manifest_sha256": actual_passage_hash,
        "mapping_verified": mapping_passed,
        "remote_cache_restored": cache_proof["passed"],
        "cache_proof": cache_proof,
        "cache_identity": args.cache_identity,
        "cache_uri": args.cache_uri,
        "vector_sample": vector_comparison,
    }
    gate_b = {
        "passed": metric_comparison["passed"]
        and overlap_comparison["mean_passed"]
        and (
            overlap_comparison["passed"]
            or deviation_investigation["passed"]
        )
        and candidate_contract["passed"],
        "metric_comparison": metric_comparison,
        "top10_overlap": overlap_comparison,
        "top10_deviation_investigation": deviation_investigation,
        "candidate_contract": candidate_contract,
        "query_rows": len(queries),
        "candidate_depth": 100,
        "ranked_documents": args.top_documents,
        "passages_per_document": args.passages_per_document,
        "candidate_contract_verified": candidate_contract["passed"],
        "query_adapter_provenance": query_adapter_provenance,
    }
    gate_c = {
        "passed": seven_equal and streaming_verified,
        "manifest_addresses": args.manifest_copies,
        "deduplicated_equal_to_single": seven_equal,
        "query_batches": query_batches,
        "single_manifest_batch_reads": single_stats["batch_reads"],
        "seven_manifest_batch_reads": seven_stats["batch_reads"],
        "distinct_manifest_addresses": seven_stats[
            "distinct_manifest_addresses"
        ],
        "manifest_file_reads": seven_stats["manifest_reads"],
        "maximum_vector_batch_rows": seven_stats["maximum_vector_batch_rows"],
        "maximum_vector_batch_bytes": seven_stats[
            "maximum_vector_batch_bytes"
        ],
        "single_seconds": single_seconds,
        "seven_seconds": seven_seconds,
        "peak_rss_bytes": _peak_rss_bytes(),
        "streaming": seven_stats["streaming"],
        "concatenated_vector_matrix": seven_stats[
            "concatenated_vector_matrix"
        ],
    }
    payload = {
        "schema": "mast-shard-0000-regression-v1",
        "scope": {
            "corpus_shard": "0000",
            "query_rows": len(queries),
            "languages": list(languages),
            "tokens": 2048,
            "overlap_tokens": 256,
        },
        "inputs": {
            "current_embedding_manifest_sha256": current_manifest_sha256,
            "legacy_embedding_manifest_sha256": legacy_manifest_sha256,
            "legacy_result_sha256": legacy_result_sha256,
            **qrel_controls,
        },
        "gate_a": gate_a,
        "gate_b": gate_b,
        "gate_c": gate_c,
        "passed": gate_a["passed"] and gate_b["passed"] and gate_c["passed"],
        "metrics": current_metrics,
        "candidates": current_candidates,
        "runtime": {
            "wall_seconds": time.monotonic() - started,
            "python": platform.python_version(),
            "gpu": str(getattr(adapter, "device", "cuda")),
        },
        "privacy": "No query or passage plaintext is serialized.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "result.json"
    result_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    result_sha256 = _sha256(result_path)
    (output_dir / "VERIFIED.sha256").write_text(
        f"{result_sha256}  result.json\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "cache_identity": args.cache_identity,
                "gate_a": gate_a["passed"],
                "gate_b": gate_b["passed"],
                "gate_c": gate_c["passed"],
                "passed": payload["passed"],
                "result_sha256": result_sha256,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if not payload["passed"]:
        raise RuntimeError("shard-0000 regression gate failed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--passages", type=Path)
    parser.add_argument("--embedding-manifest", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--legacy-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", default="qwen3_8b")
    parser.add_argument(
        "--languages",
        default="ar,bn,cy,de,es,fi,fr,gu,hi,kn,ml,or,pa,ru,sw,ta,te,th,ur,zh",
    )
    parser.add_argument("--top-documents", type=int, default=200)
    parser.add_argument(
        "--passages-per-document", type=int, default=REGRESSION_PASSAGES_PER_DOCUMENT
    )
    parser.add_argument("--query-batch-size", type=int, default=630)
    parser.add_argument("--manifest-copies", type=int, default=7)
    parser.add_argument("--vector-sample-count", type=int, default=50)
    parser.add_argument("--cache-identity", default="")
    parser.add_argument("--cache-uri", default="")
    parser.add_argument("--embed-log", type=Path)
    parser.add_argument("--cache-list", type=Path)
    args = parser.parse_args()
    if args.preflight:
        print(
            json.dumps(
                {
                    "cache_proof_required": True,
                    "headline_metric_tolerance": METRIC_TOLERANCE,
                    "maximum_top10_boundary_rank": MAXIMUM_TOP10_BOUNDARY_RANK,
                    "maximum_top10_boundary_margin": (
                        MAXIMUM_TOP10_BOUNDARY_MARGIN
                    ),
                    "minimum_passage_jaccard": MINIMUM_PASSAGE_JACCARD,
                    "passages_per_document": REGRESSION_PASSAGES_PER_DOCUMENT,
                    "sample_seed": SAMPLE_SEED,
                    "status": "ok",
                    "top10_overlap_threshold": TOP10_OVERLAP_THRESHOLD,
                },
                sort_keys=True,
            )
        )
        return
    _run_regression(args, parser)


if __name__ == "__main__":
    main()
