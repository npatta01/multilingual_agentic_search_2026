#!/usr/bin/env python3
"""Download only the pinned physical corpus shards needed by an Issue #6 node."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path

from huggingface_hub import hf_hub_download

from mast_retrieval.data import SourceFile, secure_artifact_root, validate_source_file

CORPUS_ID = "mast-benchmark/100k-corpus-2026"
CORPUS_REVISION = "8c0eab1689410716fe699083b4ea5898e7cc3673"
_COLUMNS = ("docid", "text", "url")
_SHARDS = {
    "0000": (
        "7c07f9e23b1ca548110fd831714cadc67d44db5223bace6e45fcaa795d3153d0",
        218_510_750,
        14_314,
    ),
    "0001": (
        "e92d8202e0f656a85b262153dbcd22ecf80ea2d0c96d9884f9c8e25480b869ab",
        271_758_203,
        14_314,
    ),
    "0002": (
        "0e4113a4503342527258d8f2c49877747435f3e65bfe1f7306b4f488c8d225fe",
        257_605_847,
        14_314,
    ),
    "0003": (
        "0ceea5e703332a2e3ce700f641273400d84583fad84b659d3248ed06d3a9fef3",
        239_125_125,
        14_314,
    ),
    "0004": (
        "15b62914ddc3de6946893c770f07d5d84d29646e833ca1447955668f2b57940c",
        259_072_824,
        14_313,
    ),
    "0005": (
        "a9a75708ad37c522e93a774e5a968a3129e12b0559971c8f950a5628e0201df0",
        257_706_279,
        14_313,
    ),
    "0006": (
        "290062b60c1a6ebba7d5469a37a431f0a2596e68788295284b1b2d35db07b62c",
        257_801_458,
        14_313,
    ),
}
_REVISIONS = {
    "mast_corpus": CORPUS_REVISION,
    "tevatron_corpus": "b27b02bc3e45511b8b82a13e6f90ce761df726f6",
    "multilingual_queries": "a03771f51db22a0385e1ee36ff2776f11092ec53",
    "indic_queries": "8136627a451329a860ecde6a67029136c4233f4f",
    "qrels": "046949032b0328319cc9a02663a759ec601d9402",
}


def _preflight() -> dict[str, object]:
    return {
        "status": "ok",
        "corpus_revision": CORPUS_REVISION,
        "shard_count": len(_SHARDS),
        "document_count": sum(row_count for _sha, _size, row_count in _SHARDS.values()),
    }


def materialize(shards: tuple[str, ...], artifact_root: Path) -> Path:
    if (
        not shards
        or len(set(shards)) != len(shards)
        or any(shard not in _SHARDS for shard in shards)
    ):
        raise ValueError("shards must be unique values from 0000 through 0006")
    root = secure_artifact_root(artifact_root) / "sources"
    local_dir = root / "mast_corpus"
    sources: list[SourceFile] = []
    for shard in shards:
        relative = f"data/train-{int(shard):05d}-of-00007.parquet"
        path = Path(
            hf_hub_download(
                repo_id=CORPUS_ID,
                filename=relative,
                repo_type="dataset",
                revision=CORPUS_REVISION,
                local_dir=local_dir,
            )
        )
        expected_sha, byte_count, row_count = _SHARDS[shard]
        sources.append(
            validate_source_file(
                SourceFile(
                    path=path,
                    revision=CORPUS_REVISION,
                    sha256=expected_sha,
                    byte_count=byte_count,
                    row_count=row_count,
                    columns=_COLUMNS,
                ),
                expected_revision=CORPUS_REVISION,
                require_metadata=True,
            )
        )
    payload = {
        "revisions": _REVISIONS,
        "files": {
            "mast_corpus": [
                {
                    "path": str(source.path),
                    "revision": source.revision,
                    "sha256": source.sha256,
                    "byte_count": source.byte_count,
                    "row_count": source.row_count,
                    "columns": list(source.columns),
                }
                for source in sources
            ]
        },
        "query_id_count": 0,
        "document_id_count": sum(source.row_count or 0 for source in sources),
        "validation": "validated",
    }
    target = root / "source-manifest.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--shard", action="append", default=[])
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/private"))
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(_preflight(), sort_keys=True))
        return
    path = materialize(tuple(args.shard), args.artifact_root)
    print(
        json.dumps(
            {"status": "ok", "manifest": str(path), "shards": args.shard},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
