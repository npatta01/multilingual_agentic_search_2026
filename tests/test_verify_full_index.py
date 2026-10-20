from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import msgspec
import numpy as np

from mast_retrieval.chunking import passage_manifest_hash, write_passage_parquet
from mast_retrieval.embedding import embed_shards
from mast_retrieval.embedding_cache import EmbeddingCacheIdentity
from mast_retrieval.full_index import ShardIndexInput
from mast_retrieval.types import Passage


def _script() -> ModuleType:
    path = Path("scripts/verify_full_index.py")
    spec = importlib.util.spec_from_file_location("verify_full_index", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeEmbedding:
    dimension = 2
    max_input_tokens = 2048
    model_id = "fake/model"
    model_revision = "a" * 40
    tokenizer_revision = "b" * 40
    query_instruction = "retrieve"
    query_template = "Query:{text}"
    document_prefix = ""
    pooling = "last_token"
    normalize = True
    batch_size = 2
    device = "cpu"
    inference_dtype = "float16"

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        return vectors[: len(texts)]


def _private_input(root: Path) -> ShardIndexInput:
    passages = (
        Passage(
            passage_id="p0",
            docid="d0",
            ordinal=0,
            start_char=0,
            end_char=7,
            text="private",
            text_sha256=hashlib.sha256(b"private").hexdigest(),
        ),
        Passage(
            passage_id="p1",
            docid="d1",
            ordinal=0,
            start_char=0,
            end_char=6,
            text="secret",
            text_sha256=hashlib.sha256(b"secret").hexdigest(),
        ),
    )
    passage_path = root / "passages.parquet"
    write_passage_parquet(passage_path, passages)
    manifest = embed_shards(
        FakeEmbedding(),
        passages,
        root / "embeddings",
        batch_size=2,
        passage_manifest_hash=passage_manifest_hash(passages),
        inference_dtype="float16",
        model_batch_size=2,
    )
    source_sha256 = hashlib.sha256(b"source").hexdigest()
    identity = EmbeddingCacheIdentity(
        corpus_id="mast-benchmark/100k-corpus-2026",
        corpus_revision="c" * 40,
        shard="data/train-00000-of-00007.parquet",
        source_sha256=source_sha256,
        passage_manifest_hash=passage_manifest_hash(passages),
        chunker="semantic-text-splitter",
        chunker_version="0.32.0",
        chunk_tokens=2048,
        chunk_overlap=256,
        model_id="fake/model",
        model_revision="a" * 40,
        tokenizer_revision="b" * 40,
        query_instruction="retrieve",
        query_template="Query:{text}",
        document_prefix="",
        pooling="last_token",
        normalize=True,
        max_input_tokens=2048,
        inference_dtype="float16",
        output_dtype="float32",
        dimension=2,
        model_batch_size=2,
        artifact_batch_size=2,
    )
    return ShardIndexInput(
        shard="0000",
        source_sha256=source_sha256,
        passage_path=passage_path,
        embedding_manifest_path=manifest.path,
        cache_identity=identity,
        passage_uri="hf://buckets/private/project/passages/0000",
        embedding_cache_uri=(
            "hf://buckets/private/project/cache/" + identity.fingerprint()
        ),
    )


def test_searches_restored_batches_twice_without_serializing_private_data(
    tmp_path: Path,
) -> None:
    module = _script()
    result = module.verify_exact_search(
        np.asarray([[1.0, 0.0]], dtype=np.float32),
        (_private_input(tmp_path),),
        query_sha256=hashlib.sha256(b"query").hexdigest(),
        device="cpu",
        top_documents=2,
        passages_per_document=4,
    )

    payload = json.dumps(result, sort_keys=True)
    assert result["deterministic"] is True
    assert result["ranking_sha256"] == result["repeat_ranking_sha256"]
    assert result["passages_per_document"] == 4
    assert result["first_stats"]["streaming"] is True
    assert result["repeat_stats"] == result["first_stats"]
    assert "private" not in payload
    assert "secret" not in payload
    assert '"d0"' not in payload
    assert '"p0"' not in payload
    assert "vectors" not in payload
    assert "candidates" not in payload


def test_loads_typed_private_inputs_without_copying_paths_to_output(
    tmp_path: Path,
) -> None:
    module = _script()
    item = _private_input(tmp_path / "private")
    path = tmp_path / "inputs.json"
    path.write_text(
        json.dumps(
            {
                "shards": [
                    {
                        "shard": item.shard,
                        "source_sha256": item.source_sha256,
                        "passage_path": str(item.passage_path),
                        "embedding_manifest_path": str(
                            item.embedding_manifest_path
                        ),
                        "cache_identity": msgspec.to_builtins(
                            item.cache_identity
                        ),
                        "passage_uri": item.passage_uri,
                        "embedding_cache_uri": item.embedding_cache_uri,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    loaded = module.load_shard_inputs(path)

    assert loaded == (item,)


def test_preflight_freezes_clean_consumer_contract() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/verify_full_index.py", "--preflight"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "corpus_revision": "8c0eab1689410716fe699083b4ea5898e7cc3673",
        "dimension": 4096,
        "expected_documents": 100195,
        "expected_shards": 7,
        "model_id": "Qwen/Qwen3-Embedding-8B",
        "model_key": "qwen3_8b",
        "model_revision": "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
        "passages_per_document": 4,
        "query_count": 1,
        "status": "ok",
        "streaming_exact_search": True,
        "tokenizer_revision": "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
    }


def test_preflight_derives_indic_contract_from_registry() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/verify_full_index.py",
            "--preflight",
            "--model",
            "qwen_indic_v1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "corpus_revision": "8c0eab1689410716fe699083b4ea5898e7cc3673",
        "dimension": 4096,
        "expected_documents": 100195,
        "expected_shards": 7,
        "model_id": "LingoIITGN/qwen-indic-v1",
        "model_key": "qwen_indic_v1",
        "model_revision": "df0f8b2c7565e6a630f50ae4e50a480f2fe9004d",
        "passages_per_document": 4,
        "query_count": 1,
        "status": "ok",
        "streaming_exact_search": True,
        "tokenizer_revision": "df0f8b2c7565e6a630f50ae4e50a480f2fe9004d",
    }
