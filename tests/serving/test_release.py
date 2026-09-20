from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from mast_retrieval.chunking import passage_manifest_hash, write_passage_parquet
from mast_retrieval.embedding import embed_shards
from mast_retrieval.embedding_cache import EmbeddingCacheIdentity
from mast_retrieval.full_index import ShardIndexInput
from mast_retrieval.serving.config import load_serving_config
from mast_retrieval.serving.release import (
    build_serving_release,
    load_serving_release,
)
from mast_retrieval.types import Document, Passage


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
        values = np.asarray(
            [
                [float(len(text) + 1), float(index + 1)]
                for index, text in enumerate(texts)
            ],
            dtype=np.float32,
        )
        return values / np.linalg.norm(values, axis=1, keepdims=True)


def _passage(
    pid: str, document: Document, ordinal: int, start: int, end: int
) -> Passage:
    text = document.text[start:end]
    return Passage(
        passage_id=pid,
        docid=document.docid,
        ordinal=ordinal,
        start_char=start,
        end_char=end,
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


def _fixture(
    root: Path,
) -> tuple[
    tuple[Document, ...],
    tuple[ShardIndexInput, ...],
    dict[str, int],
]:
    documents = (
        Document("doc-1", "alpha beta", "https://example.test/1"),
        Document("doc-unicode", "naïve 東京", "https://example.test/u"),
        Document("doc-3", "gamma delta epsilon", "https://example.test/3"),
    )
    shard_passages = {
        "0000": (
            _passage("p-1", documents[0], 0, 0, len(documents[0].text)),
            _passage("p-u", documents[1], 0, 0, len(documents[1].text)),
        ),
        "0001": (
            _passage("p-3a", documents[2], 0, 0, 5),
            _passage("p-3b", documents[2], 1, 6, len(documents[2].text)),
        ),
    }
    inputs: list[ShardIndexInput] = []
    for shard, passages in shard_passages.items():
        shard_root = root / shard
        passage_path = shard_root / "passages.parquet"
        write_passage_parquet(passage_path, passages)
        manifest = embed_shards(
            FakeEmbedding(),
            passages,
            shard_root / "embeddings",
            batch_size=2,
            passage_manifest_hash=passage_manifest_hash(passages),
            inference_dtype="float16",
            model_batch_size=2,
        )
        source_sha = hashlib.sha256(f"source-{shard}".encode()).hexdigest()
        identity = EmbeddingCacheIdentity(
            corpus_id="browsecomp-plus",
            corpus_revision="c" * 40,
            shard=f"data/train-{int(shard):05d}-of-00007.parquet",
            source_sha256=source_sha,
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
        inputs.append(
            ShardIndexInput(
                shard=shard,
                source_sha256=source_sha,
                passage_path=passage_path,
                embedding_manifest_path=manifest.path,
                cache_identity=identity,
                passage_uri=f"hf://buckets/private/passages/{shard}",
                embedding_cache_uri=(
                    "hf://buckets/private/cache/" + identity.fingerprint()
                ),
            )
        )
    return documents, tuple(inputs), {"0000": 2, "0001": 1}


def _config(root: Path, release_dir: Path):
    registry = root / "models.toml"
    registry.write_text(
        f'''\
[embeddings.fake]
model_id = "fake/model"
revision = "{'a' * 40}"
tokenizer_revision = "{'b' * 40}"
query_instruction = "retrieve"
query_template = "Query:{{text}}"
document_prefix = ""
pooling = "last_token"
normalize = true
max_input_tokens = 2048
dimension = 2
inference_dtype = "float16"
batch_size = 2

[rerankers.fake]
model_id = "fake/reranker"
revision = "{'d' * 40}"
tokenizer_revision = "{'e' * 40}"
max_input_tokens = 8192
''',
        encoding="utf-8",
    )
    config_path = root / "serving.toml"
    config_path.write_text(
        f'''\
schema = "mast-serving-v1"
corpus_id = "browsecomp-plus"
corpus_revision = "{'c' * 40}"
release_dir = "{release_dir}"
model_registry = "{registry}"
embedding_model = "fake"
reranker_model = "fake"
embedding_device = "cpu"
reranker_device = "cpu"

[retrievers.semantic_primary]
kind = "semantic"

[retrievers.lexical_primary]
kind = "lexical"
k1 = 1.5
b = 0.75

[profiles.interactive]
candidate_documents = {{ semantic_primary = 2, lexical_primary = 2 }}
passages_per_candidate_document = 2
candidate_passages_for_ranking = 4
result_documents = 2
result_passages_per_document = 1
fusion = "rrf"

[limits]
max_query_bytes = 4096
max_request_bytes = 16384
max_candidate_documents_per_retriever = 8
max_passages_per_candidate_document = 4
max_candidate_passages_for_ranking = 16
max_result_documents = 8
max_result_passages_per_document = 2
max_response_bytes = 1048576
default_read_tokens = 4096
max_read_tokens = 8192
max_reranker_tokens = 32768
admission_timeout_ms = 100
search_deadline_ms = 120000
read_deadline_ms = 10000

[deployment]
workers_min = 0
workers_max = 8
max_http_concurrency = 2
gpu_execution_slots = 1
scaler = "request_count"
scaler_target = 1
idle_timeout_seconds = 600
flashboot = true
''',
        encoding="utf-8",
    )
    return load_serving_config(config_path)


def _build(root: Path):
    documents, inputs, expected = _fixture(root / "inputs")
    release_root = root / "release"
    manifest = build_serving_release(
        config=_config(root, release_root),
        index_inputs=inputs,
        documents=documents,
        output_dir=release_root,
        expected_documents_by_shard=expected,
    )
    return documents, release_root, manifest


def test_builds_and_loads_immutable_serving_release(tmp_path: Path) -> None:
    documents, release_root, manifest = _build(tmp_path)

    loaded = load_serving_release(release_root)

    assert manifest == loaded.manifest
    assert loaded.manifest.total_documents == 3
    assert loaded.manifest.total_passages == 4
    assert loaded.vectors.shape == (4, 2)
    assert loaded.documents["doc-unicode"].text == "naïve 東京"
    assert loaded.passages[0].text == documents[0].text[
        loaded.passages[0].start_char : loaded.passages[0].end_char
    ]
    assert (release_root / "semantic-primary" / "vectors.npy").is_file()
    assert (release_root / "lexical-primary" / "mast-bm25.json").is_file()


def test_load_rejects_changed_release_file(tmp_path: Path) -> None:
    _documents, release_root, _manifest = _build(tmp_path)
    vector_path = release_root / "semantic-primary" / "vectors.npy"
    payload = bytearray(vector_path.read_bytes())
    payload[-1] ^= 1
    vector_path.write_bytes(payload)

    with pytest.raises(ValueError, match="checksum"):
        load_serving_release(release_root)


def test_fast_load_trusts_build_time_checksums(tmp_path: Path) -> None:
    _documents, release_root, manifest = _build(tmp_path)
    vector_path = release_root / "semantic-primary" / "vectors.npy"
    payload = bytearray(vector_path.read_bytes())
    payload[-1] ^= 1
    vector_path.write_bytes(payload)

    loaded = load_serving_release(release_root, verify_integrity=False)

    assert loaded.manifest.release_sha256 == manifest.release_sha256
    assert loaded.vectors.shape == (4, 2)


def test_load_rejects_missing_bm25_file(tmp_path: Path) -> None:
    _documents, release_root, _manifest = _build(tmp_path)
    next((release_root / "lexical-primary").glob("*.npy")).unlink()

    with pytest.raises(ValueError, match="missing"):
        load_serving_release(release_root)


def test_builder_rejects_duplicate_documents_without_promotion(tmp_path: Path) -> None:
    documents, inputs, expected = _fixture(tmp_path / "inputs")
    release_root = tmp_path / "release"

    with pytest.raises(ValueError, match="duplicate document"):
        build_serving_release(
            config=_config(tmp_path, release_root),
            index_inputs=inputs,
            documents=(*documents, documents[0]),
            output_dir=release_root,
            expected_documents_by_shard=expected,
        )

    assert not (release_root / "release-manifest.json").exists()


def test_builder_rejects_existing_output_directory(tmp_path: Path) -> None:
    documents, inputs, expected = _fixture(tmp_path / "inputs")
    release_root = tmp_path / "release"
    release_root.mkdir()

    with pytest.raises(FileExistsError):
        build_serving_release(
            config=_config(tmp_path, release_root),
            index_inputs=inputs,
            documents=documents,
            output_dir=release_root,
            expected_documents_by_shard=expected,
        )


def test_builder_rejects_embedding_registry_that_changed_pooling(
    tmp_path: Path,
) -> None:
    documents, inputs, expected = _fixture(tmp_path / "inputs")
    release_root = tmp_path / "release"
    config = _config(tmp_path, release_root)
    registry = Path(config.model_registry)
    registry.write_text(
        registry.read_text(encoding="utf-8").replace(
            'pooling = "last_token"', 'pooling = "mean"'
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="embedding.*identity"):
        build_serving_release(
            config=config,
            index_inputs=inputs,
            documents=documents,
            output_dir=release_root,
            expected_documents_by_shard=expected,
        )
