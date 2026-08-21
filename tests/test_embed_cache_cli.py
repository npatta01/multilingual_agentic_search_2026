from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import numpy as np
from typer.testing import CliRunner

import mast_retrieval.cli as cli_module
from mast_retrieval.artifact_store import ArtifactValidationError
from mast_retrieval.chunking import write_passage_manifest, write_passage_parquet
from mast_retrieval.cli import app
from mast_retrieval.embedding import embed_shards, load_validated_passages
from mast_retrieval.models.base import ModelSpec
from mast_retrieval.types import Passage

T = TypeVar("T")


class MemoryStore:
    namespace = "cli-test-v1"

    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}

    def read(self, object_key: str) -> bytes | None:
        return self.values.get(object_key)

    def read_validated(
        self, object_key: str, decoder: Callable[[bytes], T]
    ) -> T | None:
        payload = self.read(object_key)
        if payload is None:
            return None
        try:
            return decoder(payload)
        except ArtifactValidationError:
            return None

    def write(self, object_key: str, payload: bytes) -> bool:
        self.values[object_key] = payload
        return True

    def evict_local(self, object_key: str) -> None:
        del object_key


class FakeQwen:
    model_id = "Qwen/Qwen3-Embedding-8B"
    model_revision = "a" * 40
    tokenizer_revision = "a" * 40
    query_instruction = "retrieve"
    query_template = "Query: {text}"
    document_prefix = ""
    pooling = "last_token"
    normalize = True
    max_input_tokens = 2048
    dimension = 2
    batch_size = 2
    device = "cpu"

    def __init__(self) -> None:
        self.calls = 0

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return np.asarray([[1.0, float(i)] for i, _ in enumerate(texts)])


def write_fixture(tmp_path: Path) -> tuple[Path, Path]:
    private_root = tmp_path / "private"
    config = tmp_path / "pilot.toml"
    config.write_text(
        "\n".join(
            (
                'stage = "shard_screen"',
                "allow_holdout = false",
                f'artifact_root = "{private_root}"',
                'split_seed = "seed"',
                "retrieved_unique_docs = 200",
                "rerank_unique_docs = 100",
                "passages_per_document = 2",
                "chunks = [[512, 64], [1024, 128], [2048, 256], [4096, 512]]",
                "",
                "[source_revisions]",
                f'mast_corpus = "{"c" * 40}"',
                f'tevatron_corpus = "{"d" * 40}"',
                f'multilingual_queries = "{"e" * 40}"',
                f'indic_queries = "{"f" * 40}"',
                f'qrels = "{"0" * 40}"',
            )
        )
        + "\n"
    )
    source_path = private_root / "sources" / "train-00000-of-00007.parquet"
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(b"source fixture")
    (private_root / "sources" / "source-manifest.json").write_text(
        json.dumps(
            {
                "validation": "validated",
                "revisions": {
                    "mast_corpus": "c" * 40,
                    "tevatron_corpus": "d" * 40,
                    "multilingual_queries": "e" * 40,
                    "indic_queries": "f" * 40,
                    "qrels": "0" * 40,
                },
                "files": {
                    "mast_corpus": [
                        {
                            "path": str(source_path),
                            "revision": "c" * 40,
                            "sha256": hashlib.sha256(b"source fixture").hexdigest(),
                            "byte_count": len(b"source fixture"),
                            "row_count": 1,
                            "columns": ["docid", "text", "url"],
                        }
                    ]
                },
            }
        )
    )
    text = "private passage"
    passages = (
        Passage(
            passage_id="p0",
            docid="d0",
            ordinal=0,
            start_char=0,
            end_char=len(text),
            text=text,
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        ),
    )
    passage_root = private_root / "passages" / "shard-0000"
    write_passage_parquet(passage_root / "tokens-2048.parquet", passages)
    write_passage_manifest(passage_root / "tokens-2048.manifest.json", passages)
    return config, private_root


def test_embed_command_restores_cache_before_loading_model(
    tmp_path: Path, monkeypatch
) -> None:
    config, private_root = write_fixture(tmp_path)
    store = MemoryStore()
    spec = ModelSpec(
        name="qwen3_8b",
        model_id=FakeQwen.model_id,
        revision=FakeQwen.model_revision,
        tokenizer_revision=FakeQwen.tokenizer_revision,
        query_instruction=FakeQwen.query_instruction,
        query_template=FakeQwen.query_template,
        pooling=FakeQwen.pooling,
        normalize=True,
        max_input_tokens=FakeQwen.max_input_tokens,
        dimension=FakeQwen.dimension,
        inference_dtype="model-default",
        batch_size=FakeQwen.batch_size,
    )
    model = FakeQwen()
    loaded_devices: list[str] = []

    def load_model(_name: str, *, device: str) -> FakeQwen:
        loaded_devices.append(device)
        return model

    monkeypatch.setattr(cli_module.ArtifactStore, "from_env", lambda: store)
    monkeypatch.setattr(cli_module, "load_model_registry", lambda: {"qwen3_8b": spec})
    monkeypatch.setattr(cli_module, "load_embedding_model", load_model)
    arguments = [
        "embed",
        "--config",
        str(config),
        "--model",
        "qwen3_8b",
        "--tokens",
        "2048",
        "--shard",
        "0000",
        "--batch-size",
        "2",
        "--device",
        "cuda",
    ]

    first = CliRunner().invoke(app, arguments)
    assert first.exit_code == 0, first.stdout
    assert model.calls == 1
    assert loaded_devices == ["cuda"]
    assert "published=true" in first.stdout
    identity_value = first.stdout.split("identity=", 1)[1].split()[0]
    assert len(identity_value) == 64
    assert set(identity_value) <= set("0123456789abcdef")
    output = private_root / "embeddings" / "qwen3_8b" / "shard-0000" / "tokens-2048"
    shutil.rmtree(output)

    monkeypatch.setattr(
        cli_module,
        "load_embedding_model",
        lambda _name: (_ for _ in ()).throw(
            AssertionError("cache hit must precede model loading")
        ),
    )
    second = CliRunner().invoke(app, arguments)

    assert second.exit_code == 0, second.stdout
    assert "cache=hit" in second.stdout
    assert (output / "embedding-manifest.json").is_file()


def test_embed_command_validates_passage_parquet_before_cache_hit(
    tmp_path: Path, monkeypatch
) -> None:
    config, private_root = write_fixture(tmp_path)
    store = MemoryStore()
    spec = ModelSpec(
        name="qwen3_8b",
        model_id=FakeQwen.model_id,
        revision=FakeQwen.model_revision,
        tokenizer_revision=FakeQwen.tokenizer_revision,
        query_instruction=FakeQwen.query_instruction,
        query_template=FakeQwen.query_template,
        pooling=FakeQwen.pooling,
        normalize=True,
        max_input_tokens=FakeQwen.max_input_tokens,
        dimension=FakeQwen.dimension,
        inference_dtype="model-default",
        batch_size=FakeQwen.batch_size,
    )
    model = FakeQwen()
    monkeypatch.setattr(cli_module.ArtifactStore, "from_env", lambda: store)
    monkeypatch.setattr(cli_module, "load_model_registry", lambda: {"qwen3_8b": spec})
    monkeypatch.setattr(
        cli_module, "load_embedding_model", lambda _name, **_kwargs: model
    )
    arguments = [
        "embed",
        "--config",
        str(config),
        "--model",
        "qwen3_8b",
        "--tokens",
        "2048",
        "--shard",
        "0000",
        "--batch-size",
        "2",
    ]
    first = CliRunner().invoke(app, arguments)
    assert first.exit_code == 0, first.stdout
    shutil.rmtree(
        private_root / "embeddings" / "qwen3_8b" / "shard-0000" / "tokens-2048"
    )
    changed_text = "changed private passage"
    write_passage_parquet(
        private_root / "passages" / "shard-0000" / "tokens-2048.parquet",
        (
            Passage(
                passage_id="p0",
                docid="d0",
                ordinal=0,
                start_char=0,
                end_char=len(changed_text),
                text=changed_text,
                text_sha256=hashlib.sha256(changed_text.encode()).hexdigest(),
            ),
        ),
    )
    monkeypatch.setattr(
        cli_module,
        "load_embedding_model",
        lambda _name: (_ for _ in ()).throw(
            AssertionError("invalid passages must be rejected before model loading")
        ),
    )

    second = CliRunner().invoke(app, arguments)

    assert second.exit_code != 0
    assert isinstance(second.exception, ValueError)
    assert "passage manifest hash mismatch" in str(second.exception)


def test_embed_command_preserves_documented_model_alias(
    tmp_path: Path, monkeypatch
) -> None:
    config, _private_root = write_fixture(tmp_path)
    store = MemoryStore()
    spec = ModelSpec(
        name="qwen3_8b",
        model_id=FakeQwen.model_id,
        revision=FakeQwen.model_revision,
        tokenizer_revision=FakeQwen.tokenizer_revision,
        query_instruction=FakeQwen.query_instruction,
        query_template=FakeQwen.query_template,
        pooling=FakeQwen.pooling,
        normalize=True,
        max_input_tokens=FakeQwen.max_input_tokens,
        dimension=FakeQwen.dimension,
        inference_dtype="model-default",
        batch_size=FakeQwen.batch_size,
    )
    model = FakeQwen()
    monkeypatch.setattr(cli_module.ArtifactStore, "from_env", lambda: store)
    monkeypatch.setattr(cli_module, "load_model_registry", lambda: {"qwen3_8b": spec})
    monkeypatch.setattr(
        cli_module, "load_embedding_model", lambda _name, **_kwargs: model
    )

    result = CliRunner().invoke(
        app,
        [
            "embed",
            "--config",
            str(config),
            "--model",
            "qwen3-embedding-8b",
            "--tokens",
            "2048",
            "--shard",
            "0000",
            "--batch-size",
            "2",
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert model.calls == 1


def test_embed_command_adopts_complete_pre_cache_output_without_model_call(
    tmp_path: Path, monkeypatch
) -> None:
    config, private_root = write_fixture(tmp_path)
    passage_path = (
        private_root / "passages" / "shard-0000" / "tokens-2048.parquet"
    )
    output = private_root / "embeddings" / "qwen3_8b" / "shard-0000" / "tokens-2048"
    embed_shards(
        FakeQwen(),
        load_validated_passages(passage_path),
        output,
        batch_size=2,
    )
    store = MemoryStore()
    spec = ModelSpec(
        name="qwen3_8b",
        model_id=FakeQwen.model_id,
        revision=FakeQwen.model_revision,
        tokenizer_revision=FakeQwen.tokenizer_revision,
        query_instruction=FakeQwen.query_instruction,
        query_template=FakeQwen.query_template,
        pooling=FakeQwen.pooling,
        normalize=True,
        max_input_tokens=FakeQwen.max_input_tokens,
        dimension=FakeQwen.dimension,
        inference_dtype="model-default",
        batch_size=FakeQwen.batch_size,
    )
    monkeypatch.setattr(cli_module.ArtifactStore, "from_env", lambda: store)
    monkeypatch.setattr(cli_module, "load_model_registry", lambda: {"qwen3_8b": spec})
    monkeypatch.setattr(
        cli_module,
        "load_embedding_model",
        lambda _name: (_ for _ in ()).throw(
            AssertionError("complete local output must not load the model")
        ),
    )

    result = CliRunner().invoke(
        app,
        [
            "embed",
            "--config",
            str(config),
            "--model",
            "qwen3_8b",
            "--tokens",
            "2048",
            "--shard",
            "0000",
            "--batch-size",
            "2",
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert "cache=local" in result.stdout
    assert any(key.endswith("/complete.mpk") for key in store.values)


def test_embed_command_rejects_legacy_local_manifest_before_model_load(
    tmp_path: Path, monkeypatch
) -> None:
    config, private_root = write_fixture(tmp_path)
    passage_path = (
        private_root / "passages" / "shard-0000" / "tokens-2048.parquet"
    )
    output = private_root / "embeddings" / "qwen3_8b" / "shard-0000" / "tokens-2048"
    manifest = embed_shards(
        FakeQwen(),
        load_validated_passages(passage_path),
        output,
        batch_size=2,
    )
    payload = json.loads(manifest.path.read_text())
    payload["schema"] = "mast-embedding-manifest-v1"
    payload.pop("inference_dtype")
    payload.pop("model_batch_size")
    manifest.path.write_text(json.dumps(payload))
    store = MemoryStore()
    spec = ModelSpec(
        name="qwen3_8b",
        model_id=FakeQwen.model_id,
        revision=FakeQwen.model_revision,
        tokenizer_revision=FakeQwen.tokenizer_revision,
        query_instruction=FakeQwen.query_instruction,
        query_template=FakeQwen.query_template,
        pooling=FakeQwen.pooling,
        normalize=True,
        max_input_tokens=FakeQwen.max_input_tokens,
        dimension=FakeQwen.dimension,
        inference_dtype="model-default",
        batch_size=FakeQwen.batch_size,
    )
    monkeypatch.setattr(cli_module.ArtifactStore, "from_env", lambda: store)
    monkeypatch.setattr(cli_module, "load_model_registry", lambda: {"qwen3_8b": spec})
    monkeypatch.setattr(
        cli_module,
        "load_embedding_model",
        lambda _name: (_ for _ in ()).throw(
            AssertionError("legacy output must be rejected before model loading")
        ),
    )

    result = CliRunner().invoke(
        app,
        [
            "embed",
            "--config",
            str(config),
            "--model",
            "qwen3_8b",
            "--tokens",
            "2048",
            "--shard",
            "0000",
            "--batch-size",
            "2",
        ],
    )

    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "provenance validation" in str(result.exception)
