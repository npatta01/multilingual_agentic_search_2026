from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import mast_retrieval.serving.app as app_module
from mast_retrieval.serving.app import create_app, load_service_from_env
from mast_retrieval.serving.contracts import (
    ReadResponse,
    SearchRequest,
    SearchResponse,
)
from mast_retrieval.serving.service import ServiceError


def _config(
    *,
    admission_timeout_ms: int = 50,
    search_deadline_ms: int = 5_000,
    read_deadline_ms: int = 5_000,
    max_request_bytes: int = 16_384,
):
    return SimpleNamespace(
        deployment=SimpleNamespace(
            max_http_concurrency=2,
            gpu_execution_slots=1,
        ),
        limits=SimpleNamespace(
            admission_timeout_ms=admission_timeout_ms,
            search_deadline_ms=search_deadline_ms,
            read_deadline_ms=read_deadline_ms,
            max_request_bytes=max_request_bytes,
        ),
    )


class FakeService:
    def __init__(self, *, config=None) -> None:  # type: ignore[no-untyped-def]
        self.config = config or _config()
        self.release = SimpleNamespace(
            manifest=SimpleNamespace(
                release_sha256="sha256:" + "a" * 64,
            )
        )
        self.closed = False
        self.search_started = 0
        self.search_lock = threading.Lock()
        self.block_search: threading.Event | None = None
        self.search_error = False

    def search(self, request: SearchRequest) -> SearchResponse:
        with self.search_lock:
            self.search_started += 1
        if self.block_search is not None:
            self.block_search.wait(timeout=5)
        if self.search_error:
            raise ServiceError(409, "TEST_ERROR", "safe failure")
        return SearchResponse(
            request_id="service-request",
            corpus_release=self.release.manifest.release_sha256,
            profile=request.profile,
            config_fingerprint="b" * 64,
            effective_options={},
            underfilled=False,
            results=(),
            timings_ms={"total": 1.0},
        )

    def read(self, _request) -> ReadResponse:  # type: ignore[no-untyped-def]
        return ReadResponse(
            corpus_release=self.release.manifest.release_sha256,
            document_id="doc",
            document_hash="sha256:" + "c" * 64,
            content="content",
            start_char=0,
            end_char=7,
            next_cursor=None,
        )

    def close(self) -> None:
        self.closed = True


def _wait_ready(client: TestClient) -> None:
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if client.get("/ping").status_code == 200:
            return
        time.sleep(0.01)
    raise AssertionError("worker did not become ready")


def test_health_transitions_without_blocking_event_loop() -> None:
    release_loader = threading.Event()
    service = FakeService()

    def loader() -> FakeService:
        release_loader.wait(timeout=5)
        return service

    with TestClient(create_app(loader=loader)) as client:
        assert client.get("/live").status_code == 200
        assert client.get("/ping").status_code == 204
        assert client.get("/ready").status_code == 503
        release_loader.set()
        _wait_ready(client)
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["corpus_release"] == "sha256:" + "a" * 64

    assert service.closed is True


def test_loader_failure_is_sanitized_logged_and_unhealthy(caplog) -> None:  # type: ignore[no-untyped-def]
    def loader() -> FakeService:
        raise RuntimeError("private loader secret")

    with TestClient(create_app(loader=loader)) as client:
        deadline = time.monotonic() + 2
        while client.get("/ping").status_code == 204 and time.monotonic() < deadline:
            time.sleep(0.01)
        ping = client.get("/ping")
        ready = client.get("/ready")

    assert ping.status_code == 503
    assert ready.status_code == 503
    assert "private loader secret" not in ready.text
    assert "private loader secret" not in caplog.text
    assert '"event": "worker_initialization_failed"' in caplog.text
    assert '"failure_type": "RuntimeError"' in caplog.text
    assert '"failure_location": "test_app.py:loader"' in caplog.text


def test_routes_validate_and_map_errors_with_request_ids() -> None:
    service = FakeService()
    with TestClient(create_app(loader=lambda: service)) as client:
        _wait_ready(client)
        search = client.post("/search", json={"query": "hello"})
        invalid = client.post(
            "/search", json={"query": "hello", "unknown": True}
        )
        service.search_error = True
        mapped = client.post("/search", json={"query": "hello"})
        read = client.post(
            "/read",
            json={
                "corpus_release": "sha256:" + "a" * 64,
                "document_id": "doc",
                "document_hash": "sha256:" + "c" * 64,
            },
        )

    assert search.status_code == 200
    assert search.json()["request_id"] == search.headers["x-request-id"]
    assert invalid.status_code == 400
    assert invalid.json()["error"]["code"] == "INVALID_REQUEST"
    assert invalid.json()["error"]["request_id"] == invalid.headers["x-request-id"]
    assert mapped.status_code == 409
    assert mapped.json()["error"]["code"] == "TEST_ERROR"
    assert read.status_code == 200
    assert read.headers["x-request-id"]


def test_search_before_ready_is_503() -> None:
    release_loader = threading.Event()

    def loader() -> FakeService:
        release_loader.wait(timeout=5)
        return FakeService()

    with TestClient(create_app(loader=loader)) as client:
        response = client.post("/search", json={"query": "hello"})
        release_loader.set()

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "NOT_READY"


def test_deadline_returns_504_while_health_remains_responsive() -> None:
    service = FakeService(
        config=_config(search_deadline_ms=20, read_deadline_ms=20)
    )
    service.block_search = threading.Event()
    with TestClient(create_app(loader=lambda: service)) as client:
        _wait_ready(client)
        response = client.post("/search", json={"query": "slow"})
        live = client.get("/live")
        service.block_search.set()

    assert response.status_code == 504
    assert response.json()["error"] == {
        "code": "DEADLINE_EXCEEDED",
        "message": "internal request deadline exceeded",
        "retryable": True,
        "request_id": response.headers["x-request-id"],
    }
    assert live.status_code == 200


def test_deadline_includes_time_waiting_for_gpu_gate() -> None:
    service = FakeService(config=_config(search_deadline_ms=40))
    service.block_search = threading.Event()
    with TestClient(create_app(loader=lambda: service)) as client:
        _wait_ready(client)
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(client.post, "/search", json={"query": "one"})
            deadline = time.monotonic() + 2
            while service.search_started < 1 and time.monotonic() < deadline:
                time.sleep(0.005)
            time.sleep(0.06)
            second = executor.submit(client.post, "/search", json={"query": "two"})
            time.sleep(0.08)
            completed_before_gate_release = second.done()
            service.block_search.set()
            first_response = first.result(timeout=2)
            second_response = second.result(timeout=2)

    assert completed_before_gate_release is True
    assert first_response.status_code == 504
    assert second_response.status_code == 504


def test_oversized_body_is_413_before_service_invocation() -> None:
    service = FakeService(config=_config(max_request_bytes=64))
    with TestClient(create_app(loader=lambda: service)) as client:
        _wait_ready(client)
        response = client.post("/search", json={"query": "x" * 1_000})

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "REQUEST_TOO_LARGE"
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]
    assert service.search_started == 0


def test_large_read_response_is_gzip_encoded() -> None:
    service = FakeService()

    def large_read(_request):  # type: ignore[no-untyped-def]
        return ReadResponse(
            corpus_release=service.release.manifest.release_sha256,
            document_id="doc",
            document_hash="sha256:" + "c" * 64,
            content="repeated document text " * 500,
            start_char=0,
            end_char=len("repeated document text " * 500),
            next_cursor=None,
        )

    service.read = large_read  # type: ignore[method-assign]
    with TestClient(create_app(loader=lambda: service)) as client:
        _wait_ready(client)
        response = client.post(
            "/read",
            headers={"Accept-Encoding": "gzip"},
            json={
                "corpus_release": "sha256:" + "a" * 64,
                "document_id": "doc",
                "document_hash": "sha256:" + "c" * 64,
                "mode": "full",
            },
        )

    assert response.status_code == 200
    assert response.headers["content-encoding"] == "gzip"
    assert response.json()["content"].startswith("repeated document text")


def test_oversized_chunked_body_is_413_before_service_invocation() -> None:
    service = FakeService(config=_config(max_request_bytes=64))
    payload = iter((b'{"query":"', b"x" * 1_000, b'"}'))
    with TestClient(create_app(loader=lambda: service)) as client:
        _wait_ready(client)
        response = client.post(
            "/search",
            content=payload,
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "REQUEST_TOO_LARGE"
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]
    assert service.search_started == 0


def test_search_admission_rejects_third_request_but_read_and_health_work() -> None:
    service = FakeService(config=_config(admission_timeout_ms=30))
    service.block_search = threading.Event()
    with TestClient(create_app(loader=lambda: service)) as client:
        _wait_ready(client)
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(client.post, "/search", json={"query": "one"})
            deadline = time.monotonic() + 2
            while service.search_started < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            second = executor.submit(client.post, "/search", json={"query": "two"})
            time.sleep(0.03)
            third = client.post("/search", json={"query": "three"})
            live = client.get("/live")
            read = client.post(
                "/read",
                json={
                    "corpus_release": "sha256:" + "a" * 64,
                    "document_id": "doc",
                    "document_hash": "sha256:" + "c" * 64,
                },
            )
            service.block_search.set()
            assert first.result(timeout=2).status_code == 200
            assert second.result(timeout=2).status_code == 200

    assert third.status_code == 429
    assert third.headers["retry-after"]
    assert live.status_code == 200
    assert read.status_code == 200


def test_environment_loader_requires_all_runtime_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "MAST_SERVING_CONFIG",
        "MAST_SERVING_RELEASE_DIR",
        "MAST_CURSOR_SECRET",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(RuntimeError, match="MAST_SERVING_CONFIG"):
        load_service_from_env()


def test_release_path_must_match_configured_release() -> None:
    config = SimpleNamespace(
        release_dir="/expected-release",
        corpus_id="corpus",
        corpus_revision="b" * 40,
        retrievers={},
    )
    release = SimpleNamespace(
        manifest=SimpleNamespace(
            corpus_id="corpus",
            corpus_revision="b" * 40,
        )
    )

    with pytest.raises(RuntimeError, match="release path"):
        app_module._validate_release_config(  # noqa: SLF001
            config, release, Path("/different-release")
        )


def test_release_rejects_changed_embedding_configuration(tmp_path: Path) -> None:
    registry = tmp_path / "models.toml"
    registry.write_text(
        f'''\
[embeddings.embed]
model_id = "embed/id"
revision = "{'c' * 40}"
tokenizer_revision = "{'d' * 40}"
query_instruction = "retrieve"
query_template = "Query:{{text}}"
document_prefix = ""
pooling = "last_token"
normalize = true
max_input_tokens = 2048
dimension = 2
inference_dtype = "float16"
batch_size = 2

[rerankers.rerank]
model_id = "rerank/id"
revision = "{'e' * 40}"
tokenizer_revision = "{'e' * 40}"
max_input_tokens = 8192
''',
        encoding="utf-8",
    )
    release_path = tmp_path / "release"
    config = SimpleNamespace(
        release_dir=release_path,
        corpus_id="corpus",
        corpus_revision="b" * 40,
        model_registry=registry,
        embedding_model="embed",
        reranker_model="rerank",
        retrievers={
            "lexical": SimpleNamespace(
                kind="lexical", fingerprint=lambda: "f" * 64
            )
        },
    )
    release = SimpleNamespace(
        manifest=SimpleNamespace(
            corpus_id="corpus",
            corpus_revision="b" * 40,
            lexical_config_sha256="f" * 64,
            embedding_artifact_batch_size=2,
            embedding_config_sha256="0" * 64,
            reranker_config_sha256="1" * 64,
        )
    )

    with pytest.raises(RuntimeError, match="model identity"):
        app_module._validate_release_config(  # noqa: SLF001
            config, release, release_path
        )


def test_environment_loader_loads_each_component_once_and_warms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    config = SimpleNamespace(
        corpus_id="corpus",
        corpus_revision="b" * 40,
        release_dir="/release",
        model_registry="models.toml",
        embedding_model="embed",
        reranker_model="rerank",
        embedding_device="cpu",
        reranker_device="cpu",
        retrievers={
            "semantic_primary": SimpleNamespace(kind="semantic"),
            "lexical_primary": SimpleNamespace(
                kind="lexical", fingerprint=lambda: "f" * 64
            ),
        },
    )
    manifest = SimpleNamespace(
        corpus_id="corpus",
        corpus_revision="b" * 40,
        embedding_model_id="embed/id",
        embedding_model_revision="c" * 40,
        tokenizer_revision="d" * 40,
        embedding_config_sha256="g" * 64,
        embedding_artifact_batch_size=2,
        reranker_model_id="rerank/id",
        reranker_model_revision="e" * 40,
        reranker_tokenizer_revision="e" * 40,
        reranker_config_sha256="h" * 64,
        lexical_config_sha256="f" * 64,
    )
    release = SimpleNamespace(manifest=manifest, bm25=object(), passages=())

    class Encoder:
        def __init__(self, _model, _cache) -> None:  # type: ignore[no-untyped-def]
            calls.append("encoder")

        def encode(self, _query: str):  # type: ignore[no-untyped-def]
            calls.append("cache-encode")
            return np.asarray([1.0, 0.0], dtype=np.float32)

    class WarmRetriever:
        def __init__(self, name: str) -> None:
            self.name = name

        def search_passages(self, _query, *, passages):  # type: ignore[no-untyped-def]
            assert passages == 1
            calls.append(self.name)
            return ()

    class Reranker:
        model_id = "rerank/id"
        model_revision = "e" * 40
        tokenizer_revision = "e" * 40

        def score_pairs(self, _query, _passages):  # type: ignore[no-untyped-def]
            calls.append("warm-rerank")
            return np.asarray([], dtype=np.float32)

    class Embedding:
        model_id = "embed/id"
        model_revision = "c" * 40
        tokenizer_revision = "d" * 40
        tokenizer = object()

        def embed_queries(self, _queries):  # type: ignore[no-untyped-def]
            calls.append("direct-embed")
            return np.asarray([[1.0, 0.0]], dtype=np.float32)

    monkeypatch.setenv("MAST_SERVING_CONFIG", "serving.toml")
    monkeypatch.setenv("MAST_SERVING_RELEASE_DIR", "/release")
    monkeypatch.setenv("MAST_CURSOR_SECRET", "s" * 32)
    monkeypatch.setattr(app_module, "load_serving_config", lambda _path: config)
    release_load_options: list[bool] = []

    def load_release(_path, *, verify_integrity=True):  # type: ignore[no-untyped-def]
        release_load_options.append(verify_integrity)
        return release

    retriever_validation_options: list[bool] = []

    def resident_retriever(*_args, validate_vectors=True, **_kwargs):  # type: ignore[no-untyped-def]
        retriever_validation_options.append(validate_vectors)
        calls.append("semantic")
        return WarmRetriever("warm-semantic")

    monkeypatch.setattr(app_module, "load_serving_release", load_release)
    monkeypatch.setattr(app_module, "_validate_release_config", lambda *_a: None)
    monkeypatch.setattr(
        app_module,
        "embedding_serving_config_sha256",
        lambda *_a, **_k: "g" * 64,
    )
    monkeypatch.setattr(
        app_module,
        "reranker_serving_config_sha256",
        lambda *_a, **_k: "h" * 64,
    )
    monkeypatch.setattr(app_module.ArtifactStore, "from_env", lambda: object())
    monkeypatch.setattr(app_module, "QueryEmbeddingCache", lambda *_a, **_k: object())
    monkeypatch.setattr(
        app_module,
        "load_embedding_model",
        lambda *_a, **_k: (calls.append("embedding") or Embedding()),
    )
    monkeypatch.setattr(
        app_module.QwenReranker,
        "from_registry",
        lambda *_a, **_k: (calls.append("reranker") or Reranker()),
    )
    monkeypatch.setattr(app_module, "CachedQueryEncoder", Encoder)
    monkeypatch.setattr(
        app_module,
        "ResidentExactRetriever",
        resident_retriever,
    )
    monkeypatch.setattr(
        app_module,
        "LexicalPassageRetriever",
        lambda *_a, **_k: (calls.append("lexical") or WarmRetriever("warm-lexical")),
    )
    monkeypatch.setattr(
        app_module,
        "RetrievalService",
        lambda **_kwargs: (calls.append("service") or FakeService()),
    )

    loaded = load_service_from_env()

    assert isinstance(loaded, FakeService)
    assert release_load_options == [False]
    assert retriever_validation_options == [False]
    assert calls == [
        "embedding",
        "reranker",
        "encoder",
        "semantic",
        "lexical",
        "direct-embed",
        "warm-semantic",
        "warm-lexical",
        "warm-rerank",
        "service",
    ]


def test_startup_stage_identifies_failure_without_logging_secrets(monkeypatch, caplog):
    import logging

    monkeypatch.setenv("MAST_SERVING_CONFIG", "unused")
    monkeypatch.setenv("MAST_SERVING_RELEASE_DIR", "unused")
    monkeypatch.setenv("MAST_CURSOR_SECRET", "must-not-appear")
    monkeypatch.setattr(app_module, "load_serving_config", lambda _: object())

    def fail_release(*args, **kwargs):
        raise RuntimeError("must-not-appear")

    monkeypatch.setattr(app_module, "load_serving_release", fail_release)
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        with pytest.raises(RuntimeError):
            load_service_from_env()
    assert '"stage": "config_loading"' in caplog.text
    assert '"stage": "corpus_loading"' in caplog.text
    assert '"elapsed_seconds"' in caplog.text
    assert "embedding_loading" not in caplog.text
    assert "must-not-appear" not in caplog.text
