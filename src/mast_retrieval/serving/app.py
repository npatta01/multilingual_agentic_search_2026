"""Load-balanced FastAPI worker for one immutable retrieval release."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, cast

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.gzip import GZipMiddleware

from mast_retrieval.artifact_store import ArtifactStore
from mast_retrieval.models.hf_embedding import (
    load_embedding_model,
    load_model_registry,
)
from mast_retrieval.models.qwen_reranker import (
    QwenReranker,
    load_reranker_registry,
)
from mast_retrieval.query_embedding_cache import QueryEmbeddingCache
from mast_retrieval.serving.config import ServingConfig, load_serving_config
from mast_retrieval.serving.contracts import (
    ErrorBody,
    ErrorResponse,
    ReadRequest,
    ReadResponse,
    SearchRequest,
    SearchResponse,
)
from mast_retrieval.serving.release import (
    LoadedServingRelease,
    embedding_serving_config_sha256,
    load_serving_release,
    reranker_serving_config_sha256,
)
from mast_retrieval.serving.retrievers import (
    CachedQueryEncoder,
    LexicalPassageRetriever,
    ResidentExactRetriever,
)
from mast_retrieval.serving.service import RetrievalService, ServiceError
from mast_retrieval.types import Passage

logger = logging.getLogger("uvicorn.error")
_PRE_READY_REQUEST_LIMIT = 1_048_576


class WorkerRuntime:
    def __init__(self, loader: Callable[[], RetrievalService]) -> None:
        self.loader = loader
        self.state = "initializing"
        self.service: RetrievalService | None = None
        self.failure_type: str | None = None
        self.search_admission: asyncio.Semaphore | None = None
        self.gpu_gate: asyncio.Semaphore | None = None
        self.read_gate: asyncio.Semaphore | None = None
        self.background: set[asyncio.Task[Any]] = set()

    async def initialize(self) -> None:
        try:
            service = await asyncio.to_thread(self.loader)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.failure_type = type(exc).__name__
            logger.error(
                json.dumps(
                    {
                        "event": "worker_initialization_failed",
                        "failure_location": _failure_location(exc),
                        "failure_type": self.failure_type,
                    },
                    sort_keys=True,
                )
            )
            self.state = "failed"
            return
        self.service = service
        deployment = service.config.deployment
        self.search_admission = asyncio.Semaphore(deployment.max_http_concurrency)
        self.gpu_gate = asyncio.Semaphore(deployment.gpu_execution_slots)
        self.read_gate = asyncio.Semaphore(deployment.max_http_concurrency)
        self.state = "ready"
        logger.info(json.dumps({"event": "worker_ready"}))

    def track(self, task: asyncio.Task[Any]) -> None:
        self.background.add(task)
        task.add_done_callback(self.background.discard)

    async def shutdown(self) -> None:
        if self.background:
            await asyncio.gather(*tuple(self.background), return_exceptions=True)
        if self.service is not None:
            await asyncio.to_thread(self.service.close)


def _failure_location(exc: Exception) -> str:
    traceback = exc.__traceback__
    if traceback is None:
        return "unknown"
    while traceback.tb_next is not None:
        traceback = traceback.tb_next
    code = traceback.tb_frame.f_code
    return f"{Path(code.co_filename).name}:{code.co_name}"


def create_app(
    *,
    loader: Callable[[], RetrievalService] | None = None,
) -> FastAPI:
    runtime = WorkerRuntime(loader or load_service_from_env)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        initialization = asyncio.create_task(runtime.initialize())
        try:
            yield
        finally:
            if not initialization.done():
                initialization.cancel()
            await asyncio.gather(initialization, return_exceptions=True)
            await runtime.shutdown()

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.state.runtime = runtime

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = "req-" + os.urandom(16).hex()
        request.state.request_id = request_id

        def request_too_large() -> JSONResponse:
            response = _error_response(
                request,
                ServiceError(
                    413,
                    "REQUEST_TOO_LARGE",
                    "request body exceeds the byte limit",
                ),
            )
            response.headers["X-Request-ID"] = request_id
            return response

        if request.method in {"POST", "PUT", "PATCH"}:
            limit = (
                runtime.service.config.limits.max_request_bytes
                if runtime.service is not None
                else _PRE_READY_REQUEST_LIMIT
            )
            content_length = request.headers.get("content-length")
            if content_length is not None:
                try:
                    declared = int(content_length)
                except ValueError:
                    declared = 0
                if declared > limit:
                    return request_too_large()
            chunks: list[bytes] = []
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > limit:
                    return request_too_large()
                chunks.append(chunk)
            request._body = b"".join(chunks)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(
        request: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        return _error_response(
            request,
            ServiceError(400, "INVALID_REQUEST", "request validation failed"),
        )

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError) -> JSONResponse:
        return _error_response(request, exc)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            json.dumps(
                {
                    "request_id": _request_id(request),
                    "exception_type": type(exc).__name__,
                    "worker_state": runtime.state,
                },
                sort_keys=True,
            )
        )
        return _error_response(
            request,
            ServiceError(500, "INTERNAL_ERROR", "internal service error"),
        )

    @app.get("/live")
    async def live() -> dict[str, str]:
        return {"status": "live"}

    @app.get("/ping")
    async def ping() -> Response:
        if runtime.state == "initializing":
            return Response(status_code=204)
        if runtime.state == "ready":
            return Response(status_code=200)
        return Response(status_code=503)

    @app.get("/ready")
    async def ready(request: Request) -> Response:
        if runtime.state != "ready" or runtime.service is None:
            return _error_response(
                request,
                ServiceError(503, "NOT_READY", "worker is not ready", retryable=True),
            )
        return JSONResponse(
            {
                "status": "ready",
                "corpus_release": runtime.service.release.manifest.release_sha256,
            }
        )

    @app.post("/search")
    async def search(request: Request, body: SearchRequest) -> SearchResponse:
        service = _ready_service(runtime)
        loop = asyncio.get_running_loop()
        deadline_at = (
            loop.time() + service.config.limits.search_deadline_ms / 1000.0
        )
        admission = _required_gate(runtime.search_admission)
        admission_timeout = min(
            service.config.limits.admission_timeout_ms / 1000.0,
            max(0.0, deadline_at - loop.time()),
        )
        try:
            await asyncio.wait_for(
                admission.acquire(),
                timeout=admission_timeout,
            )
        except TimeoutError:
            if loop.time() >= deadline_at:
                raise _deadline_error() from None
            raise ServiceError(
                429,
                "ADMISSION_FULL",
                "worker search capacity is full",
                retryable=True,
            ) from None
        try:
            response = await _run_blocking(
                runtime,
                _required_gate(runtime.gpu_gate),
                lambda: service.search(body),
                deadline_at,
            )
        finally:
            admission.release()
        result = response.model_copy(update={"request_id": _request_id(request)})
        logger.info(
            json.dumps(
                {
                    "request_id": result.request_id,
                    "corpus_release": result.corpus_release,
                    "config_fingerprint": result.config_fingerprint,
                    "effective_options": result.effective_options,
                    "cache_status": "unavailable",
                    "underfill_reason": result.underfill_reason,
                    "timings_ms": result.timings_ms,
                },
                sort_keys=True,
            )
        )
        return result

    @app.post("/read")
    async def read(request: Request, body: ReadRequest) -> ReadResponse:
        service = _ready_service(runtime)
        deadline_at = (
            asyncio.get_running_loop().time()
            + service.config.limits.read_deadline_ms / 1000.0
        )
        return await _run_blocking(
            runtime,
            _required_gate(runtime.read_gate),
            lambda: service.read(body),
            deadline_at,
        )

    return app


def create_app_from_env() -> FastAPI:
    return create_app(loader=load_service_from_env)


async def _run_blocking[T](
    runtime: WorkerRuntime,
    gate: asyncio.Semaphore,
    function: Callable[[], T],
    deadline_at: float,
) -> T:
    loop = asyncio.get_running_loop()
    remaining = deadline_at - loop.time()
    if remaining <= 0:
        raise _deadline_error()
    try:
        await asyncio.wait_for(gate.acquire(), timeout=remaining)
    except TimeoutError:
        raise _deadline_error() from None
    remaining = deadline_at - loop.time()
    if remaining <= 0:
        gate.release()
        raise _deadline_error()
    worker = asyncio.create_task(asyncio.to_thread(function))
    handed_off = False
    try:
        return await asyncio.wait_for(asyncio.shield(worker), remaining)
    except TimeoutError:
        runtime.track(asyncio.create_task(_release_after(worker, gate)))
        handed_off = True
        raise _deadline_error() from None
    except asyncio.CancelledError:
        runtime.track(asyncio.create_task(_release_after(worker, gate)))
        handed_off = True
        raise
    finally:
        if not handed_off:
            gate.release()


def _deadline_error() -> ServiceError:
    return ServiceError(
        504,
        "DEADLINE_EXCEEDED",
        "internal request deadline exceeded",
        retryable=True,
    )


async def _release_after(
    worker: asyncio.Task[Any], gate: asyncio.Semaphore
) -> None:
    try:
        await worker
    except BaseException:
        pass
    finally:
        gate.release()


def _ready_service(runtime: WorkerRuntime) -> RetrievalService:
    if runtime.state != "ready" or runtime.service is None:
        raise ServiceError(503, "NOT_READY", "worker is not ready", retryable=True)
    return runtime.service


def _required_gate(gate: asyncio.Semaphore | None) -> asyncio.Semaphore:
    if gate is None:
        raise ServiceError(503, "NOT_READY", "worker is not ready", retryable=True)
    return gate


def _request_id(request: Request) -> str:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) else "req-unavailable"


def _error_response(request: Request, exc: ServiceError) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorBody(
            code=exc.code,
            message=exc.message,
            retryable=exc.retryable,
            request_id=_request_id(request),
        )
    )
    headers = {"Retry-After": "1"} if exc.status == 429 else None
    return JSONResponse(payload.model_dump(mode="json"), exc.status, headers=headers)


def load_service_from_env() -> RetrievalService:
    config_path = _required_env("MAST_SERVING_CONFIG")
    release_path = _required_env("MAST_SERVING_RELEASE_DIR")
    cursor_secret = _required_env("MAST_CURSOR_SECRET").encode()
    started = time.monotonic()

    def stage(name: str) -> None:
        logger.info(
            json.dumps(
                {
                    "event": "startup_stage",
                    "stage": name,
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                }
            )
        )

    stage("config_loading")
    config = load_serving_config(Path(config_path))
    stage("corpus_loading")
    release = load_serving_release(Path(release_path), verify_integrity=False)
    _validate_release_config(config, release, Path(release_path))

    stage("embedding_loading")
    embedding = load_embedding_model(
        config.embedding_model,
        registry_path=Path(config.model_registry),
        device=config.embedding_device,
    )
    stage("reranker_loading")
    reranker = QwenReranker.from_registry(
        config.reranker_model,
        registry_path=Path(config.model_registry),
        device=config.reranker_device,
    )
    if (
        embedding.model_id != release.manifest.embedding_model_id
        or embedding.model_revision != release.manifest.embedding_model_revision
        or embedding.tokenizer_revision != release.manifest.tokenizer_revision
        or embedding_serving_config_sha256(
            embedding,
            artifact_batch_size=(
                release.manifest.embedding_artifact_batch_size
            ),
        )
        != release.manifest.embedding_config_sha256
        or reranker.model_id != release.manifest.reranker_model_id
        or reranker.model_revision != release.manifest.reranker_model_revision
        or reranker.tokenizer_revision
        != release.manifest.reranker_tokenizer_revision
        or reranker_serving_config_sha256(reranker)
        != release.manifest.reranker_config_sha256
    ):
        raise RuntimeError("model and serving release identity mismatch")

    stage("index_loading")
    store = ArtifactStore.from_env()
    cache = QueryEmbeddingCache(
        store,
        namespace=getattr(store, "namespace", "mast-2026-v1"),
    )
    encoder = CachedQueryEncoder(embedding, cache)
    retrievers: dict[str, Any] = {}
    if config.embedding_device not in {"cpu", "cuda"}:
        raise RuntimeError("semantic serving device must be cpu or cuda")
    semantic_device = cast(Literal["cpu", "cuda"], config.embedding_device)
    for name, retriever in config.retrievers.items():
        if retriever.kind == "semantic":
            retrievers[name] = ResidentExactRetriever(
                release,
                encoder,
                device=semantic_device,
                validate_vectors=False,
            )
        else:
            retrievers[name] = LexicalPassageRetriever(release.bm25)

    stage("warmup")
    warm_query = "retrieval service warmup"
    embedding.embed_queries((warm_query,))
    for retriever in retrievers.values():
        retriever.search_passages(warm_query, passages=1)
    warm_text = "synthetic warmup passage"
    warm_passage = Passage(
        passage_id="warmup",
        docid="warmup",
        ordinal=0,
        start_char=0,
        end_char=len(warm_text),
        text=warm_text,
        text_sha256=hashlib.sha256(warm_text.encode()).hexdigest(),
    )
    reranker.score_pairs(warm_query, (warm_passage,))
    stage("complete")
    return RetrievalService(
        config=config,
        release=release,
        retrievers=retrievers,
        reranker=reranker,
        tokenizer=embedding.tokenizer,
        cursor_secret=cursor_secret,
    )


def _validate_release_config(
    config: ServingConfig,
    release: LoadedServingRelease,
    release_path: Path,
) -> None:
    manifest = release.manifest
    if Path(release_path).resolve(strict=False) != Path(config.release_dir).resolve(
        strict=False
    ):
        raise RuntimeError("serving config and runtime release path mismatch")
    if (
        config.corpus_id != manifest.corpus_id
        or config.corpus_revision != manifest.corpus_revision
    ):
        raise RuntimeError("serving config and release corpus identity mismatch")
    lexical = [item for item in config.retrievers.values() if item.kind == "lexical"]
    if len(lexical) != 1 or lexical[0].fingerprint() != manifest.lexical_config_sha256:
        raise RuntimeError("serving config and release lexical identity mismatch")
    try:
        embedding_spec = load_model_registry(Path(config.model_registry))[
            config.embedding_model
        ]
        reranker_spec = load_reranker_registry(Path(config.model_registry))[
            config.reranker_model
        ]
    except (KeyError, ValueError) as exc:
        raise RuntimeError("serving model registry identity is invalid") from exc
    if (
        embedding_serving_config_sha256(
            embedding_spec,
            artifact_batch_size=manifest.embedding_artifact_batch_size,
        )
        != manifest.embedding_config_sha256
        or reranker_serving_config_sha256(reranker_spec)
        != manifest.reranker_config_sha256
    ):
        raise RuntimeError("serving config and release model identity mismatch")


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is required")
    return value


__all__ = [
    "WorkerRuntime",
    "create_app",
    "create_app_from_env",
    "load_service_from_env",
]
