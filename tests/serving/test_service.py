from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from mast_retrieval.lexical import BM25Index
from mast_retrieval.serving.config import (
    DeploymentConfig,
    RetrieverConfig,
    SearchProfile,
    ServingConfig,
    ServingLimits,
)
from mast_retrieval.serving.contracts import (
    ReadRequest,
    SearchOptionsRequest,
    SearchRequest,
)
from mast_retrieval.serving.release import (
    LoadedServingRelease,
    ServingReleaseManifest,
    StoredDocument,
)
from mast_retrieval.serving.service import (
    CursorCodec,
    CursorPayload,
    RetrievalService,
    ServiceError,
)
from mast_retrieval.types import Passage, RankedDocument, ScoredPassage


def _passage(pid: str, docid: str, text: str, score: float) -> ScoredPassage:
    value = Passage(
        passage_id=pid,
        docid=docid,
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )
    return ScoredPassage(value, score)


def _ranked(docid: str, *passages: ScoredPassage) -> RankedDocument:
    return RankedDocument(
        docid=docid,
        score=max(item.score for item in passages),
        passages=tuple(passages),
    )


def _config() -> ServingConfig:
    limits = ServingLimits(
        max_query_bytes=4096,
        max_request_bytes=16384,
        max_candidate_passages_per_retriever=32,
        max_result_documents=8,
        max_result_passages_per_document=3,
        max_response_bytes=1_000_000,
        default_read_tokens=4096,
        max_read_tokens=8192,
        max_reranker_tokens=32768,
        admission_timeout_ms=100,
        search_deadline_ms=120000,
        read_deadline_ms=10000,
    )
    profiles = {
        "interactive": SearchProfile(
            name="interactive",
            candidate_passages=MappingProxyType(
                {"semantic_primary": 3, "lexical_primary": 2}
            ),
            result_documents=3,
            result_passages_per_document=3,
        ),
        "dense_baseline": SearchProfile(
            name="dense_baseline",
            candidate_passages=MappingProxyType({"semantic_primary": 3}),
            result_documents=2,
            result_passages_per_document=1,
        ),
    }
    return ServingConfig(
        schema="mast-serving-v2",
        corpus_id="corpus",
        corpus_revision="b" * 40,
        release_dir=Path("/release"),
        model_registry=Path("models.toml"),
        embedding_model="fake",
        reranker_model="fake",
        embedding_device="cpu",
        semantic_device="cpu",
        reranker_device="cpu",
        reranker_batch_size=1,
        retrievers=MappingProxyType(
            {
                "semantic_primary": RetrieverConfig("semantic"),
                "lexical_primary": RetrieverConfig("lexical"),
            }
        ),
        profiles=MappingProxyType(profiles),
        limits=limits,
        deployment=DeploymentConfig(0, 8, 2, 1, "request_count", 1, 600, True),
    )


def _release(document_text: str = "Ae\u0301🧪Z") -> LoadedServingRelease:
    scored = (
        _passage("a-1", "a", "complete alpha passage", 0.9),
        _passage("a-2", "a", "another alpha passage", 0.85),
        _passage("b-1", "b", "complete beta passage", 0.8),
        _passage("c-1", "c", "complete gamma passage", 0.7),
    )
    passages = tuple(item.passage for item in scored)
    unicode_hash = hashlib.sha256(document_text.encode()).hexdigest()
    documents = {
        item.docid: StoredDocument(
            docid=item.docid,
            text=item.text,
            url=f"https://example.test/{item.docid}",
            text_sha256=item.text_sha256,
        )
        for item in passages
    }
    documents["unicode"] = StoredDocument(
        docid="unicode",
        text=document_text,
        url="https://example.test/unicode",
        text_sha256=unicode_hash,
    )
    manifest = ServingReleaseManifest(
        schema="mast-serving-release-v1",
        release_sha256="sha256:" + "a" * 64,
        corpus_id="corpus",
        corpus_revision="b" * 40,
        embedding_model_id="fake/model",
        embedding_model_revision="c" * 40,
        embedding_config_sha256="d" * 64,
        embedding_artifact_batch_size=2,
        reranker_model_id="fake/reranker",
        reranker_model_revision="e" * 40,
        reranker_tokenizer_revision="e" * 40,
        reranker_config_sha256="3" * 64,
        lexical_config_sha256="f" * 64,
        tokenizer_revision="1" * 40,
        passage_manifest_sha256="2" * 64,
        total_documents=4,
        total_passages=4,
        vector_dimension=2,
        files=(),
    )
    vectors = np.asarray(
        [[1.0, 0.0], [0.9, 0.1], [0.8, 0.6], [0.0, 1.0]], dtype=np.float32
    )
    return LoadedServingRelease(
        root=Path("/release"),
        manifest=manifest,
        documents=documents,
        passages=passages,
        vectors=vectors,
        bm25=BM25Index(passages),
    )


class FakeRetriever:
    def __init__(self, result: tuple[ScoredPassage, ...]) -> None:
        self.result = result
        self.calls: list[tuple[str, int]] = []

    def search_passages(
        self, query: str, *, passages: int
    ) -> tuple[ScoredPassage, ...]:
        self.calls.append((query, passages))
        return self.result[:passages]


class FailingRetriever(FakeRetriever):
    def search_passages(
        self, query: str, *, passages: int
    ) -> tuple[ScoredPassage, ...]:
        raise RuntimeError("private query: " + query)


class ThreadBoundRetriever(FakeRetriever):
    def __init__(self, result: tuple[ScoredPassage, ...]) -> None:
        super().__init__(result)
        self.owner_thread = threading.get_ident()

    def search_passages(
        self, query: str, *, passages: int
    ) -> tuple[ScoredPassage, ...]:
        if threading.get_ident() != self.owner_thread:
            raise RuntimeError("retriever moved to another thread")
        return super().search_passages(query, passages=passages)


class FakeReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def count_tokens(self, _query, passages):  # type: ignore[no-untyped-def]
        return sum(len(item.text) for item in passages)

    def score_pairs(self, query: str, passages):  # type: ignore[no-untyped-def]
        self.calls.append((query, tuple(item.passage_id for item in passages)))
        scores = {"a-1": 0.7, "a-2": 0.9, "b-1": 0.6, "c-1": 0.8}
        return np.asarray([scores[item.passage_id] for item in passages])


class OverBudgetReranker(FakeReranker):
    def __init__(self) -> None:
        super().__init__()
        self.score_calls = 0

    def count_tokens(self, _query, _passages):  # type: ignore[no-untyped-def]
        return 32_769

    def score_pairs(self, query: str, passages):  # type: ignore[no-untyped-def]
        self.score_calls += 1
        return super().score_pairs(query, passages)


class CodepointTokenizer:
    def __call__(self, text: str, **kwargs):  # type: ignore[no-untyped-def]
        assert kwargs == {
            "return_offsets_mapping": True,
            "add_special_tokens": False,
            "truncation": False,
        }
        return {"offset_mapping": [(index, index + 1) for index in range(len(text))]}


def _service(
    *,
    config: ServingConfig | None = None,
    release: LoadedServingRelease | None = None,
    semantic: FakeRetriever | None = None,
    lexical: FakeRetriever | None = None,
    reranker: FakeReranker | None = None,
    secret: bytes = b"s" * 32,
) -> tuple[RetrievalService, FakeRetriever, FakeRetriever, FakeReranker]:
    a = _passage("a-1", "a", "complete alpha passage", 0.9)
    a2 = _passage("a-2", "a", "another alpha passage", 0.85)
    b = _passage("b-1", "b", "complete beta passage", 0.8)
    c = _passage("c-1", "c", "complete gamma passage", 0.7)
    semantic = semantic or FakeRetriever((a, a2, b))
    lexical = lexical or FakeRetriever((b, c))
    reranker = reranker or FakeReranker()
    service = RetrievalService(
        config=config or _config(),
        release=release or _release(),
        retrievers={
            "semantic_primary": semantic,
            "lexical_primary": lexical,
        },
        reranker=reranker,
        tokenizer=CodepointTokenizer(),
        cursor_secret=secret,
    )
    return service, semantic, lexical, reranker


def test_interactive_search_reranks_passage_union_before_grouping_documents() -> None:
    service, semantic, lexical, reranker = _service()
    query = "private secret question"

    response = service.search(SearchRequest(query=query, profile="interactive"))

    assert semantic.calls == [(query, 3)]
    assert lexical.calls == [(query, 2)]
    assert reranker.calls == [(query, ("a-1", "a-2", "b-1", "c-1"))]
    assert [item.document_id for item in response.results] == ["a", "c", "b"]
    assert [item.passage_id for item in response.results[0].passages] == [
        "a-2",
        "a-1",
    ]
    assert response.corpus_release == "sha256:" + "a" * 64
    assert response.results[0].document_hash.startswith("sha256:")
    assert response.effective_options["candidate_passages"] == {
        "semantic_primary": 3,
        "lexical_primary": 2,
    }
    assert response.config_fingerprint
    assert set(response.timings_ms) >= {"retrieval", "rerank", "total"}
    assert query not in response.model_dump_json()


def test_dense_baseline_does_not_call_lexical_retrieval() -> None:
    service, semantic, lexical, _reranker = _service()

    response = service.search(SearchRequest(query="dense", profile="dense_baseline"))

    assert semantic.calls == [("dense", 3)]
    assert lexical.calls == []
    assert [item.document_id for item in response.results] == ["a", "b"]


def test_search_keeps_warmed_retrievers_on_the_calling_thread() -> None:
    semantic = ThreadBoundRetriever(
        (
            _passage("a-1", "a", "complete alpha passage", 0.9),
            _passage("b-1", "b", "complete beta passage", 0.8),
        )
    )
    service, *_ = _service(semantic=semantic)

    response = service.search(
        SearchRequest(query="thread-bound", profile="dense_baseline")
    )

    assert [item.document_id for item in response.results] == ["a", "b"]


def test_invalid_override_fails_before_retrieval() -> None:
    service, semantic, lexical, _reranker = _service()

    with pytest.raises(ServiceError) as caught:
        service.search(
            SearchRequest(
                query="secret",
                options=SearchOptionsRequest(candidate_passages={"missing": 1}),
            )
        )

    assert caught.value.status == 400
    assert semantic.calls == []
    assert lexical.calls == []
    assert "secret" not in str(caught.value)


def test_reranker_token_budget_fails_before_model_scoring() -> None:
    reranker = OverBudgetReranker()
    service, *_ = _service(reranker=reranker)

    with pytest.raises(ServiceError) as caught:
        service.search(SearchRequest(query="over budget"))

    assert caught.value.status == 413
    assert caught.value.code == "RERANK_TOKEN_BUDGET_EXCEEDED"
    assert reranker.score_calls == 0


def test_retriever_failure_is_sanitized_and_has_no_fallback(caplog) -> None:
    failing = FailingRetriever(())
    service, _semantic, lexical, _reranker = _service(semantic=failing)

    with pytest.raises(ServiceError) as caught:
        service.search(SearchRequest(query="private secret"))

    assert caught.value.status == 503
    assert caught.value.code == "SEARCH_DEPENDENCY_FAILED"
    assert "private secret" not in str(caught.value)
    assert len(lexical.calls) <= 1
    assert '"stage": "retrieval"' in caplog.text
    assert '"exception_type": "RuntimeError"' in caplog.text
    assert "private secret" not in caplog.text


def test_unicode_read_continues_across_service_instances() -> None:
    first_service, *_ = _service()
    second_service, *_ = _service()
    document = first_service.release.documents["unicode"]
    document_hash = "sha256:" + document.text_sha256
    first = first_service.read(
        ReadRequest(
            corpus_release=first_service.release.manifest.release_sha256,
            document_id="unicode",
            document_hash=document_hash,
            max_tokens=3,
        )
    )
    second = second_service.read(
        ReadRequest(
            corpus_release=second_service.release.manifest.release_sha256,
            document_id="unicode",
            document_hash=document_hash,
            cursor=first.next_cursor,
            max_tokens=3,
        )
    )

    assert first.content + second.content == document.text
    assert document.text[first.start_char : first.end_char] == first.content
    assert second.next_cursor is None


def test_full_read_returns_complete_document_without_cursor() -> None:
    service, *_ = _service()
    document = service.release.documents["unicode"]

    response = service.read(
        ReadRequest(
            corpus_release=service.release.manifest.release_sha256,
            document_id="unicode",
            document_hash="sha256:" + document.text_sha256,
            mode="full",
            max_tokens=1,
        )
    )

    assert response.content == document.text
    assert response.start_char == 0
    assert response.end_char == len(document.text)
    assert response.next_cursor is None


def test_full_read_rejects_document_above_response_budget() -> None:
    config = _config()
    config = replace(
        config,
        limits=replace(config.limits, max_response_bytes=500),
    )
    service, *_ = _service(config=config, release=_release("x" * 1_000))
    document = service.release.documents["unicode"]

    with pytest.raises(ServiceError) as caught:
        service.read(
            ReadRequest(
                corpus_release=service.release.manifest.release_sha256,
                document_id="unicode",
                document_hash="sha256:" + document.text_sha256,
                mode="full",
            )
        )

    assert caught.value.status == 413
    assert caught.value.code == "RESPONSE_TOO_LARGE"


def test_full_read_rejects_cursor() -> None:
    service, *_ = _service()
    document = service.release.documents["unicode"]

    with pytest.raises(ServiceError) as caught:
        service.read(
            ReadRequest(
                corpus_release=service.release.manifest.release_sha256,
                document_id="unicode",
                document_hash="sha256:" + document.text_sha256,
                mode="full",
                cursor="unused",
            )
        )

    assert caught.value.status == 400
    assert caught.value.code == "INVALID_REQUEST"


def test_cursor_round_trips_when_binary_signature_contains_delimiter() -> None:
    codec = CursorCodec(b"s" * 32)
    payload = CursorPayload(
        schema="mast-read-cursor-v1",
        corpus_release="sha256:" + "a" * 64,
        document_id="a",
        document_hash=(
            "sha256:e76be00567d00902ec691ddd801baa968"
            "a96f3d4e5b02451efe8d5f6ba666ff2"
        ),
        next_offset=20,
    )

    assert codec.decode(codec.encode(payload)) == payload


def test_read_rejects_tampered_cursor_and_stale_identity() -> None:
    service, *_ = _service()
    document = service.release.documents["unicode"]
    document_hash = "sha256:" + document.text_sha256
    first = service.read(
        ReadRequest(
            corpus_release=service.release.manifest.release_sha256,
            document_id="unicode",
            document_hash=document_hash,
            max_tokens=1,
        )
    )
    assert first.next_cursor is not None
    tampered = first.next_cursor[:-1] + (
        "A" if first.next_cursor[-1] != "A" else "B"
    )

    for request in (
        ReadRequest(
            corpus_release=service.release.manifest.release_sha256,
            document_id="unicode",
            document_hash=document_hash,
            cursor=tampered,
            max_tokens=1,
        ),
        ReadRequest(
            corpus_release="sha256:" + "9" * 64,
            document_id="unicode",
            document_hash=document_hash,
        ),
        ReadRequest(
            corpus_release=service.release.manifest.release_sha256,
            document_id="unicode",
            document_hash="sha256:" + "8" * 64,
        ),
    ):
        with pytest.raises(ServiceError) as caught:
            service.read(request)
        assert caught.value.status == 409


def test_read_rejects_unknown_document_and_page_limit() -> None:
    service, *_ = _service()
    release = service.release.manifest.release_sha256

    with pytest.raises(ServiceError) as missing:
        service.read(
            ReadRequest(
                corpus_release=release,
                document_id="missing",
                document_hash="sha256:" + "0" * 64,
            )
        )
    assert missing.value.status == 404

    with pytest.raises(ServiceError) as too_large:
        service.read(
            ReadRequest(
                corpus_release=release,
                document_id="unicode",
                document_hash=(
                    "sha256:" + service.release.documents["unicode"].text_sha256
                ),
                max_tokens=8193,
            )
        )
    assert too_large.value.status == 400


def test_response_budget_underfills_without_truncating_passage() -> None:
    config = _config()
    config = replace(
        config,
        limits=replace(config.limits, max_response_bytes=1_250),
    )
    service, *_ = _service(config=config)

    response = service.search(SearchRequest(query="budget"))

    assert response.underfilled is True
    assert response.underfill_reason == "response_budget"
    assert len(response.results) == 1
    assert response.results[0].passages[0].text == "another alpha passage"
    assert len(response.model_dump_json().encode()) <= 1_250


def test_service_errors_never_serialize_private_payloads() -> None:
    service, *_ = _service()

    with pytest.raises(ServiceError) as caught:
        service.search(SearchRequest(query="x" * 5000))

    assert caught.value.status == 413
    assert "x" * 100 not in str(caught.value)
    assert "private" not in json.dumps(caught.value.as_dict())
