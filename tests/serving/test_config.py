from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest

from mast_retrieval.serving.config import (
    ConfigError,
    SearchProfile,
    load_serving_config,
    resolve_search_options,
)
from mast_retrieval.serving.contracts import SearchOptionsRequest, SearchRequest


def _config_text(*, max_query_bytes: int = 4096) -> str:
    return f'''\
schema = "mast-serving-v2"
corpus_id = "browsecomp-plus"
corpus_revision = "1111111111111111111111111111111111111111"
release_dir = "/runpod-volume/releases/browsecomp-plus-v1"
model_registry = "configs/models.toml"
embedding_model = "qwen3_8b"
reranker_model = "qwen3_0_6b"
embedding_device = "cuda"
semantic_device = "cpu"
reranker_device = "cuda"
reranker_batch_size = 1

[retrievers.semantic_primary]
kind = "semantic"

[retrievers.lexical_primary]
kind = "lexical"
k1 = 1.5
b = 0.75

[profiles.interactive]
candidate_passages = {{ semantic_primary = 128, lexical_primary = 32 }}
result_documents = 10
result_passages_per_document = 3

[profiles.dense_baseline]
candidate_passages = {{ semantic_primary = 500 }}
result_documents = 8
result_passages_per_document = 1

[limits]
max_query_bytes = {max_query_bytes}
max_request_bytes = 16384
max_candidate_passages_per_retriever = 512
max_result_documents = 16
max_result_passages_per_document = 3
max_response_bytes = 8388608
default_read_tokens = 4096
max_read_tokens = 8192
max_reranker_tokens = 262144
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
'''


def _write_config(tmp_path: Path, text: str | None = None) -> Path:
    path = tmp_path / "serving.toml"
    path.write_text(text or _config_text(), encoding="utf-8")
    return path


def test_search_profile_expresses_passage_candidates_directly() -> None:
    profile = SearchProfile(
        name="interactive",
        candidate_passages=MappingProxyType(
            {"semantic_primary": 128, "lexical_primary": 32}
        ),
        result_documents=10,
        result_passages_per_document=3,
    )

    assert profile.candidate_passages == {
        "semantic_primary": 128,
        "lexical_primary": 32,
    }


def test_interactive_defaults_and_request_override_are_resolved(
    tmp_path: Path,
) -> None:
    config = load_serving_config(_write_config(tmp_path))
    request = SearchRequest(
        query="who discovered the object?",
        profile="interactive",
        options=SearchOptionsRequest(result_documents=5),
    )

    resolved = resolve_search_options(config, request)

    assert resolved.candidate_passages == {
        "semantic_primary": 128,
        "lexical_primary": 32,
    }
    assert resolved.result_documents == 5
    assert len(resolved.fingerprint()) == 64
    assert config.limits.max_request_bytes == 16384
    assert config.embedding_device == "cuda"
    assert config.semantic_device == "cpu"


@pytest.mark.parametrize(
    ("search_request", "code", "status"),
    [
        (SearchRequest(query="x", profile="missing"), "UNKNOWN_PROFILE", 400),
        (
            SearchRequest(
                query="x",
                options=SearchOptionsRequest(candidate_passages={"missing": 1}),
            ),
            "UNKNOWN_RETRIEVER",
            400,
        ),
        (
            SearchRequest(
                query="x",
                options=SearchOptionsRequest(result_passages_per_document=4),
            ),
            "LIMIT_EXCEEDED",
            400,
        ),
        (
            SearchRequest(
                query="x",
                options=SearchOptionsRequest(
                    candidate_passages={
                        "semantic_primary": 1,
                        "lexical_primary": 1,
                    },
                    result_documents=3,
                ),
            ),
            "IMPOSSIBLE_STAGE_DEPTHS",
            400,
        ),
    ],
)
def test_invalid_search_options_fail_closed(
    tmp_path: Path,
    search_request: SearchRequest,
    code: str,
    status: int,
) -> None:
    config = load_serving_config(_write_config(tmp_path))

    with pytest.raises(ConfigError) as caught:
        resolve_search_options(config, search_request)

    assert caught.value.code == code
    assert caught.value.status == status


def test_query_byte_limit_is_413(tmp_path: Path) -> None:
    config = load_serving_config(
        _write_config(tmp_path, _config_text(max_query_bytes=3))
    )

    with pytest.raises(ConfigError) as caught:
        resolve_search_options(config, SearchRequest(query="éé"))

    assert caught.value.code == "REQUEST_TOO_LARGE"
    assert caught.value.status == 413


def test_boolean_is_not_accepted_as_integer() -> None:
    with pytest.raises(ValueError):
        SearchOptionsRequest(result_documents=True)


def test_unknown_request_field_is_rejected() -> None:
    with pytest.raises(ValueError):
        SearchRequest.model_validate({"query": "x", "model": "other"})


def test_unknown_toml_field_is_rejected(tmp_path: Path) -> None:
    text = _config_text() + '\nextra_setting = "no"\n'

    with pytest.raises(ConfigError) as caught:
        load_serving_config(_write_config(tmp_path, text))

    assert caught.value.code == "INVALID_CONFIG"
