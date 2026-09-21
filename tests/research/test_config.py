from pathlib import Path

import pytest

from mast_retrieval.research.config import load_research_config

VALID_CONFIG = """schema = "mast-research-v1"
mode = "raw_rag"

[queries]
language = "en"

[retrieval]
original_query_required = true
candidate_documents = 500
passages_per_document = 8

[models]
embedding = "Qwen/Qwen3-Embedding-8B"
embedding_revision = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
reranker = "Qwen/Qwen3-Reranker-0.6B"
reranker_revision = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
answer = "openai/gpt-5.6-sol-20260709"

[reranking]
candidate_passages = 500
answer_passages = 100

[answer]
language = "en"
require_citations = true
always_return_answer = true
allow_live_web = false
allow_parametric_knowledge = false

[artifacts]
private = true
index_inputs = "artifacts/private/research-input/index-inputs.json"
"""


def write_config(tmp_path: Path, text: str = VALID_CONFIG) -> Path:
    path = tmp_path / "research.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_native_control_config_has_frozen_raw_rag_policy() -> None:
    config = load_research_config(Path("configs/research/native-control.toml"))

    assert config.schema == "mast-research-v1"
    assert config.mode == "raw_rag"
    assert config.queries.language == "en"
    assert config.queries.qids == ()
    assert config.retrieval.original_query_required is True
    assert config.retrieval.candidate_documents == 500
    assert config.retrieval.passages_per_document == 8
    assert config.reranking.candidate_passages == 500
    assert config.reranking.answer_passages == 100
    assert config.models.answer == "openai/gpt-5.6-sol-20260709"
    assert config.answer.allow_live_web is False
    assert config.answer.allow_parametric_knowledge is False


def test_english_smoke_selects_one_consumed_query() -> None:
    config = load_research_config(
        Path("configs/research/english-smoke-en58.toml")
    )

    assert config.queries.language is None
    assert config.queries.qids == ("en-58",)
    assert config.models.answer == "openai/gpt-5.6-sol-20260709"


def test_luna_baseline_config_has_one_packet_reader_and_fifty_passages() -> None:
    config = load_research_config(
        Path("configs/research/luna-baseline-canary.toml")
    )

    assert config.queries.qids == ("de-58", "hi-354", "sw-58", "ar-1212")
    assert config.models.answer == "openai/gpt-5.6-luna-20260709"
    assert config.reranking.candidate_passages == 500
    assert config.reranking.answer_passages == 50
    assert config.reader.model == "openai/gpt-5.6-luna-20260709"
    assert config.reader.provider == "OpenAI"
    assert config.reader.request_byte_budget == 440_000


def test_language_list_selector_is_retained_in_order(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace(
        'language = "en"',
        'languages = ["de", "hi", "sw"]',
        1,
    )

    config = load_research_config(write_config(tmp_path, text))

    assert config.queries.language is None
    assert config.queries.languages == ("de", "hi", "sw")


@pytest.mark.parametrize(
    ("query_table", "message"),
    [
        ('language = "en"\nqids = ["en-1"]', "exactly one query selector"),
        ("", "exactly one query selector"),
        ('qids = ["en-1", "en-1"]', "duplicate query ID"),
    ],
)
def test_query_selector_fails_closed(
    tmp_path: Path, query_table: str, message: str
) -> None:
    text = VALID_CONFIG.replace('language = "en"', query_table)

    with pytest.raises(ValueError, match=message):
        load_research_config(write_config(tmp_path, text))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('mode = "raw_rag"', 'mode = "document_recovery"', "unsupported mode"),
        (
            'answer = "openai/gpt-5.6-sol-20260709"',
            'answer = "openai/gpt-5.6-sol"',
            "pinned answer model",
        ),
        ("private = true", "private = false", "private artifacts"),
        ("allow_live_web = false", "allow_live_web = true", "live web"),
        (
            "allow_parametric_knowledge = false",
            "allow_parametric_knowledge = true",
            "parametric knowledge",
        ),
        (
            "answer_passages = 100",
            "answer_passages = 600",
            "answer_passages",
        ),
    ],
)
def test_policy_changes_fail_closed(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    text = VALID_CONFIG.replace(old, new)

    with pytest.raises(ValueError, match=message):
        load_research_config(write_config(tmp_path, text))


def test_unknown_field_fails_closed(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace(
        'mode = "raw_rag"',
        'mode = "raw_rag"\nmax_model_cost_usd = 1.0',
    )

    with pytest.raises(ValueError, match="unknown configuration field"):
        load_research_config(write_config(tmp_path, text))


def test_model_revisions_must_be_resolved_commits(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace(
        "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
        "main",
    )

    with pytest.raises(ValueError, match="embedding_revision"):
        load_research_config(write_config(tmp_path, text))


def test_pinned_indic_embedding_pair_is_allowed(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace(
        'embedding = "Qwen/Qwen3-Embedding-8B"',
        'embedding = "LingoIITGN/qwen-indic-v1"',
    ).replace(
        "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
        "df0f8b2c7565e6a630f50ae4e50a480f2fe9004d",
    )

    config = load_research_config(write_config(tmp_path, text))

    assert config.models.embedding == "LingoIITGN/qwen-indic-v1"
    assert (
        config.models.embedding_revision
        == "df0f8b2c7565e6a630f50ae4e50a480f2fe9004d"
    )


@pytest.mark.parametrize(
    ("model", "revision"),
    [
        (
            "Qwen/Qwen3-Embedding-8B",
            "df0f8b2c7565e6a630f50ae4e50a480f2fe9004d",
        ),
        (
            "LingoIITGN/qwen-indic-v1",
            "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
        ),
        ("third-party/embedding", "a" * 40),
    ],
)
def test_embedding_model_revision_pairs_fail_closed(
    tmp_path: Path, model: str, revision: str
) -> None:
    text = VALID_CONFIG.replace(
        'embedding = "Qwen/Qwen3-Embedding-8B"',
        f'embedding = "{model}"',
    ).replace(
        "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
        revision,
    )

    with pytest.raises(ValueError, match="unsupported embedding"):
        load_research_config(write_config(tmp_path, text))


def test_explicit_qid_selector_is_retained_in_order(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace(
        'language = "en"',
        'qids = ["en-354", "en-58", "hi-1"]',
        1,
    )

    config = load_research_config(write_config(tmp_path, text))

    assert config.queries.language is None
    assert config.queries.qids == ("en-354", "en-58", "hi-1")
