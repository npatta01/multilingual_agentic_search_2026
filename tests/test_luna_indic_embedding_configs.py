from pathlib import Path

from mast_retrieval.research.config import load_research_config

INDIC_LANGUAGES = ("bn", "gu", "hi", "kn", "ml", "or", "pa", "ta", "te")
INDIC_MODEL = "LingoIITGN/qwen-indic-v1"
INDIC_REVISION = "df0f8b2c7565e6a630f50ae4e50a480f2fe9004d"
RUNNER = Path("scripts/run_luna_reader_baseline_dstack.sh")


def _config(name: str):
    return load_research_config(Path("configs/research") / name)


def _assert_unchanged_luna_contract(config) -> None:
    assert config.models.embedding == INDIC_MODEL
    assert config.models.embedding_revision == INDIC_REVISION
    assert config.models.reranker == "Qwen/Qwen3-Reranker-0.6B"
    assert config.models.answer == "openai/gpt-5.6-luna-20260709"
    assert config.retrieval.candidate_documents == 500
    assert config.retrieval.passages_per_document == 8
    assert config.reranking.candidate_passages == 500
    assert config.reranking.answer_passages == 50
    assert config.reader is not None
    assert config.reader.model == "openai/gpt-5.6-luna-20260709"
    assert config.answer.allow_live_web is False
    assert config.answer.allow_parametric_knowledge is False
    assert config.artifacts.index_inputs == Path(
        "artifacts/private/research-input/index-inputs.json"
    )


def test_full_config_selects_exactly_the_nine_indic_languages() -> None:
    config = _config("luna-indic-embedding-full.toml")

    _assert_unchanged_luna_contract(config)
    assert config.queries.languages == INDIC_LANGUAGES
    assert config.queries.qids == ()


def test_canary_config_selects_four_script_diverse_indic_cases() -> None:
    config = _config("luna-indic-embedding-canary.toml")

    _assert_unchanged_luna_contract(config)
    assert config.queries.qids == ("bn-58", "hi-354", "ta-1184", "te-1182")
    assert {qid.split("-", 1)[0] for qid in config.queries.qids} == {
        "bn",
        "hi",
        "ta",
        "te",
    }


def test_strict_validator_routes_all_nine_languages_to_indic_track() -> None:
    runner = RUNNER.read_text(encoding="utf-8")

    assert 'case ",bn,gu,hi,kn,ml,or,pa,ta,te," in' in runner
