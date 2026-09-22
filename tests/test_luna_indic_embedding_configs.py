from pathlib import Path

import yaml

from mast_retrieval.research.config import load_research_config

INDIC_LANGUAGES = ("bn", "gu", "hi", "kn", "ml", "or", "pa", "ta", "te")
INDIC_MODEL = "LingoIITGN/qwen-indic-v1"
INDIC_REVISION = "df0f8b2c7565e6a630f50ae4e50a480f2fe9004d"
RUNNER = Path("scripts/run_luna_reader_baseline_dstack.sh")
CANARY_TASK = Path("configs/dstack/luna-indic-embedding-canary-v1.dstack.yml")
CANARY_CACHE_RETRY_TASK = Path(
    "configs/dstack/luna-indic-embedding-canary-v2.dstack.yml"
)
BN_CONFIG = "luna-indic-embedding-bn.toml"
BN_TASK = Path("configs/dstack/luna-indic-embedding-bn-v1.dstack.yml")
TA_TE_TAIL_CONFIG = "luna-indic-embedding-ta-te-tail.toml"
TA_TE_TAIL_TASK = Path(
    "configs/dstack/luna-indic-embedding-ta-te-tail-v2.dstack.yml"
)
TA_TE_MISSING_QIDS = (
    "te-553",
    "te-560",
    "te-58",
    "te-582",
    "te-618",
    "te-679",
    "te-684",
    "te-720",
    "te-798",
    "te-865",
    "te-894",
    "te-942",
    "te-943",
    "te-963",
    "te-968",
)
REMAINING_PARTITIONS = (
    ("gu-hi", ("gu", "hi")),
    ("kn-ml", ("kn", "ml")),
    ("or-pa", ("or", "pa")),
    ("ta-te", ("ta", "te")),
)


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


def test_canary_task_is_content_addressed_and_cost_bounded() -> None:
    task = yaml.safe_load(CANARY_TASK.read_text(encoding="utf-8"))
    env = task["env"]

    assert task["name"] == "mast-indic-embedding-luna-canary-v1"
    assert task["max_price"] == 1.0
    assert task["max_duration"] == "90m"
    assert task["spot_policy"] == "on-demand"
    assert env["MAST_RESEARCH_INPUT_ID"] == "mast-indic-embedding-luna-input-v1"
    assert env["MAST_RESEARCH_CONFIG"] == (
        "configs/research/luna-indic-embedding-canary.toml"
    )
    assert env["MAST_EXPECTED_QUERY_COUNT"] == 4
    assert env["MAST_EXPECTED_LANGUAGES"] == "bn,hi,ta,te"
    assert env["MAST_QUERY_SOURCE_SHA256"] == (
        "ebf92d888f6ab1dfa21fd4f56a42f4590b62f4611ed8730f388f1cfca38b6625"
    )
    assert env["MAST_INDEX_INPUTS_SHA256"] == (
        "c1ae05bceba308c91ff781954b48e481af4b41367245f04c7907230e5719f277"
    )
    assert env["MAST_RETRIEVAL_BUNDLE_URI"].endswith(
        "/artifacts/retrieval-bundles/mast-full-index-0698a8b90351ed00c5dd"
    )


def test_canary_cache_retry_explicitly_allows_the_approved_public_bucket() -> None:
    task = yaml.safe_load(CANARY_CACHE_RETRY_TASK.read_text(encoding="utf-8"))
    env = task["env"]

    assert task["name"] == "mast-indic-embedding-luna-canary-v2"
    assert env["MAST_RESEARCH_RUN_ID"] == "mast-indic-embedding-luna-canary-v2"
    assert env["MAST_ALLOW_PUBLIC_HF_BUCKET"] == "true"
    assert env["MAST_ARTIFACT_CACHE_DIR"].endswith("canary-v2-cache")


def test_bengali_production_partition_preserves_the_full_run_contract() -> None:
    config = _config(BN_CONFIG)
    task = yaml.safe_load(BN_TASK.read_text(encoding="utf-8"))
    env = task["env"]

    _assert_unchanged_luna_contract(config)
    assert config.queries.languages == ("bn",)
    assert task["name"] == "mast-indic-embedding-luna-bn-v1"
    assert task["max_price"] == 1.0
    assert task["max_duration"] == "3h"
    assert env["MAST_EXPECTED_QUERY_COUNT"] == 50
    assert env["MAST_EXPECTED_LANGUAGES"] == "bn"
    assert env["MAST_VALIDATE_COMPLETE"] == "true"
    assert env["MAST_ALLOW_PUBLIC_HF_BUCKET"] == "true"


def test_remaining_production_partitions_cover_each_non_bengali_language_once() -> None:
    covered_languages: list[str] = []

    for partition, languages in REMAINING_PARTITIONS:
        config_name = f"luna-indic-embedding-{partition}.toml"
        task_path = Path(
            f"configs/dstack/luna-indic-embedding-{partition}-v1.dstack.yml"
        )
        config = _config(config_name)
        task = yaml.safe_load(task_path.read_text(encoding="utf-8"))
        env = task["env"]

        _assert_unchanged_luna_contract(config)
        assert config.queries.languages == languages
        assert task["name"] == f"mast-indic-embedding-luna-{partition}-v1"
        assert task["max_price"] == 1.0
        assert task["max_duration"] == "6h"
        assert env["MAST_RESEARCH_RUN_ID"] == task["name"]
        assert env["MAST_RESEARCH_CONFIG"] == f"configs/research/{config_name}"
        assert env["MAST_EXPECTED_QUERY_COUNT"] == 100
        assert env["MAST_EXPECTED_LANGUAGES"] == ",".join(languages)
        assert env["MAST_VALIDATE_COMPLETE"] == "true"
        assert env["MAST_ALLOW_PUBLIC_HF_BUCKET"] == "true"
        covered_languages.extend(languages)

    assert tuple(covered_languages) == INDIC_LANGUAGES[1:]


def test_ta_te_tail_retries_only_missing_cases_with_proven_large_request_budget() -> None:
    config = _config(TA_TE_TAIL_CONFIG)
    task = yaml.safe_load(TA_TE_TAIL_TASK.read_text(encoding="utf-8"))
    env = task["env"]

    _assert_unchanged_luna_contract(config)
    assert config.queries.languages == ()
    assert config.queries.qids == TA_TE_MISSING_QIDS
    assert config.reader is not None
    assert config.reader.request_byte_budget == 1_000_000
    assert task["name"] == "mast-indic-embedding-luna-ta-te-tail-v2"
    assert env["MAST_EXPECTED_QUERY_COUNT"] == 15
    assert env["MAST_EXPECTED_LANGUAGES"] == "te"
    assert env["MAST_VALIDATE_COMPLETE"] == "true"
    assert env["MAST_RESUME_MAX_ATTEMPTS"] == 3
