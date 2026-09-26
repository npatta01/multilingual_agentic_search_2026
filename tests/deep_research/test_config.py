from pathlib import Path

import pytest

from mast_retrieval.deep_research.config import (
    load_deep_research_config,
    load_prompt,
)


def write_config(
    tmp_path: Path,
    *,
    researcher_reads: int = 30,
    global_reads: int = 200,
    finalizer_calls: int = 1,
    finalizer_cost: float = 1.0,
) -> Path:
    path = tmp_path / "deep-agent.yaml"
    path.write_text(
        f"""\
models:
  lead:
    provider: openrouter
    model: openai/gpt-6-sol
    reasoning: high
  researcher:
    provider: openrouter
    model: openai/gpt-6-luna
    reasoning: medium
  finalizer:
    provider: openrouter
    model: openai/gpt-6-sol
    reasoning: high

research:
  max_researcher_assignments: 10
  max_parallel_researchers: 2
  max_searches: 120
  max_document_reads: {global_reads}
  max_model_calls: 600
  reserve_finalizer_calls: {finalizer_calls}
  reserve_finalizer_cost_usd: {finalizer_cost}
  max_model_cost_usd: 12.0

researcher:
  max_model_turns: 32
  max_searches: 12
  max_document_reads: {researcher_reads}
  compaction_trigger_tokens: 40000
  compaction_keep_messages: 8
  tool_context_trigger_tokens: 48000
  tool_context_keep_results: 2

reader:
  max_parallel_reads: 4
  overflow_window_tokens: 48000
  overflow_window_overlap_tokens: 2048

prompts:
  lead: prompts/browsecomp/lead.md
  researcher: prompts/browsecomp/researcher.md
  reader_select: prompts/browsecomp/reader-select.md
  reader_write: prompts/browsecomp/reader-write.md
  finalizer: prompts/browsecomp/finalizer.md

tracing:
  enabled: true

submission:
  retriever: hybrid-reranked

runtime:
  retrieval_base_url: http://127.0.0.1:8000
  openrouter_base_url: https://openrouter.ai/api/v1
  retrieval_timeout_seconds: 30.0
  provider_timeout_seconds: 180.0
""",
        encoding="utf-8",
    )
    return path


def test_default_config_has_generous_reader_budget_and_finalizer_reserve(
    tmp_path: Path,
) -> None:
    config = load_deep_research_config(Path("configs/browsecomp-deep-agent.yaml"))

    assert config.researcher.max_document_reads == 30
    assert config.reader.max_parallel_reads == 4
    assert config.global_budget.max_document_reads == 200
    assert config.global_budget.reserve_finalizer_calls == 2
    assert config.global_budget.reserve_finalizer_cost_usd == 1.0
    assert config.models.lead.provider == "openrouter"
    assert config.models.lead.reasoning == "high"
    assert config.researcher.compaction_trigger_tokens == 160_000
    assert config.researcher.compaction_keep_messages == 16
    assert config.researcher.tool_context_trigger_tokens == 100_000
    assert config.researcher.tool_context_keep_results == 4
    assert config.runtime.provider_timeout_seconds == 300.0
    assert config.submission.retriever == (
        "Qwen3-Embedding-8B + BM25 + Qwen3-Reranker-0.6B"
    )


def test_luna_spike_config_pins_requested_models_and_reasoning() -> None:
    config = load_deep_research_config(
        Path("configs/browsecomp-deep-agent-luna-spike.yaml")
    )

    assert (config.models.reader.model, config.models.reader.reasoning) == (
        "openai/gpt-6-luna",
        "medium",
    )
    assert (config.models.researcher.model, config.models.researcher.reasoning) == (
        "openai/gpt-6-luna",
        "high",
    )
    assert (config.models.lead.model, config.models.lead.reasoning) == (
        "openai/gpt-6-luna-pro",
        "high",
    )
    assert (config.models.finalizer.model, config.models.finalizer.reasoning) == (
        "openai/gpt-6-luna-pro",
        "high",
    )
    assert all(
        role.max_output_tokens == 65_536
        for role in (
            config.models.reader,
            config.models.researcher,
            config.models.lead,
            config.models.finalizer,
        )
    )
    assert config.global_budget.max_researcher_assignments == 10
    assert config.researcher.max_model_turns == 64
    assert config.researcher.max_searches == 12
    assert config.researcher.max_document_reads == 30
    assert all(
        role.reasoning != "xhigh"
        for role in (
            config.models.reader,
            config.models.researcher,
            config.models.lead,
            config.models.finalizer,
        )
    )


def test_config_rejects_reader_budget_above_global_budget(tmp_path: Path) -> None:
    path = write_config(tmp_path, researcher_reads=201, global_reads=200)

    with pytest.raises(ValueError, match="document read"):
        load_deep_research_config(path)


def test_config_rejects_nonpositive_finalizer_reserve(tmp_path: Path) -> None:
    path = write_config(tmp_path, finalizer_calls=0, finalizer_cost=0.0)

    with pytest.raises(ValueError, match="finalizer"):
        load_deep_research_config(path)


def test_config_models_are_immutable(tmp_path: Path) -> None:
    config = load_deep_research_config(write_config(tmp_path))

    with pytest.raises((TypeError, ValueError)):
        config.reader.max_parallel_reads = 2


def test_config_rejects_unknown_top_level_field(tmp_path: Path) -> None:
    path = write_config(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8") + "unexpected: true\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unexpected"):
        load_deep_research_config(path)


def test_load_prompt_returns_markdown_and_rejects_empty_file(
    tmp_path: Path,
) -> None:
    prompt = tmp_path / "prompt.md"
    prompt.write_text("  Use source-close findings.  \n", encoding="utf-8")

    assert load_prompt(prompt) == "Use source-close findings."

    empty = tmp_path / "empty.md"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_prompt(empty)
