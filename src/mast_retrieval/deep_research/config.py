"""Strict, immutable configuration for the deep-research harness."""

from pathlib import Path

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    model_validator,
)


class StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ModelRole(StrictModel):
    provider: str
    model: str
    reasoning: str
    max_output_tokens: PositiveInt = 65_536
    parallel_tool_calls: bool


class ModelsConfig(StrictModel):
    lead: ModelRole
    researcher: ModelRole
    reader: ModelRole | None = None
    finalizer: ModelRole


class GlobalBudget(StrictModel):
    max_delegation_rounds: PositiveInt
    default_researchers_per_round: PositiveInt
    max_parallel_researchers: PositiveInt
    max_researchers_per_round: PositiveInt
    max_searches: PositiveInt
    max_document_reads: PositiveInt
    max_model_calls: PositiveInt
    reserve_finalizer_calls: PositiveInt
    reserve_finalizer_cost_usd: PositiveFloat
    max_model_cost_usd: PositiveFloat


class ResearcherBudget(StrictModel):
    max_model_turns: PositiveInt
    max_searches: PositiveInt
    max_document_reads: PositiveInt
    max_agent_cost_usd: PositiveFloat
    compaction_trigger_tokens: PositiveInt
    compaction_keep_messages: PositiveInt
    tool_context_trigger_tokens: PositiveInt
    tool_context_keep_results: PositiveInt


class ReaderConfig(StrictModel):
    reasoning: str = "medium"
    max_parallel_reads: PositiveInt
    max_output_tokens: PositiveInt
    max_cost_usd_per_read: PositiveFloat
    overflow_window_tokens: PositiveInt
    overflow_window_overlap_tokens: PositiveInt

    @model_validator(mode="after")
    def valid_window(self) -> "ReaderConfig":
        if self.overflow_window_overlap_tokens >= self.overflow_window_tokens:
            raise ValueError("reader overlap must be smaller than its window")
        return self


class PromptConfig(StrictModel):
    lead: Path
    researcher: Path
    reader_select: Path
    reader_write: Path
    finalizer: Path


class TracingConfig(StrictModel):
    enabled: bool
    artifact_directory: Path


class RuntimeConfig(StrictModel):
    retrieval_base_url: str
    search_path: str
    document_path: str
    openrouter_base_url: str
    retrieval_timeout_seconds: PositiveFloat
    provider_timeout_seconds: PositiveFloat
    result_documents: PositiveInt = 10


class DeepResearchConfig(StrictModel):
    models: ModelsConfig
    global_budget: GlobalBudget = Field(alias="research")
    researcher: ResearcherBudget
    reader: ReaderConfig
    prompts: PromptConfig
    tracing: TracingConfig
    runtime: RuntimeConfig

    @model_validator(mode="after")
    def compatible_limits(self) -> "DeepResearchConfig":
        global_budget = self.global_budget
        researcher = self.researcher
        if researcher.max_document_reads > global_budget.max_document_reads:
            raise ValueError(
                "researcher document read budget exceeds global document reads"
            )
        if researcher.max_searches > global_budget.max_searches:
            raise ValueError("researcher search budget exceeds global searches")
        if (
            global_budget.default_researchers_per_round
            > global_budget.max_researchers_per_round
        ):
            raise ValueError("default researchers exceed per-round limit")
        if (
            global_budget.max_parallel_researchers
            > global_budget.max_researchers_per_round
        ):
            raise ValueError("parallel researchers exceed per-round limit")
        if global_budget.reserve_finalizer_calls >= global_budget.max_model_calls:
            raise ValueError("finalizer call reserve leaves no research capacity")
        if global_budget.reserve_finalizer_cost_usd >= global_budget.max_model_cost_usd:
            raise ValueError("finalizer cost reserve leaves no research capacity")
        return self


def load_deep_research_config(path: Path) -> DeepResearchConfig:
    """Load strict YAML settings; reject typos and invalid budget relationships."""

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"could not read config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("deep research config must be a YAML mapping")
    try:
        return DeepResearchConfig.model_validate(raw)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc


def load_prompt(path: Path) -> str:
    """Load a nonempty Markdown prompt without incidental outer whitespace."""

    try:
        prompt = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ValueError(f"could not read prompt {path}: {exc}") from exc
    if not prompt:
        raise ValueError(f"prompt is empty: {path}")
    return prompt
