"""Validated settings for the current thin-controller experiment."""

from __future__ import annotations

from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mast_retrieval.thin_controller import ControllerLimits


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSettings(_Settings):
    id: str = Field(min_length=1)
    accepted_ids: tuple[str, ...] = Field(min_length=1)
    revision: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    input_price_usd_per_million: float = Field(ge=0)
    output_price_usd_per_million: float = Field(ge=0)
    reader_max_tokens: int = Field(gt=0)
    reader_max_source_bytes: int = Field(gt=0)
    worker_max_tokens: int = Field(gt=0)
    lead_max_tokens: int = Field(gt=0)
    finalizer_max_tokens: int = Field(gt=0)
    lead_reasoning: Literal["low", "medium", "high"]
    worker_reasoning: Literal["low", "medium", "high"]
    finalizer_reasoning: Literal["low", "medium", "high"]

    @model_validator(mode="after")
    def requested_model_must_be_accepted(self) -> ModelSettings:
        if self.id not in self.accepted_ids:
            raise ValueError("model id must be included in accepted_ids")
        return self


class LimitSettings(_Settings):
    max_total_searches: int = Field(gt=0)
    max_research_waves: int = Field(gt=0)
    max_workers_per_wave: int = Field(gt=0)
    max_searches_per_assignment: int = Field(gt=0)
    max_total_reads: int = Field(gt=0)
    max_reads_per_assignment: int = Field(gt=0)
    max_research_seconds: float | None = Field(default=None, gt=0)

    def controller_limits(self) -> ControllerLimits:
        return ControllerLimits(**self.model_dump())


class ContextSettings(_Settings):
    lead_quotes_per_report: int = Field(default=8, gt=0)
    max_lead_note_chars: int = Field(default=16384, gt=0)


class RetrievalSettings(_Settings):
    profile: str = Field(min_length=1)
    result_documents: int = Field(gt=0)
    result_passages_per_document: int = Field(gt=0)
    max_read_documents: int = Field(gt=0)


class RuntimeSettings(_Settings):
    max_cost_usd: float = Field(gt=0)
    startup_deadline_seconds: float = Field(gt=0)
    request_timeout_seconds: float = Field(gt=0)
    request_deadline_seconds: float = Field(gt=0)
    max_attempts: int = Field(gt=0)
    endpoint_url: str = Field(min_length=1)
    deployed_image: str = Field(min_length=1)


class ThinConfig(_Settings):
    model: ModelSettings
    limits: LimitSettings
    context: ContextSettings = Field(default_factory=ContextSettings)
    retrieval: RetrievalSettings
    runtime: RuntimeSettings


_PACKAGED_CONFIG_PATH = resources.files("mast_retrieval").joinpath(
    "configs", "thin-controller.yaml"
)
_REPO_CONFIG_PATH = Path(__file__).parents[2] / "configs/thin-controller.yaml"
DEFAULT_THIN_CONFIG_PATH = (
    _PACKAGED_CONFIG_PATH if _PACKAGED_CONFIG_PATH.is_file() else _REPO_CONFIG_PATH
)


def load_thin_config(path: Traversable) -> ThinConfig:
    return ThinConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
