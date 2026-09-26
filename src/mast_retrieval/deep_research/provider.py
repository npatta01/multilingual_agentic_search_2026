"""OpenRouter model construction and structured isolated-reader calls."""

from __future__ import annotations

import json

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from mast_retrieval.deep_research.config import ModelRole, RuntimeConfig


class StrictOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SelectedExcerpt(StrictOutput):
    text: str


class SelectedGroup(StrictOutput):
    excerpts: list[SelectedExcerpt] = Field(default_factory=list)


class ExcerptSelection(StrictOutput):
    groups: list[SelectedGroup] = Field(default_factory=list)


class WrittenFinding(StrictOutput):
    statement: str
    evidence_group_id: str
    uncertainty: str | None = None


class WrittenFindings(StrictOutput):
    findings: list[WrittenFinding] = Field(default_factory=list)


def build_openrouter_model(
    role: ModelRole,
    runtime: RuntimeConfig,
    *,
    api_key: str,
) -> BaseChatModel:
    """Construct one non-streaming tool-capable model from role configuration."""

    if role.provider != "openrouter":
        raise ValueError(f"unsupported model provider: {role.provider}")
    if not api_key.strip():
        raise ValueError("OpenRouter API key must be non-empty")
    return ChatOpenAI(
        model=role.model,
        api_key=SecretStr(api_key),
        base_url=runtime.openrouter_base_url,
        timeout=runtime.provider_timeout_seconds,
        max_retries=0,
        max_completion_tokens=role.max_output_tokens,
        use_responses_api=False,
        extra_body={
            "reasoning": {"effort": role.reasoning},
            "provider": {
                "order": ["OpenAI"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "usage": {"include": True},
        },
    )


class StructuredReaderProvider:
    """Two one-shot structured calls; the host resolves excerpts between them."""

    def __init__(
        self,
        model: BaseChatModel,
        *,
        callbacks: list[BaseCallbackHandler] | None = None,
        model_identity: str = "configured-reader",
        model_settings: dict[str, object] | None = None,
    ) -> None:
        self.model_client = model
        self.callbacks = callbacks or []
        self.model = model_identity
        self.model_settings = dict(model_settings or {})
        self.revision = "deep-reader-v1"

    def _config(self, role: str) -> RunnableConfig:
        return {
            "callbacks": self.callbacks,
            "metadata": {"lc_agent_name": role},
        }

    def select_excerpts(
        self, *, question: str, source: str, prompt: str
    ) -> dict[str, object]:
        selector = self.model_client.with_structured_output(ExcerptSelection)
        output = selector.invoke(
            [
                SystemMessage(content=prompt),
                HumanMessage(
                    content=f"Focused question:\n{question}\n\nSource text:\n{source}"
                ),
            ],
            config=self._config("document-reader-select"),
        )
        return ExcerptSelection.model_validate(output).model_dump()

    def write_findings(
        self, *, groups: tuple[dict[str, object], ...], prompt: str
    ) -> dict[str, object]:
        writer = self.model_client.with_structured_output(WrittenFindings)
        output = writer.invoke(
            [
                SystemMessage(content=prompt),
                HumanMessage(
                    content=json.dumps(
                        groups, ensure_ascii=False, separators=(",", ":")
                    )
                ),
            ],
            config=self._config("document-reader-write"),
        )
        return WrittenFindings.model_validate(output).model_dump()


__all__ = [
    "ExcerptSelection",
    "StructuredReaderProvider",
    "WrittenFindings",
    "build_openrouter_model",
]
