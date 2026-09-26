"""OpenRouter model construction and structured isolated-reader calls."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError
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
        # Retries happen at the harness boundary so every attempt is traced and
        # counted against the case model-call budget.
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


def retryable_provider_error(error: Exception) -> bool:
    """Return whether a provider failure is safe to retry once."""

    if isinstance(error, (APIConnectionError, APITimeoutError, RateLimitError)):
        return True
    return isinstance(error, APIStatusError) and error.status_code >= 500


def invoke_with_provider_retry[T](call: Callable[[], T]) -> T:
    """Run a structured synchronous call with one visible transient retry."""

    try:
        return call()
    except Exception as error:
        if not retryable_provider_error(error):
            raise
        time.sleep(1)
        return call()


async def ainvoke_with_provider_retry[T](call: Callable[[], Awaitable[T]]) -> T:
    """Run a structured asynchronous call with one visible transient retry."""

    try:
        return await call()
    except Exception as error:
        if not retryable_provider_error(error):
            raise
        await asyncio.sleep(1)
        return await call()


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
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(
                content=f"Focused question:\n{question}\n\nSource text:\n{source}"
            ),
        ]
        output = invoke_with_provider_retry(
            lambda: selector.invoke(
                messages,
                config=self._config("document-reader-select"),
            )
        )
        return ExcerptSelection.model_validate(output).model_dump()

    def write_findings(
        self, *, groups: tuple[dict[str, object], ...], prompt: str
    ) -> dict[str, object]:
        writer = self.model_client.with_structured_output(WrittenFindings)
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(
                content=json.dumps(groups, ensure_ascii=False, separators=(",", ":"))
            ),
        ]
        output = invoke_with_provider_retry(
            lambda: writer.invoke(
                messages,
                config=self._config("document-reader-write"),
            )
        )
        return WrittenFindings.model_validate(output).model_dump()


__all__ = [
    "ExcerptSelection",
    "StructuredReaderProvider",
    "WrittenFindings",
    "ainvoke_with_provider_retry",
    "build_openrouter_model",
    "invoke_with_provider_retry",
    "retryable_provider_error",
]
