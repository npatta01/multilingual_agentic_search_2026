"""Public, redacted-error OpenRouter transport used by live runners."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from typing import Any

import httpx

from mast_retrieval.provider_failure import ProviderCallFailure

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
class OpenRouterCallFailure(ProviderCallFailure):
    """OpenRouter transport failure with redacted, allowlisted metadata."""


def call_openrouter(body: Mapping[str, Any]) -> tuple[dict[str, Any], float]:
    """Make one bounded non-streaming OpenRouter request.

    The transport deliberately exposes only typed failure metadata. Provider
    response bodies and exception text are never copied into committed logs.
    """

    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise OpenRouterCallFailure(
            reason_code="configuration_error",
            http_status=None,
            elapsed_ms=0,
            dispatched=False,
            retryable=False,
        )
    started = time.monotonic()
    try:
        response = httpx.post(
            OPENROUTER_URL,
            json=dict(body),
            headers={
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer": "https://mast-benchmark.github.io/",
                "X-Title": "MAST 2026 private thin-controller canary",
            },
            timeout=120,
        )
        response.raise_for_status()
        value = response.json()
    except httpx.TimeoutException:
        raise OpenRouterCallFailure(
            reason_code="timeout",
            http_status=None,
            elapsed_ms=max(0, round((time.monotonic() - started) * 1000)),
            dispatched=True,
            retryable=True,
        ) from None
    except httpx.ConnectError:
        raise OpenRouterCallFailure(
            reason_code="connection_error",
            http_status=None,
            elapsed_ms=max(0, round((time.monotonic() - started) * 1000)),
            dispatched=True,
            retryable=True,
        ) from None
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise OpenRouterCallFailure(
            reason_code="http_error",
            http_status=status if type(status) is int else None,
            elapsed_ms=max(0, round((time.monotonic() - started) * 1000)),
            dispatched=True,
            retryable=status in {408, 429, 500, 502, 503, 504},
        ) from None
    except httpx.NetworkError:
        raise OpenRouterCallFailure(
            reason_code="connection_error",
            http_status=None,
            elapsed_ms=max(0, round((time.monotonic() - started) * 1000)),
            dispatched=True,
            retryable=True,
        ) from None
    except httpx.RemoteProtocolError:
        raise OpenRouterCallFailure(
            reason_code="connection_error",
            http_status=None,
            elapsed_ms=max(0, round((time.monotonic() - started) * 1000)),
            dispatched=True,
            retryable=True,
        ) from None
    except httpx.HTTPError:
        raise OpenRouterCallFailure(
            reason_code="transport_error",
            http_status=None,
            elapsed_ms=max(0, round((time.monotonic() - started) * 1000)),
            dispatched=True,
            retryable=False,
        ) from None
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise OpenRouterCallFailure(
            reason_code="invalid_json",
            http_status=None,
            elapsed_ms=max(0, round((time.monotonic() - started) * 1000)),
            dispatched=True,
            retryable=False,
        ) from None
    if not isinstance(value, dict):
        raise OpenRouterCallFailure(
            reason_code="invalid_envelope",
            http_status=None,
            elapsed_ms=max(0, round((time.monotonic() - started) * 1000)),
            dispatched=True,
            retryable=False,
        )
    return value, time.monotonic() - started


__all__ = ["OPENROUTER_URL", "OpenRouterCallFailure", "call_openrouter"]
