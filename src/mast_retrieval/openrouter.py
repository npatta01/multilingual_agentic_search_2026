"""Public, redacted-error OpenRouter transport used by live runners."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from typing import Any

import httpx

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_PROVIDER_FAILURE_CODES = frozenset(
    {
        "timeout",
        "connection_error",
        "http_error",
        "invalid_json",
        "invalid_envelope",
        "configuration_error",
        "transport_error",
    }
)
_RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


class OpenRouterCallFailure(RuntimeError):
    """Redacted transport metadata independent of the research domain model."""

    def __init__(
        self,
        *,
        reason_code: str,
        http_status: int | None,
        elapsed_ms: int,
        dispatched: bool,
        retryable: bool,
    ) -> None:
        if reason_code not in _PROVIDER_FAILURE_CODES:
            raise ValueError("provider failure reason code is not allowlisted")
        if http_status is not None and (
            type(http_status) is not int or http_status < 100 or http_status > 599
        ):
            raise ValueError("provider failure HTTP status is invalid")
        if reason_code != "http_error" and http_status is not None:
            raise ValueError("non-HTTP provider failure cannot carry HTTP status")
        if type(elapsed_ms) is not int or elapsed_ms < 0:
            raise ValueError("provider failure elapsed time is invalid")
        if type(dispatched) is not bool or type(retryable) is not bool:
            raise ValueError("provider failure flags are invalid")
        expected_retryable = reason_code in {"timeout", "connection_error"}
        if reason_code == "http_error":
            expected_retryable = http_status in _RETRYABLE_HTTP_STATUSES
        if retryable is not expected_retryable:
            raise ValueError("provider failure retry policy is invalid")
        super().__init__("provider call failed")
        self.reason_code = reason_code
        self.http_status = http_status
        self.elapsed_ms = elapsed_ms
        self.dispatched = dispatched
        self.retryable = retryable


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
