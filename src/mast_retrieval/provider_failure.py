"""Safe provider-failure metadata shared by transports and controllers."""

from __future__ import annotations

_PROVIDER_FAILURE_CODES = frozenset(
    {
        "timeout",
        "connection_error",
        "http_error",
        "invalid_json",
        "invalid_envelope",
        "invalid_usage",
        "configuration_error",
        "transport_error",
    }
)
_RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


class ProviderCallFailure(RuntimeError):
    """Redacted, typed metadata for one provider call that cannot continue."""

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


__all__ = ["ProviderCallFailure"]
