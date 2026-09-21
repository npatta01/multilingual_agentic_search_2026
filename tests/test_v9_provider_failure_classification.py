from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest

from mast_retrieval import rag
from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.research import runner
from mast_retrieval.research.contracts import SearchAudit
from mast_retrieval.research.queries import SelectedQuery
from mast_retrieval.research.raw_retrieval import RankedEvidence
from mast_retrieval.types import Passage, ScoredPassage

_ROOT = Path(__file__).parents[1]
_CANARY_SPEC = importlib.util.spec_from_file_location(
    "multilingual_team_canary_v9_provider_failure_classification",
    _ROOT / "scripts/run_multilingual_team_canary.py",
)
assert _CANARY_SPEC is not None and _CANARY_SPEC.loader is not None
CANARY = importlib.util.module_from_spec(_CANARY_SPEC)
sys.modules[_CANARY_SPEC.name] = CANARY
_CANARY_SPEC.loader.exec_module(CANARY)


_SECRET = "raw-provider-body-secret"
_HEADER_SECRET = "raw-provider-header-secret"
_REQUEST = httpx.Request(
    "POST",
    runner.OPENROUTER_URL,
    headers={"Authorization": f"Bearer {_HEADER_SECRET}"},
)


class _MemoryStore:
    namespace = "test-v9-provider-failure"

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def read_validated(self, key: str, decoder: object) -> object | None:
        payload = self.objects.get(key)
        if payload is None:
            return None
        return decoder(payload)  # type: ignore[operator]

    def write(self, key: str, payload: bytes) -> bool:
        self.objects[key] = payload
        return True

    def evict_local(self, key: str) -> None:
        self.objects.pop(key, None)


def _ranked(query: SelectedQuery) -> RankedEvidence:
    text = "Evidence window."
    passage = Passage(
        passage_id="P1",
        docid="D1",
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )
    scored = ScoredPassage(passage, score=1.0)
    return RankedEvidence(
        qid=query.qid,
        question_sha256=query.text_sha256,
        retrieved_docids=("D1",),
        passages=(scored,),
        search_audit=SearchAudit(
            query_sha256=query.text_sha256,
            original_query=True,
            candidate_documents=1,
            candidate_passages=1,
            retrieved_docids=("D1",),
            latency_ms=1,
        ),
    )


def _failure_from_openrouter(
    monkeypatch: pytest.MonkeyPatch,
    outcome: object,
    *,
    api_key: str = "test-key",
) -> rag.ProviderCallFailure:
    monkeypatch.setenv("OPENROUTER_API_KEY", api_key)
    clock = iter((10.0, 10.125))
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(clock))
    dispatched: list[object] = []

    def post(*_args: object, **_kwargs: object) -> object:
        dispatched.append(True)
        if isinstance(outcome, BaseException):
            raise outcome
        assert isinstance(outcome, httpx.Response)
        return outcome

    monkeypatch.setattr(runner.httpx, "post", post)
    with pytest.raises(rag.ProviderCallFailure) as raised:
        runner._openrouter({"messages": [], "max_tokens": 1})
    failure = raised.value
    assert failure.dispatched is bool(dispatched)
    assert failure.elapsed_ms == 125
    assert _SECRET not in str(failure)
    assert _SECRET not in repr(failure)
    assert _HEADER_SECRET not in str(failure)
    assert _HEADER_SECRET not in repr(failure)
    assert "authorization" not in str(failure).casefold()
    return failure


@pytest.mark.parametrize(
    ("exception_type", "reason_code"),
    [
        (httpx.ReadTimeout, "timeout"),
        (httpx.ConnectError, "connection_error"),
    ],
)
def test_openrouter_classifies_network_failures_without_provider_text(
    monkeypatch: pytest.MonkeyPatch,
    exception_type: type[httpx.HTTPError],
    reason_code: str,
) -> None:
    failure = _failure_from_openrouter(
        monkeypatch,
        exception_type(_SECRET, request=_REQUEST),
    )

    assert failure.reason_code == reason_code
    assert failure.http_status is None
    assert failure.retryable is True


@pytest.mark.parametrize(
    ("status_code", "reason_code", "retryable"),
    [
        (408, "http_error", True),
        (429, "http_error", True),
        (500, "http_error", True),
        (502, "http_error", True),
        (503, "http_error", True),
        (504, "http_error", True),
        (401, "http_error", False),
        (403, "http_error", False),
    ],
)
def test_openrouter_classifies_http_status_with_numeric_status_and_retry_policy(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    reason_code: str,
    retryable: bool,
) -> None:
    response = httpx.Response(
        status_code,
        request=_REQUEST,
        content=json.dumps({"error": _SECRET}).encode(),
    )
    failure = _failure_from_openrouter(monkeypatch, response)

    assert failure.reason_code == reason_code
    assert type(failure.http_status) is int
    assert failure.http_status == status_code
    assert failure.retryable is retryable


def test_openrouter_missing_configuration_is_nonretryable_and_not_dispatched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(rag.ProviderCallFailure) as raised:
        runner._openrouter({"messages": [], "max_tokens": 1})

    failure = raised.value
    assert failure.reason_code == "configuration_error"
    assert failure.http_status is None
    assert failure.elapsed_ms == 0
    assert failure.dispatched is False
    assert failure.retryable is False
    assert _SECRET not in str(failure)
    assert _SECRET not in repr(failure)
    assert _HEADER_SECRET not in str(failure)
    assert _HEADER_SECRET not in repr(failure)


@pytest.mark.parametrize(
    ("response", "reason_code"),
    [
        (
            httpx.Response(
                200,
                request=_REQUEST,
                content=_SECRET.encode(),
            ),
            "invalid_json",
        ),
        (
            httpx.Response(
                200,
                request=_REQUEST,
                json=[_SECRET],
            ),
            "invalid_envelope",
        ),
    ],
)
def test_openrouter_classifies_malformed_success_bodies_safely(
    monkeypatch: pytest.MonkeyPatch,
    response: httpx.Response,
    reason_code: str,
) -> None:
    failure = _failure_from_openrouter(monkeypatch, response)

    assert failure.reason_code == reason_code
    assert failure.http_status is None
    assert failure.retryable is False


def test_counted_provider_usage_failure_is_fixed_and_dispatched() -> None:
    """Invalid usage must remain a response failure, not generic transport text."""

    usage_error = rag.ProviderCallFailure(
        reason_code="invalid_usage",
        http_status=None,
        elapsed_ms=125,
        dispatched=True,
        retryable=False,
    )

    assert usage_error.reason_code == "invalid_usage"
    assert usage_error.http_status is None
    assert usage_error.elapsed_ms == 125
    assert usage_error.dispatched is True
    assert usage_error.retryable is False
    assert _SECRET not in str(usage_error)
    assert _SECRET not in repr(usage_error)
    assert _HEADER_SECRET not in str(usage_error)
    assert _HEADER_SECRET not in repr(usage_error)


def test_canary_counted_provider_classifies_invalid_usage_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    query_text = "Welche Person erhielt den Preis?"
    query = SelectedQuery(
        "de-provider-failure",
        "de",
        query_text,
        hashlib.sha256(query_text.encode()).hexdigest(),
    )
    observed: list[rag.ProviderCallFailure] = []
    raw = {
        "model": CANARY.PINNED_MODEL,
        "provider": "OpenAI",
        "usage": {"cost": 0.001},
    }
    provider_body = {
        "max_tokens": 1,
        "messages": [],
        "response_format": {},
    }

    def transport(_body: object) -> tuple[dict[str, object], float]:
        return raw, 0.125

    def fake_reader(_source: object, **kwargs: object) -> object:
        provider_call = kwargs["provider_call"]
        assert callable(provider_call)
        with pytest.raises(rag.ProviderCallFailure) as raised:
            provider_call(provider_body)
        observed.append(raised.value)
        raise raised.value

    def stop_lead(**_kwargs: object) -> object:
        raise RuntimeError("stop after reader failure")

    monkeypatch.setattr(CANARY, "generate_cached_reader", fake_reader)
    monkeypatch.setattr(CANARY.budgeted, "_structured_call", stop_lead)
    outcome = CANARY.run_case(
        query,
        config=None,
        retriever=None,
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v9-provider-failure"),
        provider_call=transport,
        budget=CANARY.CostBudget(
            CANARY.budgeted._finalization_reserve() + 1.0
        ),
        run_dir=tmp_path,
        ranked=_ranked(query),
    )

    assert len(observed) == 1
    failure = observed[0]
    assert failure.reason_code == "invalid_usage"
    assert failure.http_status is None
    assert failure.elapsed_ms == 125
    assert failure.dispatched is True
    assert failure.retryable is False
    assert _SECRET not in str(failure)
    assert _SECRET not in repr(failure)
    assert _HEADER_SECRET not in str(failure)
    assert _HEADER_SECRET not in repr(failure)
    expected_reservation = CANARY.budgeted._maximum_request_cost_usd(provider_body)
    assert outcome.cost_usd == pytest.approx(expected_reservation)
    assert outcome.trace["provider_attempts"][0]["failure"]["reason_code"] == (
        "invalid_usage"
    )
    assert outcome.trace["provider_attempts"][0]["failure"]["elapsed_ms"] == 125
    assert outcome.trace["provider_attempts"][0]["failure"]["dispatched"] is True


@pytest.mark.parametrize(
    "failure",
    [
        rag.ProviderCallFailure(
            reason_code="configuration_error",
            http_status=None,
            elapsed_ms=0,
            dispatched=False,
            retryable=False,
        ),
        rag.ProviderCallFailure(
            reason_code="http_error",
            http_status=401,
            elapsed_ms=125,
            dispatched=True,
            retryable=False,
        ),
        rag.ProviderCallFailure(
            reason_code="http_error",
            http_status=403,
            elapsed_ms=125,
            dispatched=True,
            retryable=False,
        ),
    ],
)
def test_canary_auth_failure_stops_before_lead(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: rag.ProviderCallFailure,
) -> None:
    query_text = "Welche Person erhielt den Preis?"
    query = SelectedQuery(
        "de-provider-auth",
        "de",
        query_text,
        hashlib.sha256(query_text.encode()).hexdigest(),
    )
    provider_body = {
        "max_tokens": 1,
        "messages": [],
        "response_format": {},
    }
    lead_calls: list[object] = []

    def fake_reader(_source: object, **kwargs: object) -> object:
        provider_call = kwargs["provider_call"]
        assert callable(provider_call)
        try:
            provider_call(provider_body)
        except rag.ProviderCallFailure as caught:
            raise RuntimeError("reader wrapper") from caught
        raise AssertionError("provider failure should stop reader")

    def forbidden_lead(**_kwargs: object) -> object:
        lead_calls.append(True)
        raise AssertionError("configuration failure must not dispatch lead")

    def transport(_body: object) -> tuple[dict[str, object], float]:
        raise failure

    monkeypatch.setattr(CANARY, "generate_cached_reader", fake_reader)
    monkeypatch.setattr(CANARY.budgeted, "_structured_call", forbidden_lead)
    outcome = CANARY.run_case(
        query,
        config=None,
        retriever=None,
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v9-provider-failure"),
        provider_call=transport,
        budget=CANARY.CostBudget(
            CANARY.budgeted._finalization_reserve() + 1.0
        ),
        run_dir=tmp_path,
        ranked=_ranked(query),
    )

    assert not lead_calls
    assert outcome.stop_reason == "ProviderConfigurationError"
    assert outcome.trace["coordinator"] == {"status": "not_dispatched"}
