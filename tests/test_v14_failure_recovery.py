"""Failure evidence must survive without becoming a cache hit or answer support."""

import json

import msgspec
import pytest

from mast_retrieval.llm_cache import LLMResponseCache
from test_structured_call_audit_regressions import (
    RUNNER as r,
)
from test_structured_call_audit_regressions import (
    _call,
    _MemoryStore,
    _payload,
    _Provider,
    _response,
)


def test_invalid_judgment_keeps_quote_and_assumptions_without_support():
    bad = r.FactPayload(
        "F1",
        "A was founded in 1900.",
        "A was founded in 1900.",
        "P1",
        ("R1",),
        candidate_handle="A",
        candidate_disposition="support",
        basis="direct",
        assumptions=("A is the institution in the question.",),
        rationale="Identity uncertain.",
    )
    good = msgspec.structs.replace(bad, fact_id="F2", assumptions=(), basis="direct")
    forged = msgspec.structs.replace(
        bad, fact_id="F3", exact_quote="invented quotation"
    )
    payload = r.ExtractionPayload((bad, good, forged), ())
    args = dict(requirement_ids={"R1"}, passages={"P1": "A was founded in 1900."})
    with pytest.raises(ValueError):
        r._validate_extraction_payload(payload, **args)
    repaired = r._repair_extraction_payload(payload, **args)
    validated = r._validate_extraction_payload(repaired, **args)
    assert len(validated["facts"]) == 2
    assert repaired.facts[0].candidate_disposition == "support"
    assert repaired.facts[0].assumptions == bad.assumptions
    assert repaired.facts[0].basis == "inferred"
    assert repaired.facts[1] == good


def test_private_failure_capture_and_static_diagnostics(tmp_path):
    store = _MemoryStore()
    provider = _Provider([_response(_payload()), _response(_payload())])

    def invalid(_payload):
        raise ValueError("direct candidate disposition cannot have assumptions")

    token = r._STRUCTURED_FAILURE_DIR.set(tmp_path)
    try:
        with pytest.raises(r.ProviderResponseError) as error:
            _call(
                LLMResponseCache(store, namespace="test-v1"),
                provider,
                validator=invalid,
            )
    finally:
        r._STRUCTURED_FAILURE_DIR.reset(token)
    assert provider.calls == 2
    assert not store.objects  # Failed work is never reusable model output.
    diagnostics = error.value.attempt_diagnostics
    assert all(d.reason_code == "candidate_direct_has_assumptions" for d in diagnostics)
    assert all(d.validation_location for d in diagnostics)
    records = [json.loads(p.read_text()) for p in tmp_path.glob("*.json")]
    assert len(records) == 2
    assert all(row["request_sha256"] and row["content"] for row in records)


def test_fallback_failure_retains_its_own_rule(tmp_path):
    count = 0

    def invalid(_payload):
        nonlocal count
        count += 1
        raise ValueError(
            "candidate assumptions require rationale"
            if count == 3
            else "direct candidate disposition cannot have assumptions"
        )

    provider = _Provider([_response(_payload()), _response(_payload())])
    token = r._STRUCTURED_FAILURE_DIR.set(tmp_path)
    try:
        with pytest.raises(r.ProviderResponseError) as error:
            _call(
                LLMResponseCache(_MemoryStore(), namespace="test-v1"),
                provider,
                validator=invalid,
                domain_fallback=lambda payload: payload,
            )
    finally:
        r._STRUCTURED_FAILURE_DIR.reset(token)
    assert len(error.value.attempt_diagnostics) == 3
    assert (
        error.value.attempt_diagnostics[-1].reason_code
        == "candidate_assumptions_need_rationale"
    )
    r._checkpoint_failure(tmp_path / "finalization-failure.json", error.value)
    saved = json.loads((tmp_path / "finalization-failure.json").read_text())
    assert len(saved["attempt_diagnostics"]) == 3


def test_failure_capture_excludes_transport_secrets_and_is_bounded(tmp_path):
    token = r._STRUCTURED_FAILURE_DIR.set(tmp_path)
    try:
        r._capture_structured_rejection(
            response_name="test",
            body={
                "model": "test",
                "messages": [],
                "api_key": "SECRET",
                "headers": {"Authorization": "SECRET"},
            },
            raw={
                "secret": "SECRET",
                "choices": [{"message": {"content": "x" * 140000}}],
            },
            diagnostic=r.StructuredCallDiagnostic(
                1, "domain_validation", "domain_validation_failed"
            ),
        )
    finally:
        r._STRUCTURED_FAILURE_DIR.reset(token)
    raw = next(tmp_path.glob("*.json")).read_text()
    assert "SECRET" not in raw
    saved = json.loads(raw)
    assert saved["content_truncated"]
    assert len(saved["content"]) == 131072
    assert r._STRUCTURED_FAILURE_DIR.get() is None


def test_repair_preserves_numeric_rejection_despite_invalid_judgment():
    quote = "Synthetic College opened in 1854."
    fact = r.FactPayload(
        "F1",
        quote,
        quote,
        "P1",
        ("R1",),
        candidate_handle="Synthetic College",
        candidate_disposition="support",
        basis="direct",
        assumptions=("The college is the intended institution.",),
        rationale="Identity is unresolved.",
        numeric_interval=r.NumericIntervalPayload(
            "Synthetic College",
            "founded",
            1854,
            1854,
            "year",
            "F1",
            value=1854,
            constraint_id="N1",
        ),
    )
    args = dict(requirement_ids={"R1"}, passages={"P1": quote})
    repaired = r._repair_extraction_payload(r.ExtractionPayload((fact,), ()), **args)
    rows = r._validate_extraction_payload(repaired, **args)["facts"]
    constraint = r.NativeNumericConstraint(
        "N1",
        "founded between 1949 and 1959",
        "institution",
        "founded",
        1949,
        1959,
        "year",
    )
    assert repaired.facts[0].candidate_disposition == "support"
    assert repaired.facts[0].basis == "inferred"
    assert repaired.facts[0].numeric_interval == fact.numeric_interval
    assert len(r.numeric_constraint_violations(rows, (constraint,))) == 1
