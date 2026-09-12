import math

import msgspec
import pytest

from mast_retrieval.research.contracts import (
    ResearchCaseResult,
    ResearchRunResult,
    ResearchUsage,
    validate_case_result,
)


def test_result_contract_round_trips_as_json() -> None:
    usage = ResearchUsage(
        provider_calls=1,
        cache_hits=0,
        prompt_tokens=100,
        completion_tokens=10,
        latency_ms=250,
        cost_usd=0.01,
        searches=1,
        documents=5,
    )
    case = ResearchCaseResult(
        qid="en-1",
        answer="Exact answer",
        citations=("P001",),
        evidence_status="supported",
        unresolved_needs=(),
        searches=(),
        documents_read=(),
        usage=usage,
    )
    result = ResearchRunResult(
        schema="mast-research-result-v1",
        run_id="run-1",
        cases=(case,),
        usage=usage,
        frozen_manifest_sha256="a" * 64,
    )

    encoded = msgspec.json.encode(result)
    decoded = msgspec.json.decode(encoded, type=ResearchRunResult)

    assert decoded == result
    assert b"question" not in encoded


@pytest.mark.parametrize(
    "changes",
    [
        {"qid": ""},
        {"answer": "   "},
        {"citations": ("P001", "P001")},
        {"evidence_status": "unknown"},
    ],
)
def test_invalid_case_result_is_rejected(changes: dict[str, object]) -> None:
    values: dict[str, object] = {
        "qid": "en-1",
        "answer": "Exact answer",
        "citations": ("P001",),
        "evidence_status": "supported",
        "unresolved_needs": (),
        "searches": (),
        "documents_read": (),
        "usage": ResearchUsage(),
    }
    values.update(changes)
    case = ResearchCaseResult(**values)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        validate_case_result(case)


@pytest.mark.parametrize(
    "usage",
    [
        ResearchUsage(provider_calls=-1),
        ResearchUsage(cost_usd=math.inf),
    ],
)
def test_invalid_usage_is_rejected(usage: ResearchUsage) -> None:
    with pytest.raises(ValueError):
        usage.validate()
