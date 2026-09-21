"""Explicit abstention is a typed outcome, not a malformed factual answer."""

import pytest

from test_budgeted_subresearcher_trial import RUNNER as r
from test_budgeted_subresearcher_trial import _MemoryStore
from test_v15_final_audit_flow import Provider, reply, run


@pytest.mark.parametrize("value", ["", "   "])
def test_empty_abstention_finishes_and_replays_without_provider(tmp_path, value):
    class AbstainingProvider(Provider):
        def __call__(self, body):
            stage = body["response_format"]["json_schema"]["name"]
            if stage == "coordinated_final_answer_v3":
                self.calls.append(stage)
                return reply(
                    {
                        "answer": value,
                        "answer_kind": "insufficient_evidence",
                        "cited_fact_ids": [],
                        "candidate_handles": [],
                        "answer_candidate_handle": None,
                        "assumptions": ["Candidate identity is unresolved."],
                    }
                )
            return super().__call__(body)

    store = _MemoryStore()
    provider = AbstainingProvider()
    first = run(tmp_path / "first", provider, store=store)
    assert first.stop_reason is None
    assert first.answer.answer == "Insufficient evidence."
    assert first.answer.cited_fact_ids == ()
    assert first.answer.evidence_status == "best_effort"
    assert any("Candidate identity" in x for x in first.answer.unresolved)
    assert provider.calls.count("coordinated_final_answer_v3") == 1

    def forbidden(_body):
        raise AssertionError("cache replay dispatched a provider request")

    second = run(tmp_path / "second", forbidden, store=store)
    assert second.answer.answer == first.answer.answer
    assert second.usage.provider_calls == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"answer_kind": "answer"},
        {"answer_kind": "insufficient_evidence", "cited_fact_ids": ("F1",)},
        {"answer_kind": "insufficient_evidence", "candidate_handles": ("A",)},
        {"answer_kind": "insufficient_evidence", "answer_candidate_handle": "A"},
    ],
)
def test_empty_text_does_not_bypass_factual_or_abstention_contract(kwargs):
    with pytest.raises(ValueError):
        r._validate_coordinated_answer_payload(
            r.CoordinatedAnswerPayload(
                **{"answer": "", "cited_fact_ids": (), **kwargs}
            ),
            allowed_fact_ids={"F1"},
            ledger_support_ids={"F1"},
            citation_required=True,
        )


@pytest.mark.parametrize("minimal", [False, True])
def test_capacity_abstention_does_not_dispatch_final_or_audit(
    tmp_path, monkeypatch, minimal
):
    import json

    original = r._coordinated_final_prompt

    def capacity_prompt(**kwargs):
        view = {} if minimal else json.loads(original(**kwargs))
        view["capacity_abstention"] = {
            "reason": "The complete evidence bundle exceeds the bounded input."
        }
        return json.dumps(view)

    monkeypatch.setattr(r, "_coordinated_final_prompt", capacity_prompt)
    provider = Provider()
    result = run(tmp_path, provider)
    assert result.stop_reason is None
    assert result.answer.evidence_status == "best_effort"
    assert result.answer.cited_fact_ids == ()
    assert provider.calls == ["coordinator_plan_v2"]
    assert any("bundle exceeds" in value for value in result.answer.unresolved)
    assert (tmp_path / "finalization-capacity.json").exists()
