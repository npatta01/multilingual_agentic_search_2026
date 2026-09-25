from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mast_retrieval.rag import CostBudget, CostCapExceeded
from mast_retrieval.research.config import QuerySelector
from mast_retrieval.research.contracts import SearchAudit
from mast_retrieval.research.queries import SelectedQuery
from mast_retrieval.research.raw_retrieval import RankedEvidence
from mast_retrieval.types import Passage, ScoredPassage

CANARY_PATH = Path(__file__).parents[1] / "scripts/run_multilingual_team_canary.py"
SPEC = importlib.util.spec_from_file_location("canary_budget_isolation", CANARY_PATH)
assert SPEC is not None and SPEC.loader is not None
CANARY = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CANARY
SPEC.loader.exec_module(CANARY)


def _sha(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode()).hexdigest()


def test_shared_budget_allows_unequal_case_spend_and_records_later_unstarted(
    tmp_path, monkeypatch
) -> None:
    qids = ("de-58", "hi-354")

    query_a = SelectedQuery("de-58", "de", "Question A", "a" * 64)
    query_b = SelectedQuery("hi-354", "hi", "Question B", "b" * 64)
    queries = (query_a, query_b)

    class FakeStore:
        namespace = "budget-test"

    class FakeRuntime:
        def sanitized_metrics(self):
            return {}

    monkeypatch.setattr(CANARY, "_configure_budget_prompts", lambda: None)
    monkeypatch.setattr(
        CANARY,
        "load_research_config",
        lambda _path: SimpleNamespace(queries=QuerySelector(None, ())),
    )
    monkeypatch.setattr(
        CANARY, "load_selected_queries", lambda _path, _selector: queries
    )
    monkeypatch.setattr(CANARY.ArtifactStore, "from_env", lambda: FakeStore())
    monkeypatch.setattr(CANARY, "LLMResponseCache", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        CANARY.fixed, "LocalFullCorpusRuntime", lambda **_kwargs: FakeRuntime()
    )

    class FakeRetriever:
        def search(self, query):
            return RankedEvidence(
                qid=query.qid,
                question_sha256=query.text_sha256,
                retrieved_docids=("D1",),
                passages=(),
                search_audit=SearchAudit(
                    query_sha256=query.text_sha256,
                    original_query=True,
                    candidate_documents=1,
                    candidate_passages=0,
                    retrieved_docids=("D1",),
                    latency_ms=1,
                ),
            )

    monkeypatch.setattr(CANARY, "SharedRetriever", lambda *_args: FakeRetriever())
    monkeypatch.setattr(CANARY, "_reader_bundle", lambda *_args: object())
    monkeypatch.setattr(CANARY, "_case_admission_reserve_usd", lambda *_args: 1.0)

    observed_budgets: list[CostBudget] = []

    def fake_run_case(query, *, budget, **_kwargs):
        observed_budgets.append(budget)
        spend = 1.10
        budget.ensure_call_allowed(spend)
        budget.charge(spend, reserved_cost_usd=spend)
        return CANARY.CanaryCase(
            query.qid,
            query.language,
            query.text_sha256,
            "supported",
            "answer",
            1,
            0,
            1,
            0,
            spend,
            0,
            0,
            None,
            {},
        )

    monkeypatch.setattr(CANARY, "run_case", fake_run_case)
    run_dir = tmp_path / "run"
    assert (
        CANARY.main(
            [
                "--queries",
                str(tmp_path / "queries.jsonl"),
                "--index-inputs",
                str(tmp_path / "index.json"),
                "--run-dir",
                str(run_dir),
                "--qids",
                *qids,
                "--max-cost-usd",
                "2.0",
            ]
        )
        == 2
    )

    assert len(observed_budgets) == 1
    assert observed_budgets[0].cap_usd == 2.0
    assert observed_budgets[0].spent_usd == 1.10
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["cost_usd"] == 1.10
    assert summary["budget"]["max_cost_usd"] == 2.0
    assert summary["budget"]["actual_cost_usd"] == 1.10
    assert summary["budget"]["case_actuals"] == {"de-58": 1.10, "hi-354": 0.0}
    assert summary["budget"]["case_admission_estimates"] == {
        "de-58": 1.0,
        "hi-354": 1.0,
    }
    assert summary["budget"]["unstarted_qids"] == ["hi-354"]
    assert summary["cases"][1]["evidence_status"] == "unstarted"
    assert summary["cases"][1]["stop_reason"] == "BudgetAdmissionDenied"
    assert summary["cases"][1]["searches"] == 1
    assert summary["cases"][1]["documents"] == 1
    assert summary["cases"][1]["provider_calls"] == 0
    assert summary["cases"][1]["cost_usd"] == 0.0


def test_preflight_reports_shared_aggregate_budget_without_case_caps(capsys) -> None:
    assert (
        CANARY.main(["--preflight", "--qids", "de-58", "hi-354", "--max-cost-usd", "2"])
        == 0
    )
    output = json.loads(capsys.readouterr().out)
    assert output["max_cost_usd"] == 2.0
    assert output["budget_scope"] == "shared_aggregate"
    assert "case_budget_allocations" not in output
    assert "finalization_reserve_per_case_usd" not in output
    assert output["case_admission_policy"] == (
        "native_search_then_exact_reader_plus_finalization_reserve"
    )


@pytest.mark.parametrize(
    "error_type", [CostCapExceeded, CANARY.budgeted.ResearchBudgetExhausted]
)
def test_lead_budget_denial_keeps_fallback_and_enters_coordinator(
    tmp_path, monkeypatch, error_type
):
    question = "Native question"
    query = SelectedQuery("de-58", "de", question, _sha(question))
    text = "Evidence"
    passage = Passage(
        passage_id="P1",
        docid="D1",
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=_sha(text),
    )
    ranked = RankedEvidence(
        qid=query.qid,
        question_sha256=query.text_sha256,
        retrieved_docids=("D1",),
        passages=(ScoredPassage(passage, 1.0),),
        search_audit=SearchAudit(
            query_sha256=query.text_sha256,
            original_query=True,
            candidate_documents=1,
            candidate_passages=1,
            retrieved_docids=("D1",),
            latency_ms=1,
        ),
    )
    retriever = SimpleNamespace(search=lambda _query: ranked)

    def failed_reader(*_args, **_kwargs):
        raise RuntimeError("invalid reader output")

    monkeypatch.setattr(CANARY, "generate_cached_reader", failed_reader)
    lead_denied = error_type(
        "research allowance exhausted; final answer budget protected",
        spent_usd=0.0,
        reserved_cost_usd=0.01,
    )
    monkeypatch.setattr(
        CANARY.budgeted,
        "_structured_call",
        lambda **_kwargs: (_ for _ in ()).throw(lead_denied),
    )
    dispatched: list[object] = []

    def fake_coordinator(_pool, **_kwargs):
        dispatched.append(True)
        raise RuntimeError("coordinator invoked")

    monkeypatch.setattr(CANARY.budgeted, "run_coordinated_qid", fake_coordinator)
    outcome = CANARY.run_case(
        query,
        config=SimpleNamespace(),
        retriever=retriever,
        cache=object(),
        provider_call=lambda _body: (_ for _ in ()).throw(
            AssertionError("provider should not be reached")
        ),
        budget=CostBudget(CANARY.budgeted._finalization_reserve() + 0.50),
        run_dir=tmp_path,
        document_search=lambda *_args, **_kwargs: (),
    )
    assert dispatched == [True]
    assert outcome.trace["lead_error"] == error_type.__name__
    assert outcome.stop_reason == "RuntimeError"
