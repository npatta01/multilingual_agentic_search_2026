import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from mast_retrieval.rag import Answer, GenerationRecord, GenerationResult
from mast_retrieval.research.config import load_research_config
from mast_retrieval.research.contracts import SearchAudit
from mast_retrieval.research.queries import SelectedQuery
from mast_retrieval.research.raw_retrieval import RankedEvidence
from mast_retrieval.research.runner import ResearchRunner
from mast_retrieval.types import Passage, ScoredPassage


def private_queries(tmp_path: Path, count: int = 1) -> Path:
    path = tmp_path / "queries.jsonl"
    rows = [
        {"qid": f"en-{index + 1}", "query": f"  private question {index + 1}?  "}
        for index in range(count)
    ]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def small_config(count: int = 1):  # type: ignore[no-untyped-def]
    config = load_research_config(Path("configs/research/native-control.toml"))
    return replace(
        config,
        queries=replace(
            config.queries,
            language=None,
            qids=tuple(f"en-{index + 1}" for index in range(count)),
        ),
        retrieval=replace(
            config.retrieval,
            candidate_documents=2,
            passages_per_document=1,
        ),
        reranking=replace(
            config.reranking,
            candidate_passages=2,
            answer_passages=2,
        ),
    )


def evidence(query: SelectedQuery) -> RankedEvidence:
    passages = []
    for index in range(2):
        text = f"evidence {query.qid} {index}"
        passage = Passage(
            passage_id=f"{query.qid}-p{index}",
            docid=f"{query.qid}-d{index}",
            ordinal=index,
            start_char=0,
            end_char=len(text),
            text=text,
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
        passages.append(ScoredPassage(passage, 1.0 - index / 10))
    docids = tuple(row.passage.docid for row in passages)
    return RankedEvidence(
        qid=query.qid,
        question_sha256=query.text_sha256,
        retrieved_docids=docids,
        passages=tuple(passages),
        search_audit=SearchAudit(
            query_sha256=query.text_sha256,
            original_query=True,
            candidate_documents=2,
            candidate_passages=2,
            retrieved_docids=docids,
            latency_ms=5,
        ),
    )


class RecordingRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: SelectedQuery) -> RankedEvidence:
        self.queries.append(query.text)
        return evidence(query)


class GroundedAnswerer:
    def __init__(self, *, fail_qid: str | None = None) -> None:
        self.qids: list[str] = []
        self.fail_qid = fail_qid

    def __call__(self, bundle, budget):  # type: ignore[no-untyped-def]
        self.qids.append(bundle.qid)
        if bundle.qid == self.fail_qid:
            raise RuntimeError("controlled provider failure")
        answer = Answer(
            exact_answer=f"answer for {bundle.qid}",
            explanation="supported by the first passage",
            cited_handles=("DOC_001",),
        )
        return GenerationResult(
            record=GenerationRecord(
                model_requested="openai/gpt-5.6-sol-20260709",
                model_returned="openai/gpt-5.6-sol",
                provider="OpenAI",
                latency_seconds=0.25,
                usage={
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "cost": 0.01,
                },
                answer=answer,
            ),
            cache_hit=False,
            repair_used=False,
            provider_calls=1,
            new_reported_cost_usd=0.01,
            l2_published=True,
        )


def runner(
    *, count: int = 1, answerer: GroundedAnswerer | None = None
) -> tuple[ResearchRunner, RecordingRetriever, GroundedAnswerer]:
    retriever = RecordingRetriever()
    resolved_answerer = answerer or GroundedAnswerer()
    return (
        ResearchRunner._with_adapters(
            config=small_config(count),
            retriever=retriever,
            answerer=resolved_answerer,
            cache_identity="test-cache-v1",
        ),
        retriever,
        resolved_answerer,
    )


def test_runner_searches_original_query_and_returns_validated_result(
    tmp_path: Path,
) -> None:
    research, retriever, _answerer = runner()
    query_source = private_queries(tmp_path)
    run_dir = tmp_path / "private-run"

    preflight = research.preflight(query_source=query_source, run_dir=run_dir)
    result = research.run(query_source=query_source, run_dir=run_dir)

    assert retriever.queries == ["  private question 1?  "]
    assert preflight.query_count == 1
    assert result.cases[0].answer == "answer for en-1"
    assert result.cases[0].citations == ("DOC_001",)
    assert result.cases[0].searches[0].original_query is True
    assert result.cases[0].evidence_status == "supported"


def test_preflight_contains_hashes_but_not_query_text(tmp_path: Path) -> None:
    research, _retriever, _answerer = runner()
    query_source = private_queries(tmp_path)
    run_dir = tmp_path / "private-run"

    first = research.preflight(query_source=query_source, run_dir=run_dir)
    frozen = (run_dir / "frozen.json").read_text(encoding="utf-8")
    summary = (run_dir / "preflight-summary.json").read_text(encoding="utf-8")

    assert first.query_count == 1
    assert hashlib.sha256(query_source.read_bytes()).hexdigest() in frozen
    assert "private question" not in frozen
    assert "private question" not in summary


def test_preflight_records_unavailable_when_git_executable_is_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_git(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise FileNotFoundError("git executable is absent")

    monkeypatch.setattr(
        "mast_retrieval.research.runner.subprocess.run",
        missing_git,
    )
    research, _retriever, _answerer = runner()
    query_source = private_queries(tmp_path)
    run_dir = tmp_path / "private-run"

    research.preflight(query_source=query_source, run_dir=run_dir)

    frozen = json.loads((run_dir / "frozen.json").read_text(encoding="utf-8"))
    assert frozen["git_revision"] == "unavailable"


def test_query_source_change_invalidates_preflight(tmp_path: Path) -> None:
    research, _retriever, _answerer = runner()
    query_source = private_queries(tmp_path)
    run_dir = tmp_path / "private-run"
    research.preflight(query_source=query_source, run_dir=run_dir)
    query_source.write_text(
        json.dumps({"qid": "en-1", "query": "changed private text"}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="matching preflight"):
        research.run(query_source=query_source, run_dir=run_dir)


def test_unknown_citation_is_rejected(tmp_path: Path) -> None:
    class InvalidAnswerer(GroundedAnswerer):
        def __call__(self, bundle, budget):  # type: ignore[no-untyped-def]
            result = super().__call__(bundle, budget)
            return replace(
                result,
                record=GenerationRecord(
                    model_requested=result.record.model_requested,
                    model_returned=result.record.model_returned,
                    provider=result.record.provider,
                    latency_seconds=result.record.latency_seconds,
                    usage=result.record.usage,
                    answer=Answer(
                        exact_answer=result.record.answer.exact_answer,
                        explanation=result.record.answer.explanation,
                        cited_handles=("UNKNOWN",),
                    ),
                ),
            )

    research, _retriever, _answerer = runner(answerer=InvalidAnswerer())
    query_source = private_queries(tmp_path)
    run_dir = tmp_path / "private-run"
    research.preflight(query_source=query_source, run_dir=run_dir)

    with pytest.raises(ValueError, match="unknown evidence handle"):
        research.run(query_source=query_source, run_dir=run_dir)


def test_resume_skips_validated_completed_case(tmp_path: Path) -> None:
    failing = GroundedAnswerer(fail_qid="en-2")
    research, first_retriever, _answerer = runner(count=2, answerer=failing)
    query_source = private_queries(tmp_path, count=2)
    run_dir = tmp_path / "private-run"
    research.preflight(query_source=query_source, run_dir=run_dir)

    with pytest.raises(RuntimeError, match="controlled provider failure"):
        research.run(query_source=query_source, run_dir=run_dir)
    first_case_bytes = (run_dir / "cases" / "en-1.json").read_bytes()

    resumed, second_retriever, second_answerer = runner(count=2)
    result = resumed.run(query_source=query_source, run_dir=run_dir)

    assert first_retriever.queries == [
        "  private question 1?  ",
        "  private question 2?  ",
    ]
    assert second_retriever.queries == ["  private question 2?  "]
    assert second_answerer.qids == ["en-2"]
    assert (run_dir / "cases" / "en-1.json").read_bytes() == first_case_bytes
    assert tuple(case.qid for case in result.cases) == ("en-1", "en-2")


def test_completed_run_replays_without_constructing_runtime_adapters(
    tmp_path: Path,
) -> None:
    first, _retriever, _answerer = runner()
    query_source = private_queries(tmp_path)
    run_dir = tmp_path / "private-run"
    first.preflight(query_source=query_source, run_dir=run_dir)
    expected = first.run(query_source=query_source, run_dir=run_dir)
    replay = ResearchRunner(
        config=small_config(),
        config_path=None,
        retriever=None,
        answerer=None,
        cache_identity="test-cache-v1",
    )

    actual = replay.run(query_source=query_source, run_dir=run_dir)

    assert actual == expected


def test_corrupt_completed_case_is_rejected(tmp_path: Path) -> None:
    research, _retriever, _answerer = runner()
    query_source = private_queries(tmp_path)
    run_dir = tmp_path / "private-run"
    research.preflight(query_source=query_source, run_dir=run_dir)
    research.run(query_source=query_source, run_dir=run_dir)
    (run_dir / "cases" / "en-1.json").write_text("{}", encoding="utf-8")

    resumed, _retriever, _answerer = runner()
    with pytest.raises(ValueError, match="case artifact failed validation"):
        resumed.run(query_source=query_source, run_dir=run_dir)
