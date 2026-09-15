from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from mast_retrieval.question_aware_reader import (
    READER_RECORD_SCHEMA,
    ReaderFact,
    ReaderGenerationResult,
    ReaderOutputInvalid,
    ReaderRecord,
    ReaderSpan,
    source_packet_sha256,
)
from mast_retrieval.rag import (
    Answer,
    CostBudget,
    EvidenceBundle,
    GenerationRecord,
    GenerationResult,
)
from mast_retrieval.research.config import load_research_config
from mast_retrieval.research.contracts import SearchAudit
from mast_retrieval.research.queries import SelectedQuery
from mast_retrieval.research.raw_retrieval import RankedEvidence
from mast_retrieval.research.runner import ResearchRunner
from mast_retrieval.types import Passage, ScoredPassage


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ranked(query: SelectedQuery) -> RankedEvidence:
    rows = []
    for index in range(1, 51):
        text = f"Exact ranked passage {index}."
        rows.append(
            ScoredPassage(
                Passage(
                    passage_id=f"p-{index}",
                    docid=f"d-{index}",
                    ordinal=0,
                    start_char=0,
                    end_char=len(text),
                    text=text,
                    text_sha256=_sha(text),
                ),
                1.0 / index,
            )
        )
    docids = tuple(row.passage.docid for row in rows)
    return RankedEvidence(
        qid=query.qid,
        question_sha256=query.text_sha256,
        retrieved_docids=docids,
        passages=tuple(rows),
        search_audit=SearchAudit(
            query_sha256=query.text_sha256,
            original_query=True,
            candidate_documents=500,
            candidate_passages=500,
            retrieved_docids=docids,
            latency_ms=5,
        ),
    )


class _Retriever:
    def search(self, query: SelectedQuery) -> RankedEvidence:
        return _ranked(query)


class _Reader:
    def __init__(self) -> None:
        self.inputs: list[EvidenceBundle] = []

    def __call__(
        self, bundle: EvidenceBundle, _budget: CostBudget
    ) -> ReaderGenerationResult:
        self.inputs.append(bundle)
        source = bundle.passages[0]
        quote = source.text
        record = ReaderRecord(
            schema=READER_RECORD_SCHEMA,
            qid=bundle.qid,
            question_sha256=bundle.question_sha256,
            source_packet_sha256=source_packet_sha256(bundle),
            model_requested="openai/gpt-5.6-luna-20260709",
            model_returned="openai/gpt-5.6-luna-20260709",
            provider="OpenAI",
            latency_seconds=0.2,
            usage={"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.01},
            reading_scope="packet",
            status="ok",
            facts=(
                ReaderFact(
                    evidence_id="F001",
                    text="The first ranked passage contains the answer.",
                    spans=(
                        ReaderSpan(
                            source_docid=source.docid,
                            source_passage_id=source.passage_id,
                            source_text_sha256=source.text_sha256,
                            start_char=0,
                            end_char=len(quote),
                            exact_quote=quote,
                        ),
                    ),
                ),
            ),
            unresolved_needs=(),
        )
        return ReaderGenerationResult(
            record=record,
            cache_hit=False,
            repair_used=False,
            provider_calls=1,
            new_reported_cost_usd=0.01,
            l2_published=True,
            new_prompt_tokens=100,
            new_completion_tokens=20,
            new_latency_seconds=0.2,
        )


class _Answerer:
    def __init__(self) -> None:
        self.inputs: list[EvidenceBundle] = []

    def __call__(self, bundle: EvidenceBundle, _budget: CostBudget) -> GenerationResult:
        self.inputs.append(bundle)
        return GenerationResult(
            record=GenerationRecord(
                model_requested="openai/gpt-5.6-luna-20260709",
                model_returned="openai/gpt-5.6-luna-20260709",
                provider="OpenAI",
                latency_seconds=0.1,
                usage={"prompt_tokens": 50, "completion_tokens": 10, "cost": 0.002},
                answer=Answer(
                    exact_answer="answer",
                    explanation="The reader fact supplies it.",
                    cited_handles=("READER_001",),
                ),
            ),
            cache_hit=False,
            repair_used=False,
            provider_calls=1,
            new_reported_cost_usd=0.002,
            l2_published=True,
        )


class _RawAnswerer(_Answerer):
    def __call__(self, bundle: EvidenceBundle, _budget: CostBudget) -> GenerationResult:
        self.inputs.append(bundle)
        return GenerationResult(
            record=GenerationRecord(
                model_requested="openai/gpt-5.6-luna-20260709",
                model_returned="openai/gpt-5.6-luna",
                provider="OpenAI",
                latency_seconds=0.1,
                usage={"prompt_tokens": 50, "completion_tokens": 10, "cost": 0.002},
                answer=Answer(
                    exact_answer="best supported answer",
                    explanation="The highest-ranked raw passage supplies it.",
                    cited_handles=("DOC_001",),
                ),
            ),
            cache_hit=False,
            repair_used=False,
            provider_calls=1,
            new_reported_cost_usd=0.002,
            l2_published=True,
        )


class _FallbackAnswerer(_Answerer):
    def __call__(self, bundle: EvidenceBundle, _budget: CostBudget) -> GenerationResult:
        result = super().__call__(bundle, _budget)
        return replace(
            result,
            repair_used=True,
            provider_calls=2,
            fallback_reason="unknown_citation_handle",
        )


class _InvalidReader:
    def __call__(
        self, _bundle: EvidenceBundle, _budget: CostBudget
    ) -> ReaderGenerationResult:
        raise ReaderOutputInvalid(
            provider_calls=2,
            reported_cost_usd=0.02,
            prompt_tokens=200,
            completion_tokens=40,
            latency_seconds=0.4,
            validation_errors=("exact_quote_not_found: match_count=0",),
        )


def test_v1_reads_all_fifty_passages_once_then_calls_luna_ag_once() -> None:
    config = load_research_config(Path("configs/research/luna-baseline-canary.toml"))
    reader = _Reader()
    answerer = _Answerer()
    runner = ResearchRunner._with_adapters(
        config=config,
        retriever=_Retriever(),
        reader=reader,
        answerer=answerer,
        cache_identity="test-cache",
    )
    question = "Welche Person war beteiligt?"
    query = SelectedQuery("de-58", "de", question, _sha(question))

    result, audit, submission = runner._run_case(
        query=query,
        retriever=_Retriever(),
        reader=reader,
        answerer=answerer,
        budget=CostBudget(10),
    )

    assert len(reader.inputs) == 1
    assert len(reader.inputs[0].passages) == 50
    assert len(answerer.inputs) == 1
    assert tuple(row.handle for row in answerer.inputs[0].passages) == ("READER_001",)
    assert result.usage.provider_calls == 2
    assert audit is not None
    assert audit["input_passage_count"] == 50
    assert audit["request_bytes"] <= audit["request_byte_budget"]
    assert submission["tool_call_counts"] == {"search": 1}


def test_v1_run_writes_and_replays_reader_audit_and_submission(
    tmp_path: Path,
) -> None:
    config = load_research_config(Path("configs/research/luna-baseline-canary.toml"))
    config = replace(
        config,
        queries=replace(config.queries, qids=("de-58",)),
    )
    reader = _Reader()
    answerer = _Answerer()
    research = ResearchRunner._with_adapters(
        config=config,
        retriever=_Retriever(),
        reader=reader,
        answerer=answerer,
        cache_identity="test-cache",
    )
    question = "Welche Person war beteiligt?"
    query_source = tmp_path / "queries.jsonl"
    query_source.write_text(
        json.dumps({"qid": "de-58", "query": question}) + "\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "private-run"

    research.preflight(query_source=query_source, run_dir=run_dir)
    expected = research.run(query_source=query_source, run_dir=run_dir)

    envelope = json.loads(
        (run_dir / "cases" / "de-58.json").read_text(encoding="utf-8")
    )
    assert envelope["reader_audit"]["input_passage_count"] == 50
    assert envelope["reader_audit"]["reader_usage"]["provider_calls"] == 1
    assert envelope["reader_audit"]["answer_usage"]["provider_calls"] == 1
    submission_lines = (
        run_dir / "submission-files" / "de.jsonl"
    ).read_text(encoding="utf-8").splitlines()
    assert len(submission_lines) == 1
    assert json.loads(submission_lines[0])["query_id"] == "de-58"

    replay = ResearchRunner(
        config=config,
        config_path=None,
        retriever=None,
        reader=None,
        answerer=None,
        cache_identity="test-cache",
    )
    assert replay.run(query_source=query_source, run_dir=run_dir) == expected
    assert len(reader.inputs) == 1
    assert len(answerer.inputs) == 1


def test_v1_persists_forced_answer_fallback_reason(tmp_path: Path) -> None:
    config = load_research_config(Path("configs/research/luna-baseline-canary.toml"))
    config = replace(config, queries=replace(config.queries, qids=("de-58",)))
    answerer = _FallbackAnswerer()
    research = ResearchRunner._with_adapters(
        config=config,
        retriever=_Retriever(),
        reader=_Reader(),
        answerer=answerer,
        cache_identity="test-cache",
    )
    question = "Welche Person war beteiligt?"
    query_source = tmp_path / "queries.jsonl"
    query_source.write_text(
        json.dumps({"qid": "de-58", "query": question}) + "\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "private-run"

    research.preflight(query_source=query_source, run_dir=run_dir)
    research.run(query_source=query_source, run_dir=run_dir)

    envelope = json.loads(
        (run_dir / "cases" / "de-58.json").read_text(encoding="utf-8")
    )
    assert (
        envelope["reader_audit"]["answer_fallback_reason"]
        == "unknown_citation_handle"
    )
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["answer_fallback_count"] == 1

    replay = ResearchRunner(
        config=config,
        config_path=None,
        retriever=None,
        reader=None,
        answerer=None,
        cache_identity="test-cache",
    )
    replay.run(query_source=query_source, run_dir=run_dir)


def test_v1_uses_audited_raw_fallback_after_two_invalid_reader_outputs(
    tmp_path: Path,
) -> None:
    config = load_research_config(Path("configs/research/luna-baseline-canary.toml"))
    answerer = _RawAnswerer()
    research = ResearchRunner._with_adapters(
        config=config,
        retriever=_Retriever(),
        reader=_InvalidReader(),
        answerer=answerer,
        cache_identity="test-cache",
    )
    question = "Welche Person war beteiligt?"
    query = SelectedQuery("de-58", "de", question, _sha(question))

    result, audit, submission = research._run_case(
        query=query,
        retriever=_Retriever(),
        reader=_InvalidReader(),
        answerer=answerer,
        budget=CostBudget(10),
    )

    assert len(answerer.inputs) == 1
    assert len(answerer.inputs[0].passages) == 50
    assert answerer.inputs[0].passages[0].handle == "DOC_001"
    assert result.answer == "best supported answer"
    assert result.usage.provider_calls == 3
    assert result.usage.cost_usd == 0.022
    assert audit is not None
    assert audit["reader_outcome"] == "invalid_output_raw_fallback"
    assert audit["reader_record"] is None
    assert audit["validation_errors"] == [
        "exact_quote_not_found: match_count=0"
    ]
    assert submission["tool_call_counts"] == {"search": 1}

    case_path = tmp_path / "de-58.json"
    research._write_case(
        case_path,
        result,
        reader_audit=audit,
        submission=submission,
    )
    replayed, replayed_audit, replayed_submission = research._read_case(
        case_path,
        config=config,
    )
    assert replayed == result
    assert replayed_audit is not None
    assert replayed_audit["reader_outcome"] == "invalid_output_raw_fallback"
    assert replayed_audit["source_packet_sha256"] == audit["source_packet_sha256"]
    assert replayed_submission == submission
