from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from mast_retrieval.types import Passage, RankedDocument, ScoredPassage

RUNNER_PATH = Path(__file__).parents[1] / "scripts/run_fixed500_english_regression.py"
SPEC = importlib.util.spec_from_file_location("fixed500_english_runner", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)


class RecordingReranker:
    model_id = "test/reranker"
    model_revision = "1" * 40
    tokenizer_revision = "2" * 40

    def __init__(self) -> None:
        self.passages: list[tuple[Passage, ...]] = []

    def score_pairs(self, _query: str, passages: tuple[Passage, ...]) -> np.ndarray:
        self.passages.append(passages)
        return np.arange(len(passages), dtype=np.float32)


def _passage(index: int, docid: str | None = None) -> Passage:
    text = f"private passage {index}"
    return Passage(
        passage_id=f"P{index:04d}",
        docid=docid or f"D{index:04d}",
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


def _pool() -> object:
    return RUNNER.BUDGET.CachedPassagePool(
        qid="en-1",
        question="private original question",
        question_sha256=hashlib.sha256(b"private original question").hexdigest(),
        original_query_verified=True,
        passages=(),
        original_fact_ids=(),
        original_documents=("D0000",),
        original_facts=(),
        original_requirements=(
            RUNNER.BUDGET.OriginalRequirement("R1", "Find the missing fact."),
        ),
    )


def _write_original_bundle(path: Path, query_hashes: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    candidates = [
        {
            "rank": index + 1,
            "score": float(100 - index),
            "passage": RUNNER._passage_payload(_passage(index)),
        }
        for index in range(100)
    ]
    path.write_text(
        json.dumps(
            {
                "schema": RUNNER.ORIGINAL_TOP100_SCHEMA,
                "status": "prepared",
                "items": [
                    {
                        "qid": qid,
                        "query_sha256": query_sha256,
                        "candidates": candidates,
                    }
                    for qid, query_sha256 in query_hashes.items()
                ],
            }
        ),
        encoding="utf-8",
    )


def test_document_search_reranks_500_and_checkpoints_private_documents(
    tmp_path: Path,
) -> None:
    candidates = tuple(
        ScoredPassage(_passage(index), float(1_000 - index)) for index in range(501)
    )
    reranker = RecordingReranker()
    requested_docids: list[set[str]] = []

    def load_documents(docids: set[str]) -> dict[str, tuple[Passage, ...]]:
        requested_docids.append(set(docids))
        return {
            docid: (_passage(int(docid.removeprefix("D")), docid),) for docid in docids
        }

    search = RUNNER.Fixed500DocumentSearch(
        run_dir=tmp_path / "private-run",
        dense_candidates=lambda _query: candidates,
        reranker=reranker,
        document_passages=load_documents,
    )

    documents = search(
        _pool(),
        "focused query",
        seen_docids={"D0000"},
        limit=5,
    )

    assert len(reranker.passages) == 1
    assert len(reranker.passages[0]) == 500
    assert [row.docid for row in documents] == [
        "D0499",
        "D0498",
        "D0497",
        "D0496",
        "D0495",
    ]
    assert requested_docids == [{row.docid for row in documents}]
    checkpoint = json.loads(
        (tmp_path / "private-run/en-1/search-01/documents.json").read_text()
    )
    assert checkpoint["candidate_count"] == 500
    assert checkpoint["query_sha256"] == hashlib.sha256(b"focused query").hexdigest()
    assert len(checkpoint["ranked_candidates"]) == 500
    assert [row["reranker_rank"] for row in checkpoint["ranked_candidates"]] == list(
        range(1, 501)
    )
    assert {row["passage_id"] for row in checkpoint["ranked_candidates"]} == {
        f"P{index:04d}" for index in range(500)
    }
    selected_docids = {row.docid for row in documents}
    assert {
        row["docid"]
        for row in checkpoint["ranked_candidates"]
        if row["selected_document"]
    } == selected_docids
    assert all(
        row["seen_document"] == (row["docid"] == "D0000")
        for row in checkpoint["ranked_candidates"]
    )
    assert all(
        set(row)
        == {
            "passage_id",
            "docid",
            "dense_rank",
            "dense_score",
            "reranker_rank",
            "reranker_score",
            "seen_document",
            "selected_document",
        }
        for row in checkpoint["ranked_candidates"]
    )
    assert "focused query" not in json.dumps(checkpoint)
    assert "private original question" not in json.dumps(checkpoint)


def test_staged_search_includes_original_top100_then_dense_fill_per_assignment(
    tmp_path: Path,
) -> None:
    original = tuple(
        ScoredPassage(_passage(index), float(100 - index)) for index in range(100)
    )
    dense = tuple(
        ScoredPassage(_passage(index), float(1_000 - index)) for index in range(50, 551)
    )
    reranker = RecordingReranker()
    search = RUNNER.StagedCandidateDocumentSearch(
        run_dir=tmp_path / "private-run",
        candidate_identity="test-freeze-1",
        policy="raw_then_dense",
        original_candidates=lambda _qid: original,
        dense_candidates=lambda _query: dense,
        lexical_candidates=None,
        reranker=reranker,
        document_passages=lambda docids: {
            docid: (_passage(int(docid.removeprefix("D")), docid),) for docid in docids
        },
    )
    assignment = RUNNER.BUDGET.AssignmentPlan("A1", ("R1",), "need", "query")
    search.begin_assignment(_pool(), assignment)

    search(_pool(), "focused query", seen_docids={"D0000"}, limit=5)
    search(_pool(), "reflected query", seen_docids={"D0000"}, limit=5)

    first_ids = {row.passage_id for row in reranker.passages[0]}
    second_ids = {row.passage_id for row in reranker.passages[1]}
    assert len(reranker.passages[0]) == 500
    assert {row.passage.passage_id for row in original} <= first_ids
    assert len(reranker.passages[1]) == 500
    assert "P0000" not in second_ids
    assert second_ids == {f"P{index:04d}" for index in range(50, 550)}

    search.begin_assignment(
        _pool(),
        RUNNER.BUDGET.AssignmentPlan("A2", ("R1",), "new need", "new query"),
    )
    search(_pool(), "new focused query", seen_docids={"D0000"}, limit=5)
    third_ids = {row.passage_id for row in reranker.passages[2]}
    assert {row.passage.passage_id for row in original} <= third_ids


def test_hybrid_fallback_uses_rrf_union_and_keeps_exactly_500_passages(
    tmp_path: Path,
) -> None:
    original = tuple(
        ScoredPassage(_passage(index), float(100 - index)) for index in range(100)
    )
    dense = tuple(
        ScoredPassage(_passage(index), float(1_000 - index)) for index in range(500)
    )
    lexical = tuple(
        ScoredPassage(_passage(index), float(index)) for index in range(750, 249, -1)
    )
    reranker = RecordingReranker()
    search = RUNNER.StagedCandidateDocumentSearch(
        run_dir=tmp_path / "private-run",
        candidate_identity="test-freeze-1",
        policy="raw_then_hybrid",
        original_candidates=lambda _qid: original,
        dense_candidates=lambda _query: dense,
        lexical_candidates=lambda _query: lexical,
        reranker=reranker,
        document_passages=lambda docids: {
            docid: (_passage(int(docid.removeprefix("D")), docid),) for docid in docids
        },
    )
    assignment = RUNNER.BUDGET.AssignmentPlan("A1", ("R1",), "need", "query")
    search.begin_assignment(_pool(), assignment)
    search(_pool(), "first", seen_docids={"D0000"}, limit=5)
    search(_pool(), "second", seen_docids={"D0000"}, limit=5)

    fallback_ids = {row.passage_id for row in reranker.passages[1]}
    assert len(fallback_ids) == 500
    assert fallback_ids.intersection({f"P{index:04d}" for index in range(500)})
    assert fallback_ids.intersection({f"P{index:04d}" for index in range(500, 751)})
    checkpoint = json.loads(
        (tmp_path / "private-run/en-1/search-02/documents.json").read_text()
    )
    assert checkpoint["candidate_policy"] == "raw_then_hybrid"
    assert checkpoint["candidate_stage"] == "hybrid_fallback"
    assert checkpoint["candidate_count"] == 500
    assert any(
        row["lexical_rank"] is not None for row in checkpoint["ranked_candidates"]
    )


def test_staged_checkpoint_is_bound_to_frozen_candidate_identity(
    tmp_path: Path,
) -> None:
    original = tuple(
        ScoredPassage(_passage(index), float(100 - index)) for index in range(100)
    )
    dense = tuple(
        ScoredPassage(_passage(index), float(1_000 - index)) for index in range(500)
    )

    def documents(docids: set[str]) -> dict[str, tuple[Passage, ...]]:
        return {
            docid: (_passage(int(docid.removeprefix("D")), docid),) for docid in docids
        }

    assignment = RUNNER.BUDGET.AssignmentPlan("A1", ("R1",), "need", "query")
    first = RUNNER.StagedCandidateDocumentSearch(
        run_dir=tmp_path / "private-run",
        candidate_identity="frozen-identity-1",
        policy="raw_then_dense",
        original_candidates=lambda _qid: original,
        dense_candidates=lambda _query: dense,
        lexical_candidates=None,
        reranker=RecordingReranker(),
        document_passages=documents,
    )
    first.begin_assignment(_pool(), assignment)
    first(_pool(), "focused", seen_docids={"D0000"}, limit=5)

    resumed = RUNNER.StagedCandidateDocumentSearch(
        run_dir=tmp_path / "private-run",
        candidate_identity="frozen-identity-2",
        policy="raw_then_dense",
        original_candidates=lambda _qid: original,
        dense_candidates=lambda _query: dense,
        lexical_candidates=None,
        reranker=RecordingReranker(),
        document_passages=documents,
    )
    resumed.begin_assignment(_pool(), assignment)
    with pytest.raises(RuntimeError, match="does not match"):
        resumed(_pool(), "focused", seen_docids={"D0000"}, limit=5)


def test_staged_checkpoint_rejects_document_order_not_backed_by_ranking(
    tmp_path: Path,
) -> None:
    original = tuple(
        ScoredPassage(_passage(index), float(100 - index)) for index in range(100)
    )
    dense = tuple(
        ScoredPassage(_passage(index), float(1_000 - index)) for index in range(500)
    )
    assignment = RUNNER.BUDGET.AssignmentPlan("A1", ("R1",), "need", "query")

    def build() -> object:
        return RUNNER.StagedCandidateDocumentSearch(
            run_dir=tmp_path / "private-run",
            candidate_identity="frozen-identity-1",
            policy="raw_then_dense",
            original_candidates=lambda _qid: original,
            dense_candidates=lambda _query: dense,
            lexical_candidates=None,
            reranker=RecordingReranker(),
            document_passages=lambda docids: {
                docid: (_passage(int(docid.removeprefix("D")), docid),)
                for docid in docids
            },
        )

    first = build()
    first.begin_assignment(_pool(), assignment)
    first(_pool(), "focused", seen_docids={"D0000"}, limit=5)
    checkpoint = tmp_path / "private-run/en-1/search-01/documents.json"
    payload = json.loads(checkpoint.read_text())
    payload["documents"] = list(reversed(payload["documents"]))
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")

    resumed = build()
    resumed.begin_assignment(_pool(), assignment)
    with pytest.raises(ValueError, match="top unseen"):
        resumed(_pool(), "focused", seen_docids={"D0000"}, limit=5)


def test_prepare_and_load_original_top100_bundle_keeps_only_ranked_passages(
    tmp_path: Path,
    monkeypatch,
) -> None:
    retrieval = tmp_path / "retrieval.json"
    reranker = tmp_path / "reranker.json"
    candidates = {
        _passage(index).passage_id: RUNNER._passage_payload(_passage(index))
        for index in range(101)
    }
    retrieval.write_text(
        json.dumps(
            {
                "status": "retrieved",
                "items": [
                    {
                        "qid": "en-1",
                        "query_sha256": "a" * 64,
                        "passages": candidates,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    retrieval_sha256 = hashlib.sha256(retrieval.read_bytes()).hexdigest()
    reranker.write_text(
        json.dumps(
            {
                "status": "reranked",
                "retrieval_sha256": retrieval_sha256,
                "items": [
                    {
                        "qid": "en-1",
                        "query_sha256": "a" * 64,
                        "top_passage_ids": [f"P{index:04d}" for index in range(100)],
                        "scores": {
                            f"P{index:04d}": float(100 - index) for index in range(101)
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "private" / "original-top100.json"
    checked_paths: list[Path] = []
    monkeypatch.setattr(
        RUNNER.BUDGET,
        "ensure_ignored_path",
        lambda path: checked_paths.append(Path(path)),
    )

    RUNNER.prepare_original_top100_bundle(
        retrieval_path=retrieval,
        reranker_path=reranker,
        qids=("en-1",),
        output=output,
    )
    store = RUNNER.OriginalTop100Store(output)
    loaded = store("en-1")

    assert len(loaded) == 100
    assert [row.passage.passage_id for row in loaded] == [
        f"P{index:04d}" for index in range(100)
    ]
    assert loaded[0].score == 100.0
    assert "P0100" not in output.read_text()
    assert checked_paths == [output]

    search = RUNNER.StagedCandidateDocumentSearch(
        run_dir=tmp_path / "private-run",
        candidate_identity="test-freeze-1",
        policy="raw_then_dense",
        original_candidates=store,
        dense_candidates=lambda _query: (),
        lexical_candidates=None,
        reranker=RecordingReranker(),
        document_passages=lambda _docids: {},
    )
    with pytest.raises(ValueError, match="query provenance"):
        search.begin_assignment(
            _pool(),
            RUNNER.BUDGET.AssignmentPlan("A1", ("R1",), "need", "query"),
        )


def test_prepare_original_top100_rejects_reranker_from_other_retrieval(
    tmp_path: Path,
) -> None:
    retrieval = tmp_path / "retrieval.json"
    reranker = tmp_path / "reranker.json"
    retrieval.write_text(
        json.dumps({"status": "retrieved", "items": []}), encoding="utf-8"
    )
    reranker.write_text(
        json.dumps(
            {
                "status": "reranked",
                "retrieval_sha256": "b" * 64,
                "items": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="retrieval provenance"):
        RUNNER.prepare_original_top100_bundle(
            retrieval_path=retrieval,
            reranker_path=reranker,
            qids=(),
            output=tmp_path / "private" / "original-top100.json",
        )


def test_staged_preflight_pins_candidate_policy_and_original_bundle(
    tmp_path: Path,
) -> None:
    queries, index, prior = _write_preflight_inputs(tmp_path)
    original = tmp_path / "private" / "original-top100.json"
    _write_original_bundle(
        original,
        {"en-32": hashlib.sha256(b"private question 32").hexdigest()},
    )

    manifest = RUNNER.build_freeze_manifest(
        queries_path=queries,
        index_inputs_path=index,
        prior_run=prior,
        run_dir=tmp_path / "private-run",
        max_cost_usd=0.1,
        selected_qids=("en-32",),
        candidate_policy="raw_then_hybrid",
        original_top100_path=original,
    )

    assert manifest["candidate_policy"] == "raw_then_hybrid"
    assert (
        manifest["original_top100_sha256"]
        == hashlib.sha256(original.read_bytes()).hexdigest()
    )
    assert manifest["limits"]["reranker_passages_per_search"] == 500
    retry_manifest = RUNNER.build_freeze_manifest(
        queries_path=queries,
        index_inputs_path=index,
        prior_run=prior,
        run_dir=tmp_path / "different-private-run",
        max_cost_usd=0.2,
        selected_qids=("en-32",),
        candidate_policy="raw_then_hybrid",
        original_top100_path=original,
    )
    assert (
        manifest["candidate_retrieval_identity"]
        == retry_manifest["candidate_retrieval_identity"]
    )


def test_staged_development_preflight_can_select_consumed_answer_ready_case(
    tmp_path: Path,
) -> None:
    queries, index, prior = _write_preflight_inputs(tmp_path)
    original = tmp_path / "private" / "original-top100.json"
    _write_original_bundle(
        original,
        {"en-1": hashlib.sha256(b"private question 1").hexdigest()},
    )

    manifest = RUNNER.build_freeze_manifest(
        queries_path=queries,
        index_inputs_path=index,
        prior_run=prior,
        run_dir=tmp_path / "private-run",
        max_cost_usd=0.1,
        selected_qids=("en-1",),
        candidate_policy="raw_then_dense",
        original_top100_path=original,
    )

    assert manifest["treatment_qids"] == ["en-1"]
    assert manifest["development_reuse_of_answer_ready"] == 1


def test_staged_preflight_rejects_mismatched_original_query_bundle(
    tmp_path: Path,
) -> None:
    queries, index, prior = _write_preflight_inputs(tmp_path)
    original = tmp_path / "private" / "original-top100.json"
    _write_original_bundle(original, {"en-32": "a" * 64})

    with pytest.raises(ValueError, match="query provenance"):
        RUNNER.build_freeze_manifest(
            queries_path=queries,
            index_inputs_path=index,
            prior_run=prior,
            run_dir=tmp_path / "private-run",
            max_cost_usd=0.1,
            selected_qids=("en-32",),
            candidate_policy="raw_then_dense",
            original_top100_path=original,
        )


def test_document_search_reuses_matching_checkpoint_without_reranking(
    tmp_path: Path,
) -> None:
    candidates = tuple(
        ScoredPassage(_passage(index), float(1_000 - index)) for index in range(501)
    )
    checkpoint_dir = tmp_path / "private-run"

    def load_documents(docids: set[str]) -> dict[str, tuple[Passage, ...]]:
        return {
            docid: (_passage(int(docid.removeprefix("D")), docid),) for docid in docids
        }

    first = RUNNER.Fixed500DocumentSearch(
        run_dir=checkpoint_dir,
        dense_candidates=lambda _query: candidates,
        reranker=RecordingReranker(),
        document_passages=load_documents,
    )
    expected = first(_pool(), "focused query", seen_docids={"D0000"}, limit=5)

    resumed_reranker = RecordingReranker()
    resumed = RUNNER.Fixed500DocumentSearch(
        run_dir=checkpoint_dir,
        dense_candidates=lambda _query: (_ for _ in ()).throw(
            AssertionError("matching checkpoint performed dense retrieval")
        ),
        reranker=resumed_reranker,
        document_passages=lambda _docids: (_ for _ in ()).throw(
            AssertionError("matching checkpoint loaded source documents")
        ),
    )
    actual = resumed(_pool(), "focused query", seen_docids={"D0000"}, limit=5)

    assert actual == expected
    assert resumed.checkpoint_hits == 1
    assert resumed.searches_executed == 0
    assert resumed_reranker.passages == []


def test_checkpoint_rejects_documents_outside_reranked_top_unseen_order(
    tmp_path: Path,
) -> None:
    candidates = tuple(
        ScoredPassage(_passage(index), float(1_000 - index)) for index in range(501)
    )
    checkpoint_dir = tmp_path / "private-run"

    def load_documents(docids: set[str]) -> dict[str, tuple[Passage, ...]]:
        return {
            docid: (_passage(int(docid.removeprefix("D")), docid),) for docid in docids
        }

    search = RUNNER.Fixed500DocumentSearch(
        run_dir=checkpoint_dir,
        dense_candidates=lambda _query: candidates,
        reranker=RecordingReranker(),
        document_passages=load_documents,
    )
    search(_pool(), "focused query", seen_docids={"D0000"}, limit=5)
    path = checkpoint_dir / "en-1/search-01/documents.json"
    payload = json.loads(path.read_text())
    payload["documents"] = list(reversed(payload["documents"]))
    path.write_text(json.dumps(payload), encoding="utf-8")
    resumed = RUNNER.Fixed500DocumentSearch(
        run_dir=checkpoint_dir,
        dense_candidates=lambda _query: candidates,
        reranker=RecordingReranker(),
        document_passages=load_documents,
    )

    with pytest.raises(ValueError, match="top unseen"):
        resumed(_pool(), "focused query", seen_docids={"D0000"}, limit=5)


def test_checkpoint_rejects_non_best_passage_for_selected_document(
    tmp_path: Path,
) -> None:
    candidates = tuple(
        ScoredPassage(_passage(index), float(1_000 - index)) for index in range(501)
    )
    checkpoint_dir = tmp_path / "private-run"

    def load_documents(docids: set[str]) -> dict[str, tuple[Passage, ...]]:
        return {
            docid: (_passage(int(docid.removeprefix("D")), docid),) for docid in docids
        }

    search = RUNNER.Fixed500DocumentSearch(
        run_dir=checkpoint_dir,
        dense_candidates=lambda _query: candidates,
        reranker=RecordingReranker(),
        document_passages=load_documents,
    )
    search(_pool(), "focused query", seen_docids={"D0000"}, limit=5)
    path = checkpoint_dir / "en-1/search-01/documents.json"
    payload = json.loads(path.read_text())
    selected = payload["documents"][0]
    extra = _passage(9_999, selected["docid"])
    selected["passages"].append(RUNNER._passage_payload(extra))
    selected["best_passage_id"] = extra.passage_id
    path.write_text(json.dumps(payload), encoding="utf-8")
    resumed = RUNNER.Fixed500DocumentSearch(
        run_dir=checkpoint_dir,
        dense_candidates=lambda _query: candidates,
        reranker=RecordingReranker(),
        document_passages=load_documents,
    )

    with pytest.raises(ValueError, match="best passage"):
        resumed(_pool(), "focused query", seen_docids={"D0000"}, limit=5)


def _write_preflight_inputs(root: Path) -> tuple[Path, Path, Path]:
    queries = root / "queries.jsonl"
    rows = [
        {"qid": f"en-{index}", "query": f"private question {index}"}
        for index in range(50)
    ]
    queries.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    index = root / "inputs.json"
    index.write_text(
        json.dumps(
            {
                "shards": [
                    {
                        "embedding_manifest_path": f"e{index}.json",
                        "passage_path": f"p{index}.parquet",
                    }
                    for index in range(7)
                ]
            }
        ),
        encoding="utf-8",
    )
    prior = root / "prior"
    prior.mkdir()
    state_items = [
        {
            "qid": row["qid"],
            "question": row["query"],
            "question_sha256": hashlib.sha256(row["query"].encode()).hexdigest(),
            "decision": "answer_ready" if number < 32 else "follow_up",
            "search_count": 1 if number == 49 else 6,
            "documents": [],
            "requirements": [],
            "reflection": None,
        }
        for number, row in enumerate(rows)
    ]
    (prior / "state.json").write_text(
        json.dumps(
            {
                "schema": "mast-agentic-doc-english-full-state-v1",
                "items": state_items,
            }
        ),
        encoding="utf-8",
    )
    round_one = prior / "round-01"
    round_one.mkdir()
    (round_one / "retrieval.json").write_text(
        json.dumps(
            {
                "status": "retrieved",
                "items": [
                    {
                        "qid": row["qid"],
                        "query_sha256": hashlib.sha256(
                            row["query"].encode()
                        ).hexdigest(),
                    }
                    for row in rows
                ],
            }
        ),
        encoding="utf-8",
    )
    return queries, index, prior


def test_preflight_freezes_incremental_all_english_exposure_without_plaintext(
    tmp_path: Path,
) -> None:
    queries, index, prior = _write_preflight_inputs(tmp_path)

    manifest = RUNNER.build_freeze_manifest(
        queries_path=queries,
        index_inputs_path=index,
        prior_run=prior,
        run_dir=tmp_path / "private-run",
        max_cost_usd=2.0,
    )

    assert manifest["english_queries"] == 50
    assert manifest["carried_forward_answer_ready"] == 32
    assert manifest["treatment_queries"] == 18
    assert manifest["limits"] == {
        "reranker_passages_per_search": 500,
        "max_searches_per_subresearcher": 3,
        "documents_per_search": 5,
        "max_documents_per_subresearcher": 15,
        "max_subresearchers": 8,
        "max_consecutive_zero_yield_subresearchers": 2,
        "scheduling": "sequential_adaptive_assignment_per_unresolved_requirement",
        "global_searches_including_original": 13,
        "global_documents_including_original": 65,
    }
    assert manifest["ceilings"]["searches"] == 131
    assert manifest["ceilings"]["reranker_pairs"] == 65_500
    assert manifest["ceilings"]["document_extractions"] == 655
    assert manifest["ceilings"]["logical_llm_calls"] == 1_221
    assert manifest["ceilings"]["provider_attempts"] == 2_442
    assert manifest["structured_response_repair"] == {
        "maximum_attempts": 2,
        "retry_output_token_multiplier": 2,
        "retry_seed_offset": 1,
        "retryable_failures": [
            "json_decode",
            "schema_validation",
            "domain_validation",
        ],
        "fallback_after_retry": "conservative_stage_specific",
        "fallback_can_add_facts": False,
    }
    assert (
        manifest["prompt_sha256"]["coordinator"]
        == hashlib.sha256(RUNNER.BUDGET._COORDINATOR_SYSTEM.encode()).hexdigest()
    )
    assert (
        manifest["prompt_sha256"]["final"]
        == hashlib.sha256(RUNNER.BUDGET._COORDINATED_FINAL_SYSTEM.encode()).hexdigest()
    )
    assert "subresearch_contract" in manifest["code_sha256"]
    assert {
        "models_config",
        "quick_screen",
        "embedding_model",
        "reranker_model",
        "reranking",
        "lexical",
        "uv_lock",
        "mast_retrieval_tree",
    } <= set(manifest["code_sha256"])
    assert set(manifest["response_schema_sha256"]) == {
        "coordinated_final_answer_v3",
        "answer_grounding_audit_v1",
    }
    encoded = json.dumps(manifest)
    assert "private question" not in encoded
    assert manifest["scope"] == "incremental_recovery_from_verified_original_search"


def test_preflight_can_freeze_one_treatment_case_for_gate(tmp_path: Path) -> None:
    queries, index, prior = _write_preflight_inputs(tmp_path)

    manifest = RUNNER.build_freeze_manifest(
        queries_path=queries,
        index_inputs_path=index,
        prior_run=prior,
        run_dir=tmp_path / "private-run",
        max_cost_usd=0.1,
        selected_qids=("en-32",),
    )

    assert manifest["treatment_queries"] == 1
    assert manifest["treatment_qids"] == ["en-32"]
    assert manifest["unselected_treatment_queries"] == 17
    assert manifest["ceilings"]["searches"] == 7
    assert manifest["ceilings"]["reranker_pairs"] == 3_500
    assert manifest["ceilings"]["document_extractions"] == 35
    assert manifest["ceilings"]["logical_llm_calls"] == 66
    assert manifest["ceilings"]["provider_attempts"] == 132


def test_incremental_pool_carries_all_prior_documents_and_facts() -> None:
    base = _pool()
    item = {
        "qid": "en-1",
        "documents": [
            {
                "round": 1,
                "doc_rank": 1,
                "docid": "D0000",
                "facts": [
                    {
                        "fact_id": "F1",
                        "claim": "First grounded claim.",
                        "exact_quote": "First exact quote.",
                        "passage_id": "P1",
                        "requirement_ids": ["R1"],
                    }
                ],
            },
            {
                "round": 2,
                "doc_rank": 1,
                "docid": "D0002",
                "facts": [
                    {
                        "fact_id": "F1",
                        "claim": "Second grounded claim.",
                        "exact_quote": "Second exact quote.",
                        "passage_id": "P2",
                        "requirement_ids": ["R1"],
                    }
                ],
            },
        ],
    }

    pool = RUNNER._incremental_pool_from_state(base, item)

    assert pool.original_documents == ("D0000", "D0002")
    assert pool.original_fact_ids == ("R1D1F1", "R2D1F1")
    assert [fact.claim for fact in pool.original_facts] == [
        "First grounded claim.",
        "Second grounded claim.",
    ]

    restored = RUNNER._pool_from_payload(RUNNER._pool_payload(pool))
    assert restored == pool
    assert restored.passages == ()


def test_incremental_pool_preserves_requirement_evidence_state() -> None:
    base = _pool()
    item = {
        "qid": "en-1",
        "documents": [
            {
                "round": 1,
                "doc_rank": 1,
                "docid": "D0000",
                "facts": [
                    {
                        "fact_id": "F1",
                        "claim": "A partially useful grounded claim.",
                        "exact_quote": "A partially useful grounded claim.",
                        "passage_id": "P1",
                        "requirement_ids": ["R1"],
                    }
                ],
            }
        ],
        "reflection": {
            "requirements": [
                {
                    "id": "R1",
                    "need": "Find the missing fact.",
                    "status": "partial",
                    "support_fact_ids": ["D1F1"],
                }
            ]
        },
    }

    pool = RUNNER._incremental_pool_from_state(base, item)

    assert pool.original_requirements[0].status == "partial"
    assert pool.original_requirements[0].support_fact_ids == ("R1D1F1",)
    assert RUNNER._pool_from_payload(RUNNER._pool_payload(pool)) == pool


def test_incremental_pool_drops_support_linked_to_another_requirement() -> None:
    base = replace(
        _pool(),
        original_requirements=(
            RUNNER.BUDGET.OriginalRequirement("R1", "Find the missing fact."),
            RUNNER.BUDGET.OriginalRequirement("R2", "Identify the source."),
        ),
    )
    item = {
        "qid": "en-1",
        "documents": [
            {
                "round": 1,
                "doc_rank": 1,
                "docid": "D0000",
                "facts": [
                    {
                        "fact_id": "F1",
                        "claim": "This fact supports only the source identity.",
                        "exact_quote": "This fact supports only the source identity.",
                        "passage_id": "P1",
                        "requirement_ids": ["R2"],
                    }
                ],
            }
        ],
        "reflection": {
            "requirements": [
                {
                    "id": "R1",
                    "need": "Find the missing fact.",
                    "status": "supported",
                    "support_fact_ids": ["D1F1"],
                }
            ]
        },
    }

    pool = RUNNER._incremental_pool_from_state(base, item)

    assert pool.original_requirements[0].status == "missing"
    assert pool.original_requirements[0].support_fact_ids == ()
    assert pool.prior_invalid_support_count == 1


@dataclass(frozen=True)
class _RuntimeChoice:
    device: str


def test_full_corpus_runtime_uses_cuda_for_dense_ranking(monkeypatch) -> None:
    runtime = object.__new__(RUNNER.LocalFullCorpusRuntime)
    runtime.runtime = _RuntimeChoice("cuda")
    runtime.dense_device = "cuda"
    runtime.dense_seconds = 0.0
    runtime._query_vector = lambda _query: np.ones((1, 2), dtype=np.float32)
    runtime._load_shards = lambda: ()
    seen: dict[str, object] = {}

    def rank(*_args, **kwargs):
        seen.update(kwargs)
        return (
            tuple(
                RankedDocument(
                    docid=f"D{index}",
                    score=float(index),
                    passages=(ScoredPassage(_passage(index), float(index)),),
                )
                for index in range(500)
            ),
        )

    monkeypatch.setattr(RUNNER, "rank_exact_manifests", rank)

    candidates = runtime.dense_candidates("focused query")

    assert len(candidates) == 500
    assert seen["device"] == "cuda"


def test_full_corpus_runtime_builds_one_shared_lexical_index(monkeypatch) -> None:
    runtime = object.__new__(RUNNER.LocalFullCorpusRuntime)
    runtime._lexical_index = None
    runtime.lexical_build_seconds = 0.0
    runtime.lexical_search_seconds = 0.0
    passages = tuple(_passage(index) for index in range(501))
    runtime._load_shards = lambda: ((Path("manifest"), passages),)
    built: list[tuple[Passage, ...]] = []

    class FakeBM25:
        def __init__(self, rows: object) -> None:
            values = tuple(rows)
            built.append(values)

        def search(self, _query: str, k: int) -> tuple[ScoredPassage, ...]:
            return tuple(
                ScoredPassage(row, float(index))
                for index, row in enumerate(built[0][:k])
            )

    monkeypatch.setattr(RUNNER, "BM25Index", FakeBM25)

    first = runtime.lexical_candidates("first focused need")
    second = runtime.lexical_candidates("second focused need")

    assert len(first) == 500
    assert len(second) == 500
    assert built == [passages]
