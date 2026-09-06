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

RUNNER_PATH = (
    Path(__file__).parents[1] / "scripts/run_fixed500_english_regression.py"
)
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

    def score_pairs(
        self, _query: str, passages: tuple[Passage, ...]
    ) -> np.ndarray:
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


def test_document_search_reranks_500_and_checkpoints_private_documents(
    tmp_path: Path,
) -> None:
    candidates = tuple(
        ScoredPassage(_passage(index), float(1_000 - index))
        for index in range(501)
    )
    reranker = RecordingReranker()
    requested_docids: list[set[str]] = []

    def load_documents(docids: set[str]) -> dict[str, tuple[Passage, ...]]:
        requested_docids.append(set(docids))
        return {
            docid: (_passage(int(docid.removeprefix("D")), docid),)
            for docid in docids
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
    assert checkpoint["query_sha256"] == hashlib.sha256(
        b"focused query"
    ).hexdigest()
    assert len(checkpoint["ranked_candidates"]) == 500
    assert [
        row["reranker_rank"] for row in checkpoint["ranked_candidates"]
    ] == list(range(1, 501))
    assert {
        row["passage_id"] for row in checkpoint["ranked_candidates"]
    } == {f"P{index:04d}" for index in range(500)}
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


def test_document_search_reuses_matching_checkpoint_without_reranking(
    tmp_path: Path,
) -> None:
    candidates = tuple(
        ScoredPassage(_passage(index), float(1_000 - index))
        for index in range(501)
    )
    checkpoint_dir = tmp_path / "private-run"

    def load_documents(docids: set[str]) -> dict[str, tuple[Passage, ...]]:
        return {
            docid: (_passage(int(docid.removeprefix("D")), docid),)
            for docid in docids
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
    actual = resumed(
        _pool(), "focused query", seen_docids={"D0000"}, limit=5
    )

    assert actual == expected
    assert resumed.checkpoint_hits == 1
    assert resumed.searches_executed == 0
    assert resumed_reranker.passages == []


def test_checkpoint_rejects_documents_outside_reranked_top_unseen_order(
    tmp_path: Path,
) -> None:
    candidates = tuple(
        ScoredPassage(_passage(index), float(1_000 - index))
        for index in range(501)
    )
    checkpoint_dir = tmp_path / "private-run"

    def load_documents(docids: set[str]) -> dict[str, tuple[Passage, ...]]:
        return {
            docid: (_passage(int(docid.removeprefix("D")), docid),)
            for docid in docids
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
        ScoredPassage(_passage(index), float(1_000 - index))
        for index in range(501)
    )
    checkpoint_dir = tmp_path / "private-run"

    def load_documents(docids: set[str]) -> dict[str, tuple[Passage, ...]]:
        return {
            docid: (_passage(int(docid.removeprefix("D")), docid),)
            for docid in docids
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
        "max_subresearchers": 4,
        "max_consecutive_zero_yield_subresearchers": 2,
        "scheduling": "sequential_one_assignment_per_requirement",
        "global_searches_including_original": 13,
        "global_documents_including_original": 65,
    }
    assert manifest["ceilings"]["searches"] == 131
    assert manifest["ceilings"]["reranker_pairs"] == 65_500
    assert manifest["ceilings"]["document_extractions"] == 655
    assert manifest["ceilings"]["logical_llm_calls"] == 1_038
    assert manifest["ceilings"]["provider_attempts"] == 2_076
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
    assert manifest["prompt_sha256"]["coordinator"] == hashlib.sha256(
        RUNNER.BUDGET._COORDINATOR_SYSTEM.encode()
    ).hexdigest()
    assert manifest["prompt_sha256"]["final"] == hashlib.sha256(
        RUNNER.BUDGET._COORDINATED_FINAL_SYSTEM.encode()
    ).hexdigest()
    assert "subresearch_contract" in manifest["code_sha256"]
    assert set(manifest["response_schema_sha256"]) == {
        "coordinated_final_answer_v2"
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
    assert manifest["ceilings"]["logical_llm_calls"] == 56
    assert manifest["ceilings"]["provider_attempts"] == 112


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
