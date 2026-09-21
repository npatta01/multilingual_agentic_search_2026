from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from mast_retrieval.artifact_store import ArtifactValidationError
from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget, CostCapExceeded
from mast_retrieval.subresearch import SubresearcherLimits
from mast_retrieval.types import Passage

RUNNER_PATH = Path(__file__).parents[1] / "scripts/run_budgeted_subresearcher_trial.py"
SPEC = importlib.util.spec_from_file_location(
    "budgeted_subresearcher_runner", RUNNER_PATH
)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)
build_freeze_manifest = RUNNER.build_freeze_manifest
ensure_ignored_path = RUNNER.ensure_ignored_path
load_cached_passage_pool = RUNNER.load_cached_passage_pool
select_cached_documents = RUNNER.select_cached_documents
write_frozen_manifest = RUNNER.write_frozen_manifest
CachedPassagePool = RUNNER.CachedPassagePool
OriginalFact = RUNNER.OriginalFact
OriginalRequirement = RUNNER.OriginalRequirement
run_qid = RUNNER.run_qid
run_coordinated_qid = RUNNER.run_coordinated_qid


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def _passage(passage_id: str, docid: str, ordinal: int, text: str) -> dict[str, object]:
    return {
        "passage_id": passage_id,
        "docid": docid,
        "ordinal": ordinal,
        "start_char": ordinal * 10,
        "end_char": ordinal * 10 + len(text),
        "text": text,
        "text_sha256": _sha256_text(text),
    }


def _round(
    root: Path,
    number: int,
    *,
    query_sha256: str,
    passages: list[dict[str, object]],
    top_ids: list[str],
    reranker_status: str = "reranked",
) -> None:
    directory = root / f"round-{number:02d}"
    retrieval = {
        "schema": f"retrieval-v{number}",
        "status": "retrieved",
        "items": [
            {
                "qid": "en-1",
                "query_sha256": query_sha256,
                "passages": {row["passage_id"]: row for row in passages},
            }
        ],
    }
    retrieval_path = directory / "retrieval.json"
    _write_json(retrieval_path, retrieval)
    reranker = {
        "schema": f"reranker-v{number}",
        "status": reranker_status,
        "retrieval_sha256": hashlib.sha256(retrieval_path.read_bytes()).hexdigest(),
        "items": [
            {
                "qid": "en-1",
                "query_sha256": query_sha256,
                "top_passage_ids": top_ids,
                "scores": [],
            }
        ],
    }
    _write_json(directory / "reranker.json", reranker)


def _make_prior_run(
    tmp_path: Path,
    *,
    corrupt_original_hash: bool = False,
    conflicting_passage: bool = False,
    incomplete_reranker: bool = False,
    boundary_whitespace: bool = False,
) -> Path:
    root = tmp_path / "prior"
    question = "Which award funded the identified paper?"
    question_hash = _sha256_text(question)
    document_only_text = "The full document names the Moon Award."
    funded_text = (
        "  funded by the Moon Award\n"
        if boundary_whitespace
        else "funded by the Moon Award"
    )
    state = {
        "schema": "state-v1",
        "status": "complete",
        "items": [
            {
                "qid": "en-1",
                "question": question,
                "question_sha256": question_hash,
                "search_count": 2,
                "requirements": [{"id": "R1", "need": "Find the award."}],
                "documents": [
                    {
                        "round": 1,
                        "doc_rank": 1,
                        "docid": "D1",
                        "facts": [
                            {
                                "fact_id": "F1",
                                "claim": "The paper concerns candidate A.",
                                "exact_quote": "candidate A",
                                "passage_id": "P1",
                                "passage_text_sha256": _sha256_text(
                                    "candidate A paper context"
                                ),
                                "requirement_ids": ["R1"],
                            }
                        ],
                    },
                    {
                        "round": 1,
                        "doc_rank": 2,
                        "docid": "D2",
                        "facts": [
                            {
                                "fact_id": "F1",
                                "claim": "The named support was the Moon Award.",
                                "exact_quote": "Moon Award",
                                "passage_id": "P-DOC",
                                "passage_text_sha256": _sha256_text(document_only_text),
                                "requirement_ids": ["R1"],
                            }
                        ],
                    },
                ],
            }
        ],
    }
    _write_json(root / "state.json", state)
    original_hash = "0" * 64 if corrupt_original_hash else question_hash
    _round(
        root,
        1,
        query_sha256=original_hash,
        passages=[
            _passage("P1", "D1", 0, "candidate A paper context"),
            _passage("P2", "D2", 0, funded_text),
            _passage("P-IGNORED", "D9", 0, "not present in raw top list"),
        ],
        top_ids=["P1", "P2"],
    )
    round_one = root / "round-01"
    _write_json(
        round_one / "documents.json",
        {
            "schema": "documents-v1",
            "status": "documents_prepared",
            "retrieval_sha256": hashlib.sha256(
                (round_one / "retrieval.json").read_bytes()
            ).hexdigest(),
            "reranker_sha256": hashlib.sha256(
                (round_one / "reranker.json").read_bytes()
            ).hexdigest(),
            "items": [
                {
                    "qid": "en-1",
                    "question": question,
                    "question_sha256": question_hash,
                    "documents": [
                        {
                            "doc_rank": 1,
                            "docid": "D1",
                            "passages": [
                                _passage("P1", "D1", 0, "candidate A paper context")
                            ],
                        },
                        {
                            "doc_rank": 2,
                            "docid": "D2",
                            "passages": [
                                _passage("P-DOC", "D2", 0, document_only_text)
                            ],
                        },
                    ],
                }
            ],
        },
    )
    p2_text = "conflicting content" if conflicting_passage else funded_text
    _round(
        root,
        2,
        query_sha256=_sha256_text("candidate A funding award"),
        passages=[
            _passage("P2", "D2", 0, p2_text),
            _passage("P3", "D3", 0, "an unrelated biography"),
            _passage("P4", "D2", 1, "Moon Award number 123"),
        ],
        top_ids=["P2", "P3", "P4"],
        reranker_status="running" if incomplete_reranker else "reranked",
    )
    return root


def test_pool_contains_only_historical_raw_top_100(tmp_path: Path) -> None:
    prior = _make_prior_run(tmp_path)

    pool = load_cached_passage_pool(prior, "en-1")

    assert {row.passage_id for row in pool.passages} == {"P1", "P2", "P3", "P4"}
    assert "P-IGNORED" not in {row.passage_id for row in pool.passages}
    assert "P-DOC" not in {row.passage_id for row in pool.passages}
    assert pool.original_query_verified is True
    assert pool.original_fact_ids == ("D1F1", "D2F1")
    assert pool.original_documents == ("D1", "D2")


def test_pool_preserves_passage_bytes_covered_by_stored_hash(tmp_path: Path) -> None:
    prior = _make_prior_run(tmp_path, boundary_whitespace=True)

    pool = load_cached_passage_pool(prior, "en-1")

    passage = next(row for row in pool.passages if row.passage_id == "P2")
    assert passage.text == "  funded by the Moon Award\n"
    assert passage.text_sha256 == _sha256_text("  funded by the Moon Award\n")


def test_original_query_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    prior = _make_prior_run(tmp_path, corrupt_original_hash=True)

    with pytest.raises(ValueError, match="original-query provenance"):
        load_cached_passage_pool(prior, "en-1")


def test_duplicate_passage_id_with_different_content_is_rejected(
    tmp_path: Path,
) -> None:
    prior = _make_prior_run(tmp_path, conflicting_passage=True)

    with pytest.raises(ValueError, match="conflicting passage"):
        load_cached_passage_pool(prior, "en-1")


def test_unknown_qid_is_rejected(tmp_path: Path) -> None:
    prior = _make_prior_run(tmp_path)

    with pytest.raises(ValueError, match="unknown qid"):
        load_cached_passage_pool(prior, "en-2")


def test_incomplete_reranker_artifact_is_rejected(tmp_path: Path) -> None:
    prior = _make_prior_run(tmp_path, incomplete_reranker=True)

    with pytest.raises(ValueError, match="incomplete reranker"):
        load_cached_passage_pool(prior, "en-1")


def test_missing_round_pair_is_rejected(tmp_path: Path) -> None:
    prior = _make_prior_run(tmp_path)
    (prior / "round-02" / "reranker.json").unlink()

    with pytest.raises(ValueError, match="incomplete round"):
        load_cached_passage_pool(prior, "en-1")


def test_unignored_path_inside_worktree_is_rejected() -> None:
    unignored = Path.cwd() / "definitely-not-an-ignored-private-artifact"

    with pytest.raises(ValueError, match="not ignored"):
        ensure_ignored_path(unignored)


def test_ignored_path_check_allows_packaged_runtime_without_git(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def missing_git(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(RUNNER.subprocess, "run", missing_git)

    ensure_ignored_path(tmp_path / "artifacts" / "private" / "run")


def test_document_selection_is_query_focused_distinct_and_unseen(
    tmp_path: Path,
) -> None:
    pool = load_cached_passage_pool(_make_prior_run(tmp_path), "en-1")

    selected = select_cached_documents(
        pool,
        "Moon Award number",
        seen_docids={"D1"},
        limit=2,
    )

    assert [row.docid for row in selected] == ["D2", "D3"]
    assert selected[0].best_passage_id in {"P2", "P4"}
    assert selected[0].passage_ids == ("P2", "P4")
    assert selected[0].extraction_scope == "cached_passage_bundle"


def test_freeze_is_metadata_only_and_immutable(tmp_path: Path) -> None:
    prior = _make_prior_run(tmp_path)
    pool = load_cached_passage_pool(prior, "en-1")
    manifest = build_freeze_manifest(
        prior_run=prior,
        pools=(pool,),
        cache_namespace="mast-budgeted-subresearch-v1",
        max_cost_usd=0.25,
    )

    assert manifest["scope"] == "cached_pool_not_full_corpus"
    assert manifest["ceilings"]["logical_llm_calls"] == 21
    assert len(manifest["runner_sha256"]) == 64
    assert set(manifest["prompt_sha256"]) == {
        "assignment",
        "extraction",
        "reflection",
        "packet",
        "final",
    }
    assert set(manifest["response_schema_sha256"]) == {
        "assignment_plan",
        "document_extraction",
        "worker_reflection",
        "evidence_packet",
        "final_answer",
    }
    assert "question" not in json.dumps(manifest)
    output = tmp_path / "private-output" / "frozen.json"
    write_frozen_manifest(output, manifest)
    write_frozen_manifest(output, manifest)

    changed = dict(manifest)
    changed["max_cost_usd"] = 0.20
    with pytest.raises(RuntimeError, match="immutable"):
        write_frozen_manifest(output, changed)


class _MemoryStore:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def read(self, object_key: str) -> bytes | None:
        return self.objects.get(object_key)

    def read_validated(self, object_key: str, decoder: object) -> object | None:
        payload = self.objects.get(object_key)
        if payload is None:
            return None
        try:
            return decoder(payload)  # type: ignore[operator]
        except ArtifactValidationError:
            self.objects.pop(object_key, None)
            return None

    def write(self, object_key: str, payload: bytes) -> bool:
        self.objects[object_key] = payload
        return True

    def evict_local(self, object_key: str) -> None:
        self.objects.pop(object_key, None)


class _LocalOnlyStore(_MemoryStore):
    namespace = "test-v1"

    def write(self, object_key: str, payload: bytes) -> bool:
        self.objects[object_key] = payload
        return False


def test_private_cache_preflight_allows_verified_l1_when_l2_is_unavailable() -> None:
    store = _LocalOnlyStore()

    assert RUNNER.verify_private_cache(store) is False
    assert len(store.objects) == 1


def test_coordinated_answer_requires_an_llm_selected_ledger_citation() -> None:
    payload = RUNNER.CoordinatedAnswerPayload(
        answer="The evidence suggests the Moon Award.",
        cited_fact_ids=(),
    )

    with pytest.raises(ValueError, match="ledger-supported citation"):
        RUNNER._validate_coordinated_answer_payload(
            payload,
            allowed_fact_ids={"F1"},
            ledger_support_ids={"F1"},
            citation_required=True,
        )


def test_coordinator_stops_after_repeated_final_citations_outside_the_ledger(
    tmp_path: Path,
) -> None:
    base = _runtime_pool()
    contradiction_fact = OriginalFact(
        fact_id="D0F2",
        claim="A different candidate has a conflicting funding record.",
        exact_quote="conflicting funding record",
        passage_id="P0",
        requirement_ids=("R1",),
    )
    pool = replace(
        base,
        original_fact_ids=("D0F1", "D0F2"),
        original_facts=(*base.original_facts, contradiction_fact),
        original_requirements=(
            OriginalRequirement(
                "R1",
                "Find the funding award.",
                status="partial",
                support_fact_ids=("D0F1",),
            ),
        ),
    )
    final_outside_ledger = {
        "answer": "The conflicting record prevents a reliable answer.",
        "cited_fact_ids": ["D0F2"],
        "candidate_handles": ["candidate-a"],
        "answer_candidate_handle": "candidate-a",
    }
    provider = _OrderedProvider(
        [
            {
                "decision": "finalize",
                "requirements": [
                    {
                        "requirement_id": "R1",
                        "need": "Find the funding award.",
                        "status": "partial",
                        "support_fact_ids": ["D0F1"],
                        "contradictions": [],
                        "candidate_dispositions": [
                            {
                                "candidate_handle": "candidate-a",
                                "disposition": "support",
                                "fact_ids": ["D0F1"],
                                "relationship_ids": [],
                            }
                        ],
                    }
                ],
                "assignment": None,
                "rationale": "The available evidence is contradictory.",
            },
            final_outside_ledger,
            final_outside_ledger,
        ]
    )

    result = run_coordinated_qid(
        pool,
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
        provider_call=provider,
        cost_budget=CostBudget(RUNNER._finalization_reserve() + 0.50),
    )

    assert result.stop_reason == "ProviderResponseError"
    assert result.answer.answer == "Insufficient evidence."
    assert result.answer.answer_kind == "insufficient_evidence"
    assert RUNNER.summarize_coordinated_trial(result)["status"] == "stopped"
    assert result.answer.evidence_status == "partial"
    assert result.answer.cited_fact_ids == ()
    assert result.usage.provider_calls == 3


class _OrderedProvider:
    def __init__(self, payloads: list[dict[str, object]]) -> None:
        self.payloads = list(payloads)
        self.requests: list[dict[str, object]] = []

    def __call__(self, body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        self.requests.append(body)
        if not self.payloads:
            raise AssertionError("provider received an unexpected call")
        payload = self.payloads.pop(0)
        return (
            {
                "model": RUNNER.MODEL_ID,
                "provider": "OpenAI",
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "cost": 0.001,
                },
                "choices": [{"message": {"content": json.dumps(payload)}}],
            },
            0.01,
        )


def _runtime_passage(passage_id: str, docid: str, text: str) -> Passage:
    return Passage(
        passage_id=passage_id,
        docid=docid,
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=_sha256_text(text),
    )


def _runtime_pool() -> object:
    question = "Which award funded the identified paper?"
    return CachedPassagePool(
        qid="en-1",
        question=question,
        question_sha256=_sha256_text(question),
        original_query_verified=True,
        passages=(
            _runtime_passage("P1", "D1", "Alpha proof supports candidate A."),
            _runtime_passage("P2", "D2", "Beta evidence narrows the award."),
            _runtime_passage("P3", "D3", "Gamma proof names the Moon Award."),
        ),
        original_fact_ids=("D0F1",),
        original_documents=("D0",),
        original_facts=(
            OriginalFact(
                fact_id="D0F1",
                claim="Candidate A is the identified paper.",
                exact_quote="Candidate A",
                passage_id="P0",
                requirement_ids=("R1",),
            ),
        ),
        original_requirements=(OriginalRequirement("R1", "Find the funding award."),),
    )


def _extraction(
    fact_id: str | None,
    claim: str = "",
    quote: str = "",
    *,
    candidate_handle: str | None = None,
    candidate_disposition: str | None = None,
) -> dict[str, object]:
    facts: list[dict[str, object]] = []
    if fact_id is not None:
        candidate_handle = candidate_handle or "candidate-a"
        fact = {
            "fact_id": fact_id,
            "claim": claim,
            "exact_quote": quote,
            "passage_handle": "P1",
            "requirement_ids": ["R1"],
        }
        fact["candidate_handle"] = candidate_handle
        fact["candidate_disposition"] = candidate_disposition or "support"
        facts.append(fact)
    return {"facts": facts, "requirement_updates": []}


def _progress_payloads() -> list[dict[str, object]]:
    return [
        {
            "assignment_id": "A1",
            "parent_need_ids": ["R1"],
            "need": "Find direct evidence naming the funding award.",
            "initial_query": "alpha proof funding award",
        },
        _extraction(
            "F1",
            "Candidate A has supporting evidence.",
            "Alpha proof",
            candidate_handle="candidate-a",
        ),
        {
            "status": "partial",
            "relevant_fact_ids": ["A1S1D1F1"],
            "candidate_updates": ["Candidate A remains viable."],
            "contradictions": [],
            "remaining_gap": "The award name still needs direct support.",
            "next_query": "beta evidence award",
            "closing_search_justification": None,
            "candidate_dispositions": [
                {
                    "candidate_handle": "candidate-a",
                    "disposition": "support",
                    "fact_ids": ["A1S1D1F1"],
                }
            ],
        },
        _extraction(
            "F1",
            "The evidence narrows the award.",
            "Beta evidence",
            candidate_handle="candidate-a",
        ),
        {
            "status": "partial",
            "relevant_fact_ids": [],
            "candidate_updates": [],
            "contradictions": [],
            "remaining_gap": "Direct naming is still missing.",
            "next_query": "gamma proof Moon Award",
            "closing_search_justification": (
                "Search one grounded the candidate and this query targets the "
                "remaining name directly."
            ),
            "candidate_dispositions": [],
        },
        _extraction(
            "F1",
            "The award is the Moon Award.",
            "Moon Award",
            candidate_handle="candidate-a",
        ),
        {
            "status": "supported",
            "relevant_fact_ids": ["A1S3D1F1"],
            "candidate_updates": ["The Moon Award is directly supported."],
            "contradictions": [],
            "remaining_gap": "",
            "next_query": None,
            "closing_search_justification": None,
            "candidate_dispositions": [
                {
                    "candidate_handle": "candidate-a",
                    "disposition": "support",
                    "fact_ids": ["A1S3D1F1"],
                }
            ],
        },
        {
            "status": "supported",
            "accepted_fact_ids": ["A1S1D1F1", "A1S3D1F1"],
            "candidate_updates": ["The Moon Award is supported."],
            "candidate_rejections": [],
            "contradictions": [],
            "remaining_gap": None,
            "suggested_next_investigation": None,
            "candidate_fact_ids": ["A1S1D1F1", "A1S3D1F1"],
            "candidate_dispositions": [
                {
                    "candidate_handle": "candidate-a",
                    "disposition": "support",
                    "fact_ids": ["A1S1D1F1", "A1S3D1F1"],
                }
            ],
        },
        {
            "answer": "Moon Award",
            "evidence_status": "supported",
            "cited_fact_ids": ["A1S3D1F1"],
            "unresolved": [],
            "candidate_handles": ["candidate-a"],
            "answer_candidate_handle": "candidate-a",
        },
    ]


def _zero_progress_payloads() -> list[dict[str, object]]:
    return [
        {
            "assignment_id": "A1",
            "parent_need_ids": ["R1"],
            "need": "Find direct evidence naming the funding award.",
            "initial_query": "alpha proof funding award",
        },
        _extraction(None),
        {
            "status": "missing",
            "relevant_fact_ids": ["D0F1"],
            "candidate_updates": [],
            "contradictions": [],
            "remaining_gap": "No direct evidence was found.",
            "next_query": "beta evidence award",
            "closing_search_justification": None,
        },
        _extraction(None),
        {
            "status": "missing",
            "relevant_fact_ids": ["D0F1"],
            "candidate_updates": ["A different candidate is now plausible."],
            "contradictions": [],
            "remaining_gap": "No direct evidence was found.",
            "next_query": "gamma proof Moon Award",
            "closing_search_justification": None,
        },
        {
            "answer": "Moon Award",
            "evidence_status": "best_effort",
            "cited_fact_ids": [],
            "unresolved": ["No grounded answer evidence was recovered."],
        },
    ]


def test_run_qid_reflects_each_round_and_unlocks_grounded_third_search(
    tmp_path: Path,
) -> None:
    provider = _OrderedProvider(_progress_payloads())
    cache = LLMResponseCache(_MemoryStore(), namespace="test-v1")

    result = run_qid(
        _runtime_pool(),
        run_dir=tmp_path / "run",
        cache=cache,
        provider_call=provider,
        cost_budget=CostBudget(0.10),
        limits=SubresearcherLimits(
            max_searches=3,
            documents_per_search=1,
            max_documents=3,
        ),
    )

    assert result.answer.answer == "Moon Award"
    assert result.answer.evidence_status == "supported"
    assert result.packet.usage.searches == 3
    assert result.packet.usage.documents == 3
    assert len(result.packet.attempted_queries) == 3
    assert [item.query for item in result.packet.attempted_queries] == [
        "alpha proof funding award",
        "beta evidence award",
        "gamma proof Moon Award",
    ]
    assert [item.document_id for item in result.packet.documents] == [
        "D1",
        "D2",
        "D3",
    ]
    assert [item.relevant for item in result.packet.documents] == [True, False, True]
    assert result.usage.provider_calls == 9
    assert len(list((tmp_path / "run").glob("search-*/reflection.json"))) == 3


def test_run_qid_packet_only_skips_final_answer_and_answer_checkpoint(
    tmp_path: Path,
) -> None:
    provider = _OrderedProvider(_progress_payloads()[:-1])
    run_dir = tmp_path / "run"

    result = run_qid(
        _runtime_pool(),
        run_dir=run_dir,
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
        provider_call=provider,
        cost_budget=CostBudget(0.10),
        limits=SubresearcherLimits(3, 1, 3),
        generate_answer=False,
    )

    assert result.answer is None
    assert result.answer_evidence_sha256 is None
    assert result.packet_evidence_sha256
    assert result.usage.provider_calls == 8
    assert (run_dir / "evidence-packet.json").is_file()
    assert not (run_dir / "answer.json").exists()
    summary = json.loads((run_dir / "result-summary.json").read_text())
    assert summary["answer_evidence_sha256"] is None
    assert summary["packet_evidence_sha256"] == result.packet_evidence_sha256
    assert summary["evidence_status"] is None


def test_run_qid_retries_supported_packet_that_retains_a_contradiction(
    tmp_path: Path,
) -> None:
    invalid_packet = {
        "status": "supported",
        "accepted_fact_ids": ["A1S1D1F1"],
        "candidate_fact_ids": ["A1S1D1F1"],
        "candidate_dispositions": [
            {
                "candidate_handle": "candidate-a",
                "disposition": "support",
                "fact_ids": ["A1S1D1F1"],
                "relationship_ids": [],
            }
        ],
        "candidate_updates": [],
        "candidate_rejections": [],
        "contradictions": ["A conflicting source remains unresolved."],
        "remaining_gap": None,
        "suggested_next_investigation": None,
    }
    valid_packet = {
        **invalid_packet,
        "status": "partial",
        "remaining_gap": "Resolve the conflicting source.",
    }
    provider = _OrderedProvider(
        [
            {
                "assignment_id": "A1",
                "parent_need_ids": ["R1"],
                "need": "Find direct evidence naming the funding award.",
                "initial_query": "alpha proof funding award",
            },
            _extraction(
                "F1",
                "Candidate A has supporting evidence.",
                "Alpha proof",
            ),
            {
                "status": "partial",
                "relevant_fact_ids": ["A1S1D1F1"],
                "candidate_updates": [],
                "contradictions": ["A conflicting source remains unresolved."],
                "source_conflicts": [
                    {
                        "fact_id_a": "A1S1D1F1",
                        "fact_id_b": "D0F1",
                        "description": "A conflicting source remains unresolved.",
                    }
                ],
                "remaining_gap": "Resolve the conflicting source.",
                "next_query": None,
                "closing_search_justification": None,
                "candidate_dispositions": [
                    {
                        "candidate_handle": "candidate-a",
                        "disposition": "support",
                        "fact_ids": ["A1S1D1F1"],
                        "relationship_ids": [],
                    }
                ],
            },
            invalid_packet,
            valid_packet,
            {
                "answer": "Candidate A",
                "evidence_status": "partial",
                "cited_fact_ids": ["A1S1D1F1"],
                "unresolved": ["Resolve the conflicting source."],
                "candidate_handles": ["candidate-a"],
                "answer_candidate_handle": "candidate-a",
            },
        ]
    )
    store = _MemoryStore()

    result = run_qid(
        _runtime_pool(),
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(store, namespace="test-v1"),
        provider_call=provider,
        cost_budget=CostBudget(0.10),
        limits=SubresearcherLimits(1, 1, 1),
    )

    assert result.packet.status == "partial"
    assert result.packet.contradictions == ("A conflicting source remains unresolved.",)
    assert len(provider.requests) == 6
    assert [
        request["response_format"]["json_schema"]["name"]  # type: ignore[index]
        for request in provider.requests
    ].count("evidence_packet") == 2
    # Five complete response records plus the informed-retry repair index.
    assert len(store.objects) == 6


def test_run_qid_uses_injected_searcher_for_each_reflected_query(
    tmp_path: Path,
) -> None:
    pool = _runtime_pool()
    calls: list[tuple[str, set[str], int]] = []

    def search(
        value: object,
        query: str,
        *,
        seen_docids: set[str],
        limit: int,
    ) -> tuple[object, ...]:
        assert value is pool
        calls.append((query, set(seen_docids), limit))
        return RUNNER.select_cached_documents(
            pool,
            query,
            seen_docids=seen_docids,
            limit=limit,
        )

    result = run_qid(
        pool,
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
        provider_call=_OrderedProvider(_progress_payloads()),
        cost_budget=CostBudget(0.10),
        limits=SubresearcherLimits(3, 1, 3),
        document_search=search,
    )

    assert result.packet.usage.searches == 3
    assert [query for query, _seen, _limit in calls] == [
        "alpha proof funding award",
        "beta evidence award",
        "gamma proof Moon Award",
    ]
    assert [limit for _query, _seen, limit in calls] == [1, 1, 1]
    assert calls[0][1] == {"D0"}
    assert calls[1][1] == {"D0", "D1"}
    assert calls[2][1] == {"D0", "D1", "D2"}


def test_run_qid_notifies_contextual_searcher_at_assignment_boundary(
    tmp_path: Path,
) -> None:
    pool = _runtime_pool()

    class ContextualSearch:
        def __init__(self) -> None:
            self.assignments: list[object] = []

        def begin_assignment(self, value: object, assignment: object) -> None:
            assert value is pool
            self.assignments.append(assignment)

        def __call__(
            self,
            value: object,
            query: str,
            *,
            seen_docids: set[str],
            limit: int,
        ) -> tuple[object, ...]:
            assert value is pool
            return RUNNER.select_cached_documents(
                pool,
                query,
                seen_docids=seen_docids,
                limit=limit,
            )

    search = ContextualSearch()
    run_qid(
        pool,
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
        provider_call=_OrderedProvider(_progress_payloads()),
        cost_budget=CostBudget(0.10),
        limits=SubresearcherLimits(3, 1, 3),
        document_search=search,
    )

    assert len(search.assignments) == 1
    assignment = search.assignments[0]
    assert assignment.assignment_id == "A1"
    assert assignment.parent_need_ids == ("R1",)


def test_raw_document_text_is_seen_only_by_its_extraction_call(tmp_path: Path) -> None:
    provider = _OrderedProvider(_progress_payloads())
    cache = LLMResponseCache(_MemoryStore(), namespace="test-v1")

    run_qid(
        _runtime_pool(),
        run_dir=tmp_path / "run",
        cache=cache,
        provider_call=provider,
        cost_budget=CostBudget(0.10),
        limits=SubresearcherLimits(3, 1, 3),
    )

    prompts_by_name: dict[str, list[str]] = {}
    for request in provider.requests:
        schema = request["response_format"]  # type: ignore[index]
        name = schema["json_schema"]["name"]  # type: ignore[index]
        messages = request["messages"]  # type: ignore[index]
        prompts_by_name.setdefault(name, []).append(messages[-1]["content"])
    assert len(prompts_by_name["document_extraction"]) == 3
    for prompt in prompts_by_name["document_extraction"]:
        terms = ("Alpha proof", "Beta evidence", "Gamma proof")
        assert sum(term in prompt for term in terms) == 1
    for name in ("assignment_plan", "evidence_packet", "final_answer"):
        raw_phrases = (
            "Alpha proof supports",
            "Beta evidence narrows",
            "Gamma proof names",
        )
        assert all(term not in "".join(prompts_by_name[name]) for term in raw_phrases)
    packet_request = next(
        request
        for request in provider.requests
        if request["response_format"]["json_schema"]["name"]  # type: ignore[index]
        == "evidence_packet"
    )
    assert packet_request["max_tokens"] == 8_192
    final_request = next(
        request
        for request in provider.requests
        if request["response_format"]["json_schema"]["name"]  # type: ignore[index]
        == "final_answer"
    )
    assert final_request["max_tokens"] == 8_192
    assert final_request["reasoning"] == {"effort": "medium"}


def test_candidate_restatement_stops_after_second_search(tmp_path: Path) -> None:
    provider = _OrderedProvider(_zero_progress_payloads())
    cache = LLMResponseCache(_MemoryStore(), namespace="test-v1")

    result = run_qid(
        _runtime_pool(),
        run_dir=tmp_path / "run",
        cache=cache,
        provider_call=provider,
        cost_budget=CostBudget(0.10),
        limits=SubresearcherLimits(3, 1, 3),
    )

    assert result.packet.usage.searches == 2
    assert result.answer.answer == "Moon Award"
    assert result.answer.evidence_status == "best_effort"
    assert result.answer.cited_fact_ids == ()
    assert result.packet.suggested_next_investigation is None
    assert result.packet.suggested_strategy_justified is False
    assert len(provider.requests) == 6
    assert all(
        request["response_format"]["json_schema"]["name"]  # type: ignore[index]
        != "evidence_packet"
        for request in provider.requests
    )


def _conflicting_award_pool():
    pool = _runtime_pool()
    facts = (
        replace(
            pool.original_facts[0],
            claim="The paper was funded by Moon Award.",
            exact_quote="Moon Award",
        ),
        OriginalFact(
            "D0F2",
            "The same paper was funded by Star Award instead.",
            "Star Award",
            "P00",
            ("R1",),
        ),
    )
    return replace(pool, original_facts=facts, original_fact_ids=("D0F1", "D0F2"))


def test_supported_reflection_with_contradiction_is_retried_before_stopping(
    tmp_path: Path,
) -> None:
    payloads: list[dict[str, object]] = [
        {
            "assignment_id": "A1",
            "parent_need_ids": ["R1"],
            "need": "Find direct evidence naming the funding award.",
            "initial_query": "alpha proof funding award",
        },
        _extraction(None),
        {
            "status": "missing",
            "relevant_fact_ids": [],
            "candidate_updates": [],
            "contradictions": [],
            "remaining_gap": "No direct evidence was found.",
            "next_query": "beta evidence award",
            "closing_search_justification": None,
        },
        _extraction("F1", "Candidate A has conflicting evidence.", "Beta evidence"),
        {
            "status": "supported",
            "relevant_fact_ids": ["A1S2D1F1"],
            "candidate_updates": [],
            "contradictions": ["Two sources name different awards."],
            "source_conflicts": [
                {
                    "fact_id_a": "D0F1",
                    "fact_id_b": "D0F2",
                    "description": "Two sources name different awards.",
                }
            ],
            "remaining_gap": "Resolve which award is correct.",
            "next_query": None,
            "closing_search_justification": None,
            "candidate_dispositions": [
                {
                    "candidate_handle": "candidate-a",
                    "disposition": "support",
                    "fact_ids": ["A1S2D1F1"],
                    "relationship_ids": [],
                }
            ],
        },
        {
            "status": "contradicted",
            "relevant_fact_ids": ["A1S2D1F1"],
            "candidate_updates": [],
            "contradictions": ["Two sources name different awards."],
            "source_conflicts": [
                {
                    "fact_id_a": "D0F1",
                    "fact_id_b": "D0F2",
                    "description": "Two sources name different awards.",
                }
            ],
            "remaining_gap": "Resolve which award is correct.",
            "next_query": "gamma proof Moon Award",
            "closing_search_justification": None,
            "candidate_dispositions": [
                {
                    "candidate_handle": "candidate-a",
                    "disposition": "uncertain",
                    "fact_ids": ["A1S2D1F1"],
                    "relationship_ids": [],
                }
            ],
        },
        _extraction("F1", "The award is the Moon Award.", "Moon Award"),
        {
            "status": "supported",
            "relevant_fact_ids": ["A1S3D1F1"],
            "candidate_updates": [],
            "contradictions": [],
            "remaining_gap": "",
            "next_query": None,
            "closing_search_justification": None,
            "candidate_dispositions": [
                {
                    "candidate_handle": "candidate-a",
                    "disposition": "support",
                    "fact_ids": ["A1S3D1F1"],
                    "relationship_ids": [],
                }
            ],
        },
        {
            "status": "partial",
            "accepted_fact_ids": ["A1S3D1F1"],
            "candidate_updates": [],
            "candidate_rejections": [],
            "contradictions": ["Two sources name different awards."],
            "remaining_gap": (
                "The earlier source conflict has not been explicitly resolved."
            ),
            "suggested_next_investigation": None,
            "candidate_fact_ids": ["A1S3D1F1"],
            "candidate_dispositions": [
                {
                    "candidate_handle": "candidate-a",
                    "disposition": "support",
                    "fact_ids": ["A1S3D1F1"],
                    "relationship_ids": [],
                }
            ],
        },
        {
            "answer": "Tentative: Moon Award",
            "evidence_status": "partial",
            "cited_fact_ids": ["A1S3D1F1"],
            "unresolved": ["The source conflict remains unresolved."],
            "candidate_handles": ["candidate-a"],
            "answer_candidate_handle": "candidate-a",
        },
    ]
    provider = _OrderedProvider(payloads)

    result = run_qid(
        _conflicting_award_pool(),
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
        provider_call=provider,
        cost_budget=CostBudget(0.10),
        limits=SubresearcherLimits(3, 1, 3),
    )

    assert result.packet.usage.searches == 3
    assert result.packet.status == "partial"
    assert result.packet.contradictions == ("Two sources name different awards.",)
    assert [
        request["response_format"]["json_schema"]["name"]  # type: ignore[index]
        for request in provider.requests
    ].count("worker_reflection") == 4


def test_repeated_contradiction_does_not_unlock_third_search(
    tmp_path: Path,
) -> None:
    repeated = "Two sources name different awards."
    payloads: list[dict[str, object]] = [
        {
            "assignment_id": "A1",
            "parent_need_ids": ["R1"],
            "need": "Find direct evidence naming the funding award.",
            "initial_query": "alpha proof funding award",
        },
        _extraction(None),
        {
            "status": "contradicted",
            "relevant_fact_ids": [],
            "candidate_updates": [],
            "contradictions": [repeated],
            "source_conflicts": [
                {"fact_id_a": "D0F1", "fact_id_b": "D0F2", "description": repeated}
            ],
            "remaining_gap": "Resolve the conflicting award names.",
            "next_query": "beta evidence award",
            "closing_search_justification": None,
        },
        _extraction(None),
        {
            "status": "contradicted",
            "relevant_fact_ids": [],
            "candidate_updates": [],
            "contradictions": [repeated],
            "source_conflicts": [
                {"fact_id_a": "D0F1", "fact_id_b": "D0F2", "description": repeated}
            ],
            "remaining_gap": "The same conflict remains unresolved.",
            "next_query": "gamma proof Moon Award",
            "closing_search_justification": None,
        },
        {
            "answer": "Moon Award",
            "evidence_status": "best_effort",
            "cited_fact_ids": [],
            "unresolved": ["The award remains unsupported."],
        },
    ]
    provider = _OrderedProvider(payloads)

    result = run_qid(
        _conflicting_award_pool(),
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
        provider_call=provider,
        cost_budget=CostBudget(0.10),
        limits=SubresearcherLimits(3, 1, 3),
    )

    assert result.packet.usage.searches == 2


def test_cached_replay_makes_zero_provider_calls(tmp_path: Path) -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace="test-v1")
    original = run_qid(
        _runtime_pool(),
        run_dir=tmp_path / "original",
        cache=cache,
        provider_call=_OrderedProvider(_progress_payloads()),
        cost_budget=CostBudget(0.10),
        limits=SubresearcherLimits(3, 1, 3),
    )

    def no_provider(_body: object) -> tuple[dict[str, object], float]:
        raise AssertionError("cached replay called the provider")

    replay = run_qid(
        _runtime_pool(),
        run_dir=tmp_path / "replay",
        cache=cache,
        provider_call=no_provider,
        cost_budget=CostBudget(0.10),
        limits=SubresearcherLimits(3, 1, 3),
    )

    assert replay.usage.provider_calls == 0
    assert replay.usage.cache_hits == 9
    assert replay.usage.cost_usd == 0
    assert replay.answer_evidence_sha256 == original.answer_evidence_sha256
    assert replay.packet_evidence_sha256 == original.packet_evidence_sha256


def test_cost_reservation_fails_before_provider_call(tmp_path: Path) -> None:
    provider = _OrderedProvider(_progress_payloads())
    cache = LLMResponseCache(_MemoryStore(), namespace="test-v1")

    with pytest.raises(CostCapExceeded):
        run_qid(
            _runtime_pool(),
            run_dir=tmp_path / "run",
            cache=cache,
            provider_call=provider,
            cost_budget=CostBudget(0.000001),
            limits=SubresearcherLimits(3, 1, 3),
        )

    assert provider.requests == []


@pytest.mark.parametrize(
    "response_type",
    (
        RUNNER.AssignmentPlan,
        RUNNER.ExtractionPayload,
        RUNNER.WorkerReflection,
        RUNNER.PacketSynthesis,
        RUNNER.FinalAnswerPayload,
    ),
)
def test_strict_response_schema_closes_every_object(
    response_type: type[object],
) -> None:
    schema = RUNNER._response_format("test_schema", response_type)["json_schema"][
        "schema"
    ]
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    pending: list[object] = [schema]
    object_count = 0
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if value.get("type") == "object":
                object_count += 1
                assert value.get("additionalProperties") is False
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    assert object_count > 0


def test_packet_synthesis_rejects_supported_status_without_new_fact() -> None:
    synthesis = RUNNER.PacketSynthesis(
        status="partial",
        accepted_fact_ids=(),
        candidate_updates=(),
        candidate_rejections=(),
        contradictions=(),
        remaining_gap="The delegated evidence remains missing.",
        suggested_next_investigation=None,
    )

    with pytest.raises(ValueError, match="requires an accepted fact"):
        RUNNER._validate_packet_synthesis(
            synthesis,
            relevant_fact_ids=set(),
        )


def test_packet_fallback_keeps_only_grounded_new_fact_ids() -> None:
    repaired = RUNNER._repair_packet_synthesis(
        RUNNER.PacketSynthesis(
            status="supported",
            accepted_fact_ids=("R2D9F1", "A1S1D2F1"),
            candidate_updates=("Candidate remains viable.",),
            candidate_rejections=(),
            contradictions=(),
            remaining_gap=None,
            suggested_next_investigation=None,
        ),
        relevant_fact_ids={"A1S1D2F1"},
    )

    assert repaired.status == "supported"
    assert repaired.accepted_fact_ids == ("A1S1D2F1",)
    RUNNER._validate_packet_synthesis(
        repaired,
        relevant_fact_ids={"A1S1D2F1"},
    )


def test_packet_fallback_downgrades_when_no_grounded_new_id_remains() -> None:
    repaired = RUNNER._repair_packet_synthesis(
        RUNNER.PacketSynthesis(
            status="supported",
            accepted_fact_ids=("R2D9F1",),
            candidate_updates=(),
            candidate_rejections=(),
            contradictions=(),
            remaining_gap=None,
            suggested_next_investigation=None,
        ),
        relevant_fact_ids={"A1S1D2F1"},
    )

    assert repaired.status == "missing"
    assert repaired.accepted_fact_ids == ()
    assert repaired.remaining_gap
    RUNNER._validate_packet_synthesis(
        repaired,
        relevant_fact_ids={"A1S1D2F1"},
    )


def test_packet_fallback_downgrades_supported_with_contradictions() -> None:
    repaired = RUNNER._repair_packet_synthesis(
        RUNNER.PacketSynthesis(
            status="supported",
            accepted_fact_ids=("A1S1D2F1",),
            candidate_updates=(),
            candidate_rejections=(),
            contradictions=("A conflict remains.",),
            remaining_gap=None,
            suggested_next_investigation=None,
        ),
        relevant_fact_ids={"A1S1D2F1"},
    )

    assert repaired.status == "partial"
    assert repaired.remaining_gap
    RUNNER._validate_packet_synthesis(
        repaired,
        relevant_fact_ids={"A1S1D2F1"},
    )


def test_luna_request_uses_requestable_alias_and_supported_controls() -> None:
    request = RUNNER._build_structured_request(
        response_name="assignment_plan",
        response_type=RUNNER.AssignmentPlan,
        system_prompt="System prompt.",
        user_prompt="User prompt.",
        max_tokens=100,
    )

    assert request["model"] == "openai/gpt-5.6-luna"
    assert request["seed"] == RUNNER.REQUEST_SEED
    assert "temperature" not in request


def test_domain_invalid_structured_response_is_not_cached() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace="test-v1")
    provider = _OrderedProvider(
        [
            {
                "answer": "Candidate",
                "evidence_status": "best_effort",
                "cited_fact_ids": [],
                "unresolved": ["Evidence is missing."],
            },
            {
                "answer": "Candidate",
                "evidence_status": "best_effort",
                "cited_fact_ids": [],
                "unresolved": ["Evidence is missing."],
            },
        ]
    )

    def reject(_payload: object) -> None:
        raise ValueError("domain rejected payload")

    with pytest.raises(RUNNER.ProviderResponseError, match="domain-invalid"):
        RUNNER._structured_call(
            response_name="final_answer",
            response_type=RUNNER.FinalAnswerPayload,
            system_prompt="System prompt.",
            user_prompt="User prompt.",
            max_tokens=1_000,
            cache=cache,
            provider_call=provider,
            cost_budget=CostBudget(0.10),
            payload_validator=reject,
        )

    assert store.objects == {}
    assert len(provider.requests) == 2


def test_domain_invalid_structured_response_can_be_repaired() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace="test-v1")
    provider = _OrderedProvider(
        [
            {
                "answer": "Candidate",
                "evidence_status": "supported",
                "cited_fact_ids": ["F1"],
                "unresolved": ["One link remains unresolved."],
            },
            {
                "answer": "Candidate",
                "evidence_status": "partial",
                "cited_fact_ids": ["F1"],
                "unresolved": ["One link remains unresolved."],
            },
        ]
    )

    def validate(payload: RUNNER.FinalAnswerPayload) -> None:
        RUNNER._validate_final_payload(payload, allowed_fact_ids={"F1"})

    result = RUNNER._structured_call(
        response_name="final_answer",
        response_type=RUNNER.FinalAnswerPayload,
        system_prompt="System prompt.",
        user_prompt="User prompt.",
        max_tokens=1_000,
        cache=cache,
        provider_call=provider,
        cost_budget=CostBudget(0.10),
        payload_validator=validate,
    )

    assert result.payload.evidence_status == "partial"
    assert result.provider_calls == 2
    # The repaired response and its deterministic repair index are cached.
    assert len(store.objects) == 2


def test_domain_fallback_is_validated_and_not_cached_after_retry_exhaustion() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace="test-v1")
    invalid = {
        "answer": "Candidate",
        "evidence_status": "supported",
        "cited_fact_ids": ["F1"],
        "unresolved": ["One link remains unresolved."],
    }
    provider = _OrderedProvider([invalid, invalid])

    def validate(payload: RUNNER.FinalAnswerPayload) -> None:
        RUNNER._validate_final_payload(payload, allowed_fact_ids={"F1"})

    def fallback(payload: RUNNER.FinalAnswerPayload) -> RUNNER.FinalAnswerPayload:
        return RUNNER.FinalAnswerPayload(
            answer=payload.answer,
            evidence_status="partial",
            cited_fact_ids=payload.cited_fact_ids,
            unresolved=payload.unresolved,
        )

    result = RUNNER._structured_call(
        response_name="final_answer",
        response_type=RUNNER.FinalAnswerPayload,
        system_prompt="System prompt.",
        user_prompt="User prompt.",
        max_tokens=1_000,
        cache=cache,
        provider_call=provider,
        cost_budget=CostBudget(0.10),
        payload_validator=validate,
        domain_fallback=fallback,
    )

    assert result.payload.evidence_status == "partial"
    assert result.provider_calls == 2
    assert len(store.objects) == 0


def test_truncated_structured_response_retries_with_larger_budget() -> None:
    store = _MemoryStore()
    cache = LLMResponseCache(store, namespace="test-v1")
    requests: list[dict[str, object]] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        assert isinstance(body, dict)
        requests.append(body)
        content = (
            '{"answer":'
            if len(requests) == 1
            else json.dumps(
                {
                    "answer": "Moon Award",
                    "evidence_status": "supported",
                    "cited_fact_ids": ["F1"],
                    "unresolved": [],
                }
            )
        )
        return (
            {
                "model": RUNNER.MODEL_ID,
                "provider": "OpenAI",
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "cost": 0.001,
                },
                "choices": [{"message": {"content": content}}],
            },
            0.01,
        )

    result = RUNNER._structured_call(
        response_name="final_answer",
        response_type=RUNNER.FinalAnswerPayload,
        system_prompt="System prompt.",
        user_prompt="User prompt.",
        max_tokens=1_000,
        cache=cache,
        provider_call=provider,
        cost_budget=CostBudget(0.10),
    )

    assert result.payload.answer == "Moon Award"
    assert result.provider_calls == 2
    assert result.prompt_tokens == 200
    assert result.completion_tokens == 40
    assert result.latency_ms == 20
    assert result.cost_usd == pytest.approx(0.002)
    assert [request["max_tokens"] for request in requests] == [1_000, 2_000]
    assert [request["seed"] for request in requests] == [
        RUNNER.REQUEST_SEED,
        RUNNER.REQUEST_SEED + 1,
    ]
    assert len(store.objects) == 1

    replay = RUNNER._structured_call(
        response_name="final_answer",
        response_type=RUNNER.FinalAnswerPayload,
        system_prompt="System prompt.",
        user_prompt="User prompt.",
        max_tokens=1_000,
        cache=cache,
        provider_call=lambda _body: (_ for _ in ()).throw(
            AssertionError("cached retry performed a provider call")
        ),
        cost_budget=CostBudget(0.10),
    )

    assert replay.cache_hit is True
    assert replay.provider_calls == 0


def test_schema_fallback_is_validated_after_two_truncated_responses() -> None:
    store = _MemoryStore()
    requests: list[object] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        requests.append(body)
        return (
            {
                "model": RUNNER.MODEL_ID,
                "provider": "OpenAI",
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "cost": 0.001,
                },
                "choices": [{"message": {"content": '{"answer":'}}],
            },
            0.01,
        )

    fallback = RUNNER.FinalAnswerPayload(
        answer="The available evidence is insufficient.",
        evidence_status="best_effort",
        cited_fact_ids=(),
        unresolved=("No validated structured answer was returned.",),
    )
    result = RUNNER._structured_call(
        response_name="final_answer",
        response_type=RUNNER.FinalAnswerPayload,
        system_prompt="System prompt.",
        user_prompt="User prompt.",
        max_tokens=1_000,
        cache=LLMResponseCache(store, namespace="test-v1"),
        provider_call=provider,
        cost_budget=CostBudget(0.10),
        payload_validator=lambda payload: RUNNER._validate_final_payload(
            payload,
            allowed_fact_ids=set(),
        ),
        schema_fallback=lambda: fallback,
    )

    assert result.payload == fallback
    assert result.provider_calls == 2
    assert len(requests) == 2
    assert len(store.objects) == 0


def test_non_text_structured_content_uses_bounded_retry() -> None:
    store = _MemoryStore()
    requests: list[object] = []

    def provider(body: object) -> tuple[dict[str, object], float]:
        requests.append(body)
        content: object = None
        if len(requests) == 2:
            content = json.dumps(
                {
                    "answer": "Candidate",
                    "evidence_status": "best_effort",
                    "cited_fact_ids": [],
                    "unresolved": ["Evidence remains incomplete."],
                }
            )
        return (
            {
                "model": RUNNER.MODEL_ID,
                "provider": "OpenAI",
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "cost": 0.001,
                },
                "choices": [{"message": {"content": content}}],
            },
            0.01,
        )

    result = RUNNER._structured_call(
        response_name="final_answer",
        response_type=RUNNER.FinalAnswerPayload,
        system_prompt="System prompt.",
        user_prompt="User prompt.",
        max_tokens=1_000,
        cache=LLMResponseCache(store, namespace="test-v1"),
        provider_call=provider,
        cost_budget=CostBudget(0.10),
    )

    assert result.payload.evidence_status == "best_effort"
    assert result.provider_calls == 2
    assert len(store.objects) == 1


def test_assignment_query_length_enforces_focused_bound() -> None:
    pool = _runtime_pool()
    query = " ".join(f"anchor{index}" for index in range(40))
    plan = RUNNER.AssignmentPlan(
        assignment_id="A1",
        parent_need_ids=("R1",),
        need="Find the missing target fact.",
        initial_query=query,
    )

    with pytest.raises(ValueError, match="3 to 24 words"):
        RUNNER._validate_assignment(plan, pool)


def test_generic_research_prompts_reconcile_evidence_and_focus_followups() -> None:
    assert "harmless variation" in RUNNER._COORDINATOR_SYSTEM
    assert "one missing evidence target at a time" in RUNNER._REFLECTION_SYSTEM
    assert "remains unresolved" in RUNNER._PACKET_SYSTEM
    assert "independently sourced" in RUNNER._REFLECTION_SYSTEM


def test_assignment_must_target_exactly_one_parent_need() -> None:
    pool = replace(
        _runtime_pool(),
        original_requirements=(
            OriginalRequirement("R1", "Find the funding award."),
            OriginalRequirement("R2", "Find the publication year."),
        ),
    )
    plan = RUNNER.AssignmentPlan(
        assignment_id="A1",
        parent_need_ids=("R1", "R2"),
        need="Find the award and publication year.",
        initial_query="candidate award publication year",
    )

    with pytest.raises(ValueError, match="exactly one parent need"):
        RUNNER._validate_assignment(plan, pool)


def test_coordinator_reassesses_sequentially_after_each_worker(
    tmp_path: Path,
) -> None:
    pool = replace(
        _runtime_pool(),
        original_requirements=(
            OriginalRequirement("R1", "Find the funding award."),
            OriginalRequirement("R2", "Find the publication year."),
        ),
    )
    payloads: list[dict[str, object]] = [
        {
            "decision": "delegate",
            "requirements": [
                {
                    "requirement_id": "R1",
                    "need": "Find the funding award.",
                    "status": "missing",
                    "support_fact_ids": [],
                    "contradictions": [],
                },
                {
                    "requirement_id": "R2",
                    "need": "Find the publication year.",
                    "status": "missing",
                    "support_fact_ids": [],
                    "contradictions": [],
                },
            ],
            "assignment": {
                "assignment_id": "A1",
                "parent_need_ids": ["R1"],
                "need": "Find direct evidence naming the funding award.",
                "initial_query": "alpha proof funding award",
            },
            "rationale": "The funding award is the first missing need.",
        },
        _extraction("F1", "The award has direct support.", "Alpha proof"),
        {
            "status": "supported",
            "relevant_fact_ids": ["A1S1D1F1"],
            "candidate_updates": ["The award is supported."],
            "contradictions": [],
            "remaining_gap": "",
            "next_query": None,
            "closing_search_justification": None,
            "candidate_dispositions": [
                {
                    "candidate_handle": "candidate-a",
                    "disposition": "support",
                    "fact_ids": ["A1S1D1F1"],
                    "relationship_ids": [],
                }
            ],
        },
        {
            "status": "supported",
            "accepted_fact_ids": ["A1S1D1F1"],
            "candidate_updates": ["The award is supported."],
            "candidate_rejections": [],
            "contradictions": [],
            "remaining_gap": None,
            "suggested_next_investigation": None,
            "candidate_fact_ids": ["A1S1D1F1"],
            "candidate_dispositions": [
                {
                    "candidate_handle": "candidate-a",
                    "disposition": "support",
                    "fact_ids": ["A1S1D1F1"],
                    "relationship_ids": [],
                }
            ],
        },
        {
            "decision": "delegate",
            "requirements": [
                {
                    "requirement_id": "R1",
                    "need": "Find the funding award.",
                    "status": "supported",
                    "support_fact_ids": ["A1S1D1F1"],
                    "contradictions": [],
                    "candidate_dispositions": [
                        {
                            "candidate_handle": "candidate-a",
                            "disposition": "support",
                            "fact_ids": ["A1S1D1F1"],
                            "relationship_ids": [],
                        }
                    ],
                },
                {
                    "requirement_id": "R2",
                    "need": "Find the publication year.",
                    "status": "missing",
                    "support_fact_ids": [],
                    "contradictions": [],
                },
            ],
            "assignment": {
                "assignment_id": "A2",
                "parent_need_ids": ["R2"],
                "need": "Find direct evidence of the publication year.",
                "initial_query": "beta evidence publication year",
            },
            "rationale": "The year is the next missing need.",
        },
        {
            "facts": [
                {
                    "fact_id": "F1",
                    "claim": "The publication year has direct support.",
                    "exact_quote": "Beta evidence",
                    "passage_handle": "P1",
                    "requirement_ids": ["R2"],
                }
            ],
            "requirement_updates": [],
        },
        {
            "status": "supported",
            "relevant_fact_ids": ["A2S1D1F1"],
            "candidate_updates": ["The publication year is supported."],
            "contradictions": [],
            "remaining_gap": "",
            "next_query": None,
            "closing_search_justification": None,
            "candidate_dispositions": [
                {
                    "candidate_handle": "candidate-a",
                    "disposition": "support",
                    "fact_ids": ["A2S1D1F1"],
                    "relationship_ids": [],
                }
            ],
        },
        {
            "status": "supported",
            "accepted_fact_ids": ["A2S1D1F1"],
            "candidate_updates": ["The publication year is supported."],
            "candidate_rejections": [],
            "contradictions": [],
            "remaining_gap": None,
            "suggested_next_investigation": None,
            "candidate_fact_ids": ["A2S1D1F1"],
            "candidate_dispositions": [
                {
                    "candidate_handle": "candidate-a",
                    "disposition": "support",
                    "fact_ids": ["A2S1D1F1"],
                    "relationship_ids": [],
                }
            ],
        },
        {
            "decision": "finalize",
            "requirements": [
                {
                    "requirement_id": "R1",
                    "need": "Find the funding award.",
                    "status": "supported",
                    "support_fact_ids": ["A1S1D1F1"],
                    "contradictions": [],
                },
                {
                    "requirement_id": "R2",
                    "need": "Find the publication year.",
                    "status": "supported",
                    "support_fact_ids": ["A2S1D1F1"],
                    "contradictions": [],
                    "candidate_dispositions": [
                        {
                            "candidate_handle": "candidate-a",
                            "disposition": "support",
                            "fact_ids": ["A2S1D1F1"],
                            "relationship_ids": [],
                        }
                    ],
                },
            ],
            "assignment": None,
            "rationale": "Both delegated needs now have grounded evidence.",
        },
        {
            "answer": "Alpha proof",
            "cited_fact_ids": ["A1S1D1F1", "A2S1D1F1"],
            "candidate_handles": ["candidate-a"],
            "answer_candidate_handle": "candidate-a",
        },
        {
            "value_support": "supported",
            "identity_support": "supported",
            "premise_fact_ids": ["A1S1D1F1", "A2S1D1F1"],
            "assumptions": [],
            "rationale": "Source premises establish the value and candidate.",
        },
    ]
    provider = _OrderedProvider(payloads)

    result = run_coordinated_qid(
        pool,
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
        provider_call=provider,
        cost_budget=CostBudget(RUNNER._finalization_reserve() + 0.50),
        local_limits=SubresearcherLimits(1, 1, 1),
    )

    assert result.answer.evidence_status == "supported"
    assert result.answer.cited_fact_ids == ("A1S1D1F1", "A2S1D1F1")
    assert result.coordinator_steps == 3
    assert result.subresearchers == 2
    assert result.usage.searches == 2
    assert result.usage.documents == 2
    assert result.usage.provider_calls == 11
    assert len(result.accepted_facts) == 2
    assert [row.status for row in result.requirement_ledger] == [
        "supported",
        "supported",
    ]
    assert (tmp_path / "run/step-02/requirement-ledger-after-worker.json").is_file()
    assert {packet.assignment_id for packet in result.packets} == {"A1", "A2"}
    assert len(list((tmp_path / "run").glob("step-*/plan.json"))) == 3


def test_coordinator_reassesses_once_after_zero_progress(tmp_path: Path) -> None:
    payloads: list[dict[str, object]] = [
        {
            "decision": "delegate",
            "requirements": [
                {
                    "requirement_id": "R1",
                    "need": "Find the funding award.",
                    "status": "missing",
                    "support_fact_ids": [],
                    "contradictions": [],
                }
            ],
            "assignment": {
                "assignment_id": "A1",
                "parent_need_ids": ["R1"],
                "need": "Find direct evidence naming the funding award.",
                "initial_query": "alpha proof funding award",
            },
            "rationale": "The missing award is the strongest atomic need.",
        },
        _extraction(None),
        {
            "status": "missing",
            "relevant_fact_ids": [],
            "candidate_updates": [],
            "contradictions": [],
            "remaining_gap": "No direct award evidence was found.",
            "next_query": "beta evidence funding award",
            "closing_search_justification": None,
        },
        {
            "decision": "finalize",
            "requirements": [
                {
                    "requirement_id": "R1",
                    "need": "Find the funding award.",
                    "status": "missing",
                    "support_fact_ids": [],
                    "contradictions": [],
                }
            ],
            "assignment": None,
            "rationale": "The bounded attempt found no grounded evidence.",
        },
        {
            "answer": "Moon Award",
            "cited_fact_ids": [],
            "answer_kind": "insufficient_evidence",
        },
    ]
    provider = _OrderedProvider(payloads)

    result = run_coordinated_qid(
        _runtime_pool(),
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
        provider_call=provider,
        cost_budget=CostBudget(RUNNER._finalization_reserve() + 0.50),
        local_limits=SubresearcherLimits(1, 1, 1),
    )

    coordinator_calls = [
        request
        for request in provider.requests
        if request["response_format"]["json_schema"]["name"]  # type: ignore[index]
        == "coordinator_plan_v2"
    ]
    assert len(coordinator_calls) == 2
    assert result.coordinator_steps == 2
    assert result.subresearchers == 1
    assert result.accepted_facts == ()
    assert result.answer.evidence_status == "best_effort"
    assert result.answer.cited_fact_ids == ()
    assert result.answer.unresolved == (
        "R1: Find the funding award.",
        "The requested answer remains unresolved.",
    )
    assert all(
        request["response_format"]["json_schema"]["name"]  # type: ignore[index]
        != "evidence_packet"
        for request in provider.requests
    )


def test_coordinator_explores_untried_needs_then_stops_zero_yield(
    tmp_path: Path,
) -> None:
    requirements = [
        {
            "requirement_id": f"R{index}",
            "need": f"Find missing evidence {index}.",
            "status": "missing",
            "support_fact_ids": [],
            "contradictions": [],
        }
        for index in range(1, 4)
    ]

    def delegate(index: int) -> dict[str, object]:
        return {
            "decision": "delegate",
            "requirements": requirements,
            "assignment": {
                "assignment_id": f"A{index}",
                "parent_need_ids": [f"R{index}"],
                "need": f"Find direct evidence for need {index}.",
                "initial_query": f"distinct anchor evidence need {index}",
            },
            "rationale": f"Need {index} remains unresolved.",
        }

    zero_reflection = {
        "status": "missing",
        "relevant_fact_ids": [],
        "candidate_updates": [],
        "contradictions": [],
        "remaining_gap": "No relevant evidence was found.",
        "next_query": None,
        "closing_search_justification": None,
    }
    payloads = [
        delegate(1),
        _extraction(None),
        zero_reflection,
        delegate(2),
        _extraction(None),
        zero_reflection,
        delegate(3),
        _extraction(None),
        zero_reflection,
        {
            "decision": "finalize",
            "requirements": requirements,
            "assignment": None,
            "rationale": "All avenues exhausted.",
        },
        {
            "answer": "No grounded result.",
            "cited_fact_ids": [],
            "answer_kind": "insufficient_evidence",
        },
    ]
    provider = _OrderedProvider(payloads)
    pool = replace(
        _runtime_pool(),
        original_requirements=tuple(
            OriginalRequirement(f"R{index}", f"Find missing evidence {index}.")
            for index in range(1, 4)
        ),
    )

    result = run_coordinated_qid(
        pool,
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
        provider_call=provider,
        cost_budget=CostBudget(RUNNER._finalization_reserve() + 0.50),
        local_limits=SubresearcherLimits(1, 1, 1),
    )

    coordinator_calls = [
        request
        for request in provider.requests
        if request["response_format"]["json_schema"]["name"]  # type: ignore[index]
        == "coordinator_plan_v2"
    ]
    final_coordinator_prompt = coordinator_calls[-1]["messages"][-1]["content"]
    assert '"delegation_allowed":false' in final_coordinator_prompt
    assert '"question_level_no_progress_stop_reached":true' in (
        final_coordinator_prompt
    )
    assert result.coordinator_steps == 4
    assert result.subresearchers == 3
    assert result.usage.searches == 3
    assert result.usage.documents == 3
    assert (
        sum(
            request["response_format"]["json_schema"]["name"]  # type: ignore[index]
            == "document_extraction"
            for request in provider.requests
        )
        == 3
    )


def test_coordinator_normalizes_over_specified_requirement_by_id() -> None:
    pool = replace(
        _runtime_pool(),
        original_requirements=(
            OriginalRequirement(
                "R1",
                "Establish that AF wrote sections 1-3 and AP wrote 4-5.",
                "partial",
                ("D0F1",),
            ),
        ),
    )
    assessment = RUNNER.RequirementAssessmentPayload(
        requirement_id="R1",
        need=(
            "Establish that AF and AP divided sections 1-3 and 4-5 "
            "without assuming which initials map to each range."
        ),
        status="supported",
        support_fact_ids=("D0F1",),
        contradictions=(),
        candidate_dispositions=(
            RUNNER.CandidateDispositionPayload("candidate-a", "support", ("D0F1",), ()),
        ),
    )

    normalized = RUNNER._validate_requirement_assessments(
        (assessment,),
        current_ledger=RUNNER._initial_requirement_ledger(pool),
        pool=pool,
    )
    assert normalized[0].need == pool.original_requirements[0].need
    assert normalized[0].support_fact_ids == ("D0F1",)


def test_coordinator_can_reassign_an_unresolved_need_with_a_new_query() -> None:
    pool = _runtime_pool()
    plan = RUNNER.CoordinatorPlan(
        decision="delegate",
        requirements=(
            RUNNER.RequirementAssessmentPayload(
                requirement_id="R1",
                need="Find the funding award.",
                status="missing",
                support_fact_ids=(),
                contradictions=(),
            ),
        ),
        assignment=RUNNER.AssignmentPlan(
            assignment_id="A2",
            parent_need_ids=("R1",),
            need="Try the same missing need again.",
            initial_query="different funding award search",
        ),
        rationale="Try again.",
    )

    validated = RUNNER._validate_coordinator_plan(
        plan,
        pool=pool,
        current_ledger=RUNNER._initial_requirement_ledger(pool),
        attempted_queries={"first funding award search"},
        used_assignment_ids={"A1"},
        researched_requirement_ids={"R1"},
    )

    assert validated == plan


def test_worker_prompts_preserve_question_but_exclude_unassigned_facts() -> None:
    pool = replace(
        _runtime_pool(),
        original_fact_ids=("D0F1", "D0F2"),
        original_facts=(
            OriginalFact(
                fact_id="D0F1",
                claim="The funding award remains unknown.",
                exact_quote="funding award",
                passage_id="P0",
                requirement_ids=("R1",),
            ),
            OriginalFact(
                fact_id="D0F2",
                claim="The grounded paper title is Alpha Study.",
                exact_quote="Alpha Study",
                passage_id="P9",
                requirement_ids=("R2",),
            ),
        ),
        original_requirements=(
            OriginalRequirement("R1", "Find the funding award."),
            OriginalRequirement("R2", "Identify the paper.", "supported", ("D0F2",)),
        ),
    )
    document = RUNNER.CachedDocument(
        docid="D1",
        source_locator="D1",
        score=1.0,
        best_passage_id="P1",
        passage_ids=("P1",),
        passages=(pool.passages[0],),
    )
    assignment = RUNNER.AssignmentPlan(
        assignment_id="A1",
        parent_need_ids=("R1",),
        need="Find direct evidence naming the funding award.",
        initial_query="Alpha Study funding award",
    )

    prompt, _handles = RUNNER._document_prompt(
        pool=pool,
        assignment=assignment,
        query=assignment.initial_query,
        document=document,
    )
    payload = json.loads(prompt)

    assert payload["question_context"]["original_question"] == pool.question
    assert payload["question_context"]["question_sha256"] == pool.question_sha256
    assert payload["assignment"]["need"] == (
        "Find direct evidence naming the funding award."
    )
    assert payload["grounded_context_facts"] == [
        {
            "deterministic_rejection": False,
            "basis": "unspecified",
            "assumptions": [],
            "rationale": "",
            "claim": "The funding award remains unknown.",
            "exact_quote": "funding award",
            "fact_id": "D0F1",
            "passage_id": "P0",
            "requirement_ids": ["R1"],
        }
    ]

    reflection = json.loads(
        RUNNER._reflection_prompt(
            pool=pool,
            assignment=assignment,
            query=assignment.initial_query,
            attempted_queries=(assignment.initial_query,),
            selected_documents=(document,),
            prior_facts=(),
            new_facts=(),
            remaining_searches=2,
            remaining_documents=10,
        )
    )
    assert reflection["question_context"]["original_question"] == pool.question
    assert reflection["question_context"]["question_sha256"] == pool.question_sha256
    assert [row["fact_id"] for row in reflection["relevant_original_facts"]] == ["D0F1"]

    packet = json.loads(
        RUNNER._packet_prompt(
            pool=pool,
            assignment=assignment,
            queries=(assignment.initial_query,),
            documents=(document,),
            facts=(),
            reflections=(),
        )
    )
    assert packet["question_context"]["original_question"] == pool.question
    assert packet["question_context"]["question_sha256"] == pool.question_sha256
    assert [row["fact_id"] for row in packet["validated_original_facts"]] == ["D0F1"]

    final_prompt = json.loads(
        RUNNER._final_prompt(
            pool=pool,
            assignment=assignment,
            packet=RUNNER.EvidencePacket(
                assignment_id="A1",
                need=assignment.need,
                status="missing",
                attempted_queries=(),
                documents=(),
                accepted_fact_ids=(),
                candidate_updates=(),
                candidate_rejections=(),
                contradictions=(),
                remaining_gap="No evidence found.",
                suggested_next_investigation=None,
                suggested_strategy_justified=False,
                usage=RUNNER.ResearchUsage(),
            ),
            accepted_facts=(),
        )
    )
    assert final_prompt["question_context"]["original_question"] == pool.question
    assert final_prompt["question_context"]["question_sha256"] == pool.question_sha256
    assert [row["fact_id"] for row in final_prompt["validated_original_facts"]] == [
        "D0F1"
    ]


def test_coordinator_allows_requirement_specific_reextraction_of_prior_document(
    tmp_path: Path,
) -> None:
    passage = _runtime_passage("P0", "D0", "The acknowledgments name the Moon Award.")
    pool = replace(_runtime_pool(), passages=(passage,))
    observed_seen: list[set[str]] = []

    def search(
        _pool: object,
        _query: str,
        *,
        seen_docids: set[str],
        limit: int,
    ) -> tuple[object, ...]:
        observed_seen.append(set(seen_docids))
        if "D0" in seen_docids or limit == 0:
            return ()
        return (
            RUNNER.CachedDocument(
                docid="D0",
                source_locator="D0",
                score=1.0,
                best_passage_id="P0",
                passage_ids=("P0",),
                passages=(passage,),
            ),
        )

    provider = _OrderedProvider(
        [
            {
                "decision": "delegate",
                "requirements": [
                    {
                        "requirement_id": "R1",
                        "need": "Find the funding award.",
                        "status": "missing",
                        "support_fact_ids": [],
                        "contradictions": [],
                    }
                ],
                "assignment": {
                    "assignment_id": "A1",
                    "parent_need_ids": ["R1"],
                    "need": "Re-extract the known document for the award name.",
                    "initial_query": "identified paper acknowledgments funding award",
                },
                "rationale": "The known document may contain the missing fact.",
            },
            _extraction("F1", "The award is the Moon Award.", "Moon Award"),
            {
                "status": "supported",
                "relevant_fact_ids": ["A1S1D1F1"],
                "candidate_updates": [],
                "contradictions": [],
                "remaining_gap": "",
                "next_query": None,
                "closing_search_justification": None,
                "candidate_dispositions": [
                    {
                        "candidate_handle": "candidate-a",
                        "disposition": "support",
                        "fact_ids": ["A1S1D1F1"],
                        "relationship_ids": [],
                    }
                ],
            },
            {
                "status": "supported",
                "accepted_fact_ids": ["A1S1D1F1"],
                "candidate_updates": [],
                "candidate_rejections": [],
                "contradictions": [],
                "remaining_gap": None,
                "suggested_next_investigation": None,
                "candidate_fact_ids": ["A1S1D1F1"],
                "candidate_dispositions": [
                    {
                        "candidate_handle": "candidate-a",
                        "disposition": "support",
                        "fact_ids": ["A1S1D1F1"],
                        "relationship_ids": [],
                    }
                ],
            },
            {
                "decision": "finalize",
                "requirements": [
                    {
                        "requirement_id": "R1",
                        "need": "Find the funding award.",
                        "status": "supported",
                        "support_fact_ids": ["A1S1D1F1"],
                        "contradictions": [],
                        "candidate_dispositions": [
                            {
                                "candidate_handle": "candidate-a",
                                "disposition": "support",
                                "fact_ids": ["A1S1D1F1"],
                                "relationship_ids": [],
                            }
                        ],
                    }
                ],
                "assignment": None,
                "rationale": "The answer-critical need is now supported.",
            },
            {
                "answer": "Moon Award",
                "cited_fact_ids": ["A1S1D1F1"],
                "candidate_handles": ["candidate-a"],
                "answer_candidate_handle": "candidate-a",
            },
            {
                "value_support": "supported",
                "identity_support": "supported",
                "premise_fact_ids": ["A1S1D1F1"],
                "assumptions": [],
                "rationale": "Source premises establish the value and candidate.",
            },
        ]
    )

    result = run_coordinated_qid(
        pool,
        run_dir=tmp_path / "run",
        cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
        provider_call=provider,
        cost_budget=CostBudget(RUNNER._finalization_reserve() + 0.50),
        document_search=search,
        local_limits=SubresearcherLimits(1, 1, 1),
    )

    assert observed_seen == [set()]
    assert result.answer.evidence_status == "supported"


def test_coordinator_cannot_research_a_grounded_contradiction() -> None:
    pool = _runtime_pool()
    plan = RUNNER.CoordinatorPlan(
        decision="delegate",
        requirements=(
            RUNNER.RequirementAssessmentPayload(
                requirement_id="R1",
                need="Find the funding award.",
                status="contradicted",
                support_fact_ids=("D0F1",),
                contradictions=("The grounded source disproves the premise.",),
            ),
        ),
        assignment=RUNNER.AssignmentPlan(
            assignment_id="A1",
            parent_need_ids=("R1",),
            need="Search for a source that makes the premise true.",
            initial_query="alternative funding award claim",
        ),
        rationale="Try to reverse the grounded contradiction.",
    )

    with pytest.raises(ValueError, match="settled need"):
        RUNNER._validate_coordinator_plan(
            plan,
            pool=pool,
            current_ledger=RUNNER._initial_requirement_ledger(pool),
            attempted_queries=set(),
            used_assignment_ids=set(),
            researched_requirement_ids=set(),
        )


def test_coordinator_fallback_delegates_next_unresolved_requirement() -> None:
    pool = replace(
        _runtime_pool(),
        original_requirements=(
            OriginalRequirement("R1", "Find the funding award."),
            OriginalRequirement("R2", "Find the publication year."),
        ),
    )
    ledger = RUNNER._initial_requirement_ledger(pool)

    plan = RUNNER._fallback_coordinator_plan(
        ledger,
        pool=pool,
        attempted_queries=set(),
        used_assignment_ids=set(),
        researched_requirement_ids={"R1"},
        can_delegate=True,
    )

    assert plan.decision == "delegate"
    assert plan.assignment is not None
    assert plan.assignment.parent_need_ids == ("R2",)
    assert plan.assignment.initial_query != pool.question
    validated = RUNNER._validate_coordinator_plan(
        plan,
        pool=pool,
        current_ledger=ledger,
        attempted_queries=set(),
        used_assignment_ids=set(),
        researched_requirement_ids={"R1"},
        can_delegate=True,
    )
    assert validated == plan


def test_coordinator_fallback_finalizes_only_when_delegation_is_blocked() -> None:
    pool = _runtime_pool()
    ledger = RUNNER._initial_requirement_ledger(pool)

    plan = RUNNER._fallback_coordinator_plan(
        ledger,
        pool=pool,
        attempted_queries=set(),
        used_assignment_ids=set(),
        researched_requirement_ids=set(),
        can_delegate=False,
    )

    assert plan.decision == "finalize"
    assert plan.assignment is None


def test_coordinator_rejects_prior_state_that_exhausted_global_budget(
    tmp_path: Path,
) -> None:
    provider = _OrderedProvider([])

    with pytest.raises(ValueError, match="prior searches exceed"):
        run_coordinated_qid(
            replace(_runtime_pool(), prior_searches=14),
            run_dir=tmp_path / "run",
            cache=LLMResponseCache(_MemoryStore(), namespace="test-v1"),
            provider_call=provider,
        cost_budget=CostBudget(RUNNER._finalization_reserve() + 0.50),
        )

    assert provider.requests == []
