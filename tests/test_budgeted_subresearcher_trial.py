from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

RUNNER_PATH = (
    Path(__file__).parents[1] / "scripts/run_budgeted_subresearcher_trial.py"
)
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
                                "passage_id": "P2",
                                "passage_text_sha256": _sha256_text(funded_text),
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
    p2_text = (
        "conflicting content"
        if conflicting_passage
        else funded_text
    )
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
    assert "question" not in json.dumps(manifest)
    output = tmp_path / "private-output" / "frozen.json"
    write_frozen_manifest(output, manifest)
    write_frozen_manifest(output, manifest)

    changed = dict(manifest)
    changed["max_cost_usd"] = 0.20
    with pytest.raises(RuntimeError, match="immutable"):
        write_frozen_manifest(output, changed)
