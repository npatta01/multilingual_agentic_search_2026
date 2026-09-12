from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

import mast_retrieval.cli as cli_module
from mast_retrieval.metrics import recall_at_k
from mast_retrieval.reranking import rerank_documents
from mast_retrieval.types import Passage, QueryRecord, RankedDocument, ScoredPassage


def passage(docid: str, ordinal: int, text: str) -> Passage:
    return Passage(
        passage_id=f"{docid}-{ordinal}",
        docid=docid,
        ordinal=ordinal,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


def candidate(docid: str, score: float, *texts: str) -> RankedDocument:
    return RankedDocument(
        docid=docid,
        score=score,
        passages=tuple(
            ScoredPassage(passage(docid, ordinal, text), score - ordinal / 100)
            for ordinal, text in enumerate(texts)
        ),
    )


class FakeReranker:
    def __init__(self, scores: dict[str, float] | None = None) -> None:
        self.scores = scores or {}
        self.calls: list[tuple[QueryRecord | str, tuple[Passage, ...]]] = []

    def score_pairs(
        self, query: QueryRecord | str, passages: tuple[Passage, ...]
    ) -> np.ndarray:
        self.calls.append((query, passages))
        return np.asarray(
            [self.scores.get(item.text, float(len(item.text))) for item in passages],
            dtype=np.float32,
        )


def test_reranking_uses_exact_query_condition_text() -> None:
    query = QueryRecord(
        qid="de-7",
        source_qid="7",
        language="de",
        condition="native",
        text="native deutsche Frage",
        text_sha256="native-hash",
    )
    reranker = FakeReranker()

    rerank_documents((candidate("d1", 1.0, "evidence"),), reranker, query)

    assert reranker.calls[0][0] is query
    assert reranker.calls[0][0].text == "native deutsche Frage"
    assert reranker.calls[0][0].condition == "native"


@pytest.mark.parametrize(
    "condition, text", [("mt_en", "cached English"), ("oracle_en", "released English")]
)
def test_mt_and_oracle_conditions_are_forwarded_without_substitution(
    condition: str, text: str
) -> None:
    query = QueryRecord(
        qid="de-7",
        source_qid="7",
        language="de",
        condition=condition,  # type: ignore[arg-type]
        text=text,
        text_sha256=f"{condition}-hash",
    )
    reranker = FakeReranker()

    rerank_documents((candidate("d1", 1.0, "evidence"),), reranker, query)

    assert reranker.calls[0][0] is query
    assert reranker.calls[0][0].text == text
    assert reranker.calls[0][0].condition == condition


def test_reranking_changes_order_not_candidate_recall() -> None:
    before = (
        candidate("d-noise", 0.9, "noise"),
        candidate("d-relevant", 0.8, "relevant"),
    )
    reranker = FakeReranker({"noise": 0.1, "relevant": 0.9})

    after = rerank_documents(before, reranker, "query")

    assert [item.docid for item in after] == ["d-relevant", "d-noise"]
    assert {item.docid for item in before} == {item.docid for item in after}
    qrels = {"q1": {"d-relevant"}}
    assert recall_at_k({"q1": before}, qrels, 100) == recall_at_k(
        {"q1": after}, qrels, 100
    )


def test_document_score_is_maximum_of_at_most_two_passage_scores() -> None:
    before = (candidate("d1", 0.5, "low", "high", "must-not-score"),)
    reranker = FakeReranker({"low": 0.1, "high": 0.8, "must-not-score": 99.0})

    with pytest.raises(ValueError, match="at most two passages"):
        rerank_documents(before, reranker, "query")

    valid = (candidate("d1", 0.5, "low", "high"),)
    after = rerank_documents(valid, reranker, "query")

    assert after[0].score == pytest.approx(0.8)
    assert reranker.calls[-1][1] == (
        valid[0].passages[0].passage,
        valid[0].passages[1].passage,
    )


def test_equal_scores_are_tied_by_docid_and_candidate_set_is_unchanged() -> None:
    before = (candidate("z-doc", 0.9, "same"), candidate("a-doc", 0.8, "same"))
    after = rerank_documents(
        before,
        FakeReranker({"same": 1.0}),
        "query",
    )

    assert [item.docid for item in after] == ["a-doc", "z-doc"]
    assert {item.docid for item in before} == {item.docid for item in after}


def test_more_than_one_hundred_candidates_is_rejected() -> None:
    candidates = tuple(candidate(f"d-{index:03d}", 1.0, "text") for index in range(101))

    with pytest.raises(ValueError, match="at most 100"):
        rerank_documents(candidates, FakeReranker(), "query")


def test_rerank_cli_loads_fixed_run_and_writes_sanitized_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "pilot.toml"
    config_path.write_text("# fixture\n", encoding="utf-8")
    config = SimpleNamespace(
        artifact_root=tmp_path,
        rerank_unique_docs=1,
    )
    run_dir = tmp_path / "runs" / "RUN_ID"
    run_dir.mkdir(parents=True)
    private_query = "private native query"
    private_passage = "private passage text"
    run_payload = {
        "queries": [
            {
                "query": {
                    "qid": "de-7",
                    "source_qid": "7",
                    "language": "de",
                    "condition": "native",
                    "text": private_query,
                    "text_sha256": "query-hash",
                },
                "documents": [
                    {
                        "docid": "d1",
                        "score": 0.5,
                        "passages": [
                            {
                                "passage": {
                                    "passage_id": "d1-0",
                                    "docid": "d1",
                                    "ordinal": 0,
                                    "start_char": 0,
                                    "end_char": len(private_passage),
                                    "text": private_passage,
                                    "text_sha256": "passage-hash",
                                },
                                "score": 0.5,
                            }
                        ],
                    }
                ],
            }
        ]
    }
    (run_dir / "candidates.json").write_text(json.dumps(run_payload), encoding="utf-8")
    seen: dict[str, str] = {}

    class FakeAdapter(FakeReranker):
        model_id = "Qwen/Qwen3-Reranker-0.6B"
        model_revision = "a" * 40

    def fake_from_registry(cls: object, name: str, **_: object) -> FakeAdapter:
        seen["model"] = name
        return FakeAdapter({private_passage: 1.0})

    monkeypatch.setattr(cli_module, "load_config", lambda _path: config)
    monkeypatch.setattr(
        cli_module.QwenReranker,
        "from_registry",
        classmethod(fake_from_registry),
    )
    result = CliRunner().invoke(
        cli_module.app,
        [
            "rerank",
            "--config",
            str(config_path),
            "--run-id",
            "RUN_ID",
            "--model",
            "qwen3-reranker-0.6b",
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert seen["model"] == "qwen3-reranker-0.6b"
    output_path = (
        tmp_path / "reranking" / "RUN_ID" / "qwen3-reranker-0.6b" / "rankings.json"
    )
    output = output_path.read_text(encoding="utf-8")
    assert private_query not in output
    assert private_passage not in output
    assert '"docid": "d1"' in output


def test_rerank_cli_forwards_portable_runtime_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "pilot.toml"
    config_path.write_text("# fixture\n", encoding="utf-8")
    config = SimpleNamespace(artifact_root=tmp_path, rerank_unique_docs=1)
    seen: dict[str, object] = {}

    class FakeAdapter(FakeReranker):
        pass

    def fake_from_registry(cls: object, name: str, **kwargs: object) -> FakeAdapter:
        seen.update(model=name, **kwargs)
        return FakeAdapter()

    monkeypatch.setattr(cli_module, "load_config", lambda _path: config)
    monkeypatch.setattr(cli_module, "_load_rerank_run", lambda *_args: ())
    monkeypatch.setattr(
        cli_module.QwenReranker,
        "from_registry",
        classmethod(fake_from_registry),
    )

    result = CliRunner().invoke(
        cli_module.app,
        [
            "rerank",
            "--config",
            str(config_path),
            "--run-id",
            "RUN_ID",
            "--model",
            "qwen3-reranker-0.6b",
            "--device",
            "cpu",
            "--batch-size",
            "2",
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert seen == {
        "model": "qwen3-reranker-0.6b",
        "device": "cpu",
        "batch_size": 2,
        "length_bucketed": True,
    }
