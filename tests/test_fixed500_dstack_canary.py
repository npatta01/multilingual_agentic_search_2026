from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import yaml

SCRIPT = Path(__file__).parents[1] / "scripts/prepare_fixed500_dstack_canary.py"
SPEC = importlib.util.spec_from_file_location("fixed500_dstack_prepare", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
PREPARE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PREPARE
SPEC.loader.exec_module(PREPARE)


def _question(index: int) -> str:
    return f"private question {index}"


def _write_fixture(root: Path) -> tuple[Path, Path]:
    prior = root / "prior"
    (prior / "round-01").mkdir(parents=True)
    selected = set(PREPARE.CANARY_QIDS)
    qids = [*PREPARE.CANARY_QIDS, *(f"en-{index}" for index in range(47))]
    items = []
    retrieval = []
    for index, qid in enumerate(qids):
        question = _question(index)
        query_hash = hashlib.sha256(question.encode()).hexdigest()
        items.append(
            {
                "qid": qid,
                "question": question,
                "question_sha256": query_hash,
                "decision": "follow_up" if qid in selected else "answer_ready",
            }
        )
        retrieval.append(
            {
                "qid": qid,
                "query_sha256": query_hash,
                "passages": [{"text": f"private evidence {qid}"}],
            }
        )
    (prior / "state.json").write_text(
        json.dumps(
            {"schema": "mast-agentic-doc-english-full-state-v1", "items": items}
        ),
        encoding="utf-8",
    )
    (prior / "round-01" / "retrieval.json").write_text(
        json.dumps({"status": "retrieved", "items": retrieval}),
        encoding="utf-8",
    )
    index = root / "inputs.json"
    index.write_text(
        json.dumps(
            {
                "shards": [
                    {
                        "shard": f"{number:04d}",
                        "embedding_manifest_path": f"/private/e{number}.json",
                        "passage_path": f"/private/p{number}.parquet",
                        "passage_uri": f"hf://private/p{number}",
                        "embedding_cache_uri": f"hf://private/e{number}",
                    }
                    for number in range(7)
                ]
            }
        ),
        encoding="utf-8",
    )
    return prior, index


def test_prepare_bundle_keeps_full_rows_only_for_selected_qids(
    tmp_path: Path, monkeypatch: object
) -> None:
    prior, index = _write_fixture(tmp_path)
    output = tmp_path / "ignored" / "input"
    monkeypatch.setattr(PREPARE, "_require_ignored", lambda _path: None)  # type: ignore[attr-defined]

    manifest = PREPARE.prepare_bundle(
        prior_run=prior, index_inputs=index, output_dir=output
    )

    retrieval = json.loads(
        (output / "prior-run/round-01/retrieval.json").read_text()
    )
    by_qid = {row["qid"]: row for row in retrieval["items"]}
    assert all("passages" in by_qid[qid] for qid in PREPARE.CANARY_QIDS)
    assert all(
        set(row) == {"qid", "query_sha256"}
        for qid, row in by_qid.items()
        if qid not in PREPARE.CANARY_QIDS
    )
    assert manifest["selected_retrieval_rows"] == 3
    assert not any(
        _question(index) in json.dumps(manifest) for index in range(50)
    )
    assert (output / "SHA256SUMS").is_file()
    portable = json.loads((output / "index-inputs.json").read_text())
    assert portable["shards"][0]["embedding_manifest_path"].startswith(
        "artifacts/private/embeddings/"
    )


def test_prepare_bundle_accepts_a_distinct_nonempty_qid_selection(
    tmp_path: Path, monkeypatch: object
) -> None:
    prior, index = _write_fixture(tmp_path)
    output = tmp_path / "ignored" / "input"
    monkeypatch.setattr(PREPARE, "_require_ignored", lambda _path: None)  # type: ignore[attr-defined]

    selected = PREPARE.CANARY_QIDS[:2]
    manifest = PREPARE.prepare_bundle(
        prior_run=prior,
        index_inputs=index,
        output_dir=output,
        qids=selected,
    )

    retrieval = json.loads(
        (output / "prior-run/round-01/retrieval.json").read_text()
    )
    by_qid = {row["qid"]: row for row in retrieval["items"]}
    assert manifest["qids"] == list(selected)
    assert manifest["selected_retrieval_rows"] == len(selected)
    assert all("passages" in by_qid[qid] for qid in selected)
    assert set(by_qid[PREPARE.CANARY_QIDS[2]]) == {"qid", "query_sha256"}


def test_preflight_pins_three_qids_cuda_and_cost(monkeypatch: object) -> None:
    monkeypatch.setenv(  # type: ignore[attr-defined]
        "MAST_CANARY_RUN_ID", "mast-fixed500-sequential-canary-v2"
    )
    payload = PREPARE.preflight_payload()
    argv = payload["nested_child_argv"]

    assert payload["qids"] == list(PREPARE.CANARY_QIDS)
    assert payload["run_id"] == "mast-fixed500-sequential-canary-v2"
    assert argv.count("--qid") == 3
    assert argv[argv.index("--device") + 1] == "cuda"
    assert argv[argv.index("--max-cost-usd") + 1] == "0.35"


def test_dstack_config_is_bounded_and_uses_pinned_public_image() -> None:
    path = Path("configs/dstack/fixed500-sequential-canary-v2.dstack.yml")
    config = yaml.safe_load(path.read_text())

    assert config["image"].startswith("runpod/pytorch@sha256:")
    assert config["files"] == [
        "../../src:/dstack/run/mast/src",
        "../../scripts:/dstack/run/mast/scripts",
        "../../configs/models.toml:/dstack/run/mast/configs/models.toml",
        "../../configs/pilot.toml:/dstack/run/mast/configs/pilot.toml",
        "../../pyproject.toml:/dstack/run/mast/pyproject.toml",
        "../../uv.lock:/dstack/run/mast/uv.lock",
        "../../README.md:/dstack/run/mast/README.md",
    ]
    assert config["max_duration"] == "90m"
    assert config["max_price"] == 1.0
    assert config["spot_policy"] == "on-demand"
    assert config["retry"] == {
        "on_events": ["no-capacity"],
        "duration": "30m",
    }
    assert config["env"]["HF_TOKEN"] == "${{ secrets.hf_token }}"
    assert config["env"]["OPENROUTER_API_KEY"] == (
        "${{ secrets.OPENROUTER_API_KEY }}"
    )
    assert config["env"]["MAST_CANARY_RUN_ID"] == (
        "mast-fixed500-sequential-canary-v2"
    )
    assert config["resources"]["gpu"]["memory"] == "48GB.."
