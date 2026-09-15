from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import msgspec

from mast_retrieval.question_aware_reader import (
    build_reader_request,
    source_packet_sha256,
)
from mast_retrieval.rag import EvidenceBundle, EvidencePassage


def _load_script() -> ModuleType:
    path = Path("scripts/merge_luna_reader_baseline_cases.py")
    spec = importlib.util.spec_from_file_location("merge_baseline", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _submission(language: str, index: int) -> dict[str, object]:
    return {
        "query_id": f"{language}-{index}",
        "language": language,
        "retriever": "retriever",
        "llm": "openai/gpt-5.6-luna-20260709",
        "tool_call_counts": {"search": 1},
        "retrieved_docids": [["doc-1"]],
        "result": [
            {
                "type": "reasoning",
                "tool_name": None,
                "arguments": None,
                "output": "reason",
            },
            {
                "type": "tool_call",
                "tool_name": "search",
                "arguments": "query",
                "output": "result",
            },
            {
                "type": "output_text",
                "tool_name": None,
                "arguments": "{}",
                "output": "Exact Answer: answer",
            },
        ],
    }


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def _sha(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _write_frozen(
    run_dir: Path, *, model: str = "openai/gpt-5.6-luna-20260709"
) -> None:
    selected: dict[str, str] = {}
    existing_path = run_dir / "frozen.json"
    if existing_path.is_file():
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        selected = {
            row["qid"]: row["text_sha256"]
            for row in existing.get("selected_queries", [])
        }
    payload = {
        "schema": "mast-research-frozen-v1",
        "config_semantic_sha256": "a" * 64,
        "config_file_sha256": "b" * 64,
        "query_source_sha256": "c" * 64,
        "selected_queries": [
            {"qid": qid, "text_sha256": digest}
            for qid, digest in sorted(selected.items())
        ],
        "index_inputs_sha256": "d" * 64,
        "cache_identity_sha256": "e" * 64,
        "models": {
            "embedding": "Qwen/Qwen3-Embedding-8B",
            "embedding_revision": "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
            "reranker": "Qwen/Qwen3-Reranker-0.6B",
            "reranker_revision": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
            "answer": "openai/gpt-5.6-luna-20260709",
        },
        "retrieval": {
            "original_query_required": True,
            "candidate_documents": 500,
            "passages_per_document": 20,
        },
        "reranking": {"candidate_passages": 500, "answer_passages": 50},
        "answer": {
            "language": "query",
            "require_citations": True,
            "always_return_answer": True,
            "allow_live_web": False,
            "allow_parametric_knowledge": False,
        },
        "reader": {
            "model": model,
            "revision": model,
            "provider": "OpenAI",
            "request_byte_budget": 440000,
            "max_tokens": 65536,
        },
        "system_prompt_sha256": "f" * 64,
        "response_schema_sha256": "1" * 64,
        "module_sha256": {
            "question_aware_reader.py": "2" * 64,
            "rag.py": "3" * 64,
            "raw_retrieval.py": "4" * 64,
            "runner.py": "5" * 64,
        },
        "git_revision": "test",
        "pricing_revision": "test-pricing",
    }
    frozen = {
        **payload,
        "run_id": "test-run",
        "frozen_manifest_sha256": _sha(payload),
        "maximum_provider_calls": 4,
        "maximum_reserved_cost_usd": 1.0,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "frozen.json").write_bytes(_canonical(frozen) + b"\n")


def _write_case(run_dir: Path, language: str, index: int) -> None:
    cases = run_dir / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    qid = f"{language}-{index}"
    question = f"Question {qid}"
    question_sha256 = hashlib.sha256(question.encode()).hexdigest()
    _write_frozen(run_dir)
    frozen_path = run_dir / "frozen.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    selected = {
        row["qid"]: row["text_sha256"] for row in frozen["selected_queries"]
    }
    selected[qid] = question_sha256
    frozen_path.unlink()
    _write_frozen(run_dir)
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    payload = {
        key: value
        for key, value in frozen.items()
        if key
        not in {
            "run_id",
            "frozen_manifest_sha256",
            "maximum_provider_calls",
            "maximum_reserved_cost_usd",
        }
    }
    payload["selected_queries"] = [
        {"qid": selected_qid, "text_sha256": digest}
        for selected_qid, digest in sorted(selected.items())
    ]
    frozen = {
        **payload,
        "run_id": "test-run",
        "frozen_manifest_sha256": _sha(payload),
        "maximum_provider_calls": 4,
        "maximum_reserved_cost_usd": 1.0,
    }
    frozen_path.write_bytes(_canonical(frozen) + b"\n")
    passages = tuple(
        EvidencePassage(
            handle=f"DOC_{position:03d}",
            docid=f"doc-{position}",
            passage_id=f"passage-{position}",
            text=f"Evidence {position}.",
            text_sha256=hashlib.sha256(
                f"Evidence {position}.".encode()
            ).hexdigest(),
            reranker_score=1.0 / position,
        )
        for position in range(1, 51)
    )
    bundle = EvidenceBundle(
        schema="mast-evidence-bundle-v1",
        qid=qid,
        language=language,
        question=question,
        question_sha256=question_sha256,
        retrieved_docids=tuple(row.docid for row in passages),
        passages=passages,
    )
    result = {
        "qid": qid,
        "answer": "answer",
        "citations": ["DOC_001"],
        "evidence_status": "supported",
        "unresolved_needs": [],
        "searches": [],
        "documents_read": [],
        "usage": {},
    }
    submission = _submission(language, index)
    request = build_reader_request(bundle, reading_scope="packet")
    usage = {
        "provider_calls": 1,
        "cache_hit": False,
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "latency_ms": 1,
        "cost_usd": 0.01,
    }
    reader_audit = {
        "schema": "mast-reader-audit-v1",
        "qid": qid,
        "source_bundle": msgspec.to_builtins(bundle),
        "source_packet_sha256": source_packet_sha256(bundle),
        "input_passage_count": 50,
        "request_bytes": len(_canonical(request)),
        "request_byte_budget": 440000,
        "reader_record": None,
        "reader_outcome": "invalid_output_raw_fallback",
        "validation_errors": ["synthetic invalid reader output"],
        "assembled_bundle": msgspec.to_builtins(bundle),
        "reader_usage": usage,
        "answer_usage": usage,
        "answer_model": "openai/gpt-5.6-luna-20260709",
    }
    envelope = {
        "schema": "mast-research-case-envelope-v2",
        "result_sha256": _sha(result),
        "submission_sha256": _sha(submission),
        "reader_audit_sha256": _sha(reader_audit),
        "result": result,
        "submission": submission,
        "reader_audit": reader_audit,
    }
    (cases / f"{qid}.json").write_text(json.dumps(envelope), encoding="utf-8")


def test_merge_combines_disjoint_partial_runs(tmp_path: Path) -> None:
    module = _load_script()
    first = tmp_path / "first"
    second = tmp_path / "second"
    for language in ("en", "hi"):
        for index in range(1, 26):
            _write_case(first, language, index)
        for index in range(26, 51):
            _write_case(second, language, index)

    manifest = module.merge_cases(
        (first, second),
        tmp_path / "merged",
        expected_languages=("en", "hi"),
        expected_per_language=50,
    )

    assert manifest["case_count"] == 100
    assert manifest["language_case_counts"] == {"en": 50, "hi": 50}
    assert len(manifest["source_runs"]) == 2
    assert len(list((tmp_path / "merged" / "cases").glob("*.json"))) == 100
    for language in ("en", "hi"):
        rows = [
            json.loads(line)
            for line in (
                tmp_path / "merged" / "submission-files" / f"{language}.jsonl"
            )
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(rows) == 50
        assert {row["query_id"] for row in rows} == {
            f"{language}-{index}" for index in range(1, 51)
        }


def test_merge_rejects_duplicate_query_id(tmp_path: Path) -> None:
    module = _load_script()
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_case(first, "en", 1)
    _write_case(second, "en", 1)

    try:
        module.merge_cases(
            (first, second),
            tmp_path / "merged",
            expected_languages=("en",),
            expected_per_language=1,
        )
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate query ID was accepted")


def test_merge_rejects_tampered_case_hash(tmp_path: Path) -> None:
    module = _load_script()
    run = tmp_path / "run"
    _write_case(run, "en", 1)
    path = run / "cases" / "en-1.json"
    envelope = json.loads(path.read_text(encoding="utf-8"))
    envelope["submission_sha256"] = "0" * 64
    path.write_text(json.dumps(envelope), encoding="utf-8")

    try:
        module.merge_cases(
            (run,),
            tmp_path / "merged",
            expected_languages=("en",),
            expected_per_language=1,
        )
    except ValueError as exc:
        assert "submission hash" in str(exc)
    else:
        raise AssertionError("tampered submission hash was accepted")


def test_merge_rejects_incompatible_source_preflights(tmp_path: Path) -> None:
    module = _load_script()
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_case(first, "en", 1)
    _write_case(second, "en", 2)
    _write_frozen(second, model="different/model")

    try:
        module.merge_cases(
            (first, second),
            tmp_path / "merged",
            expected_languages=("en",),
            expected_per_language=2,
        )
    except ValueError as exc:
        assert "incompatible" in str(exc)
    else:
        raise AssertionError("incompatible source preflights were accepted")


def test_merge_rejects_undocumented_module_variant(tmp_path: Path) -> None:
    module = _load_script()
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_case(first, "en", 1)
    _write_case(second, "en", 2)
    frozen_path = second / "frozen.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    payload = {
        key: value
        for key, value in frozen.items()
        if key
        not in {
            "run_id",
            "frozen_manifest_sha256",
            "maximum_provider_calls",
            "maximum_reserved_cost_usd",
        }
    }
    payload["module_sha256"]["runner.py"] = "6" * 64
    frozen["module_sha256"] = payload["module_sha256"]
    frozen["frozen_manifest_sha256"] = _sha(payload)
    frozen_path.write_bytes(_canonical(frozen) + b"\n")

    try:
        module.merge_cases(
            (first, second),
            tmp_path / "merged",
            expected_languages=("en",),
            expected_per_language=2,
        )
    except ValueError as exc:
        assert "module variants" in str(exc)
    else:
        raise AssertionError("undocumented module variant was accepted")


def test_merge_rejects_hash_valid_but_incomplete_reader_audit(tmp_path: Path) -> None:
    module = _load_script()
    run = tmp_path / "run"
    _write_case(run, "en", 1)
    path = run / "cases" / "en-1.json"
    envelope = json.loads(path.read_text(encoding="utf-8"))
    envelope["reader_audit"].pop("source_bundle")
    envelope["reader_audit_sha256"] = _sha(envelope["reader_audit"])
    path.write_bytes(_canonical(envelope) + b"\n")

    try:
        module.merge_cases(
            (run,),
            tmp_path / "merged",
            expected_languages=("en",),
            expected_per_language=1,
        )
    except ValueError as exc:
        assert "reader audit" in str(exc)
    else:
        raise AssertionError("incomplete reader audit was accepted")
