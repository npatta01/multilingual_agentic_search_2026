from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import msgspec

from mast_retrieval.rag import EvidenceBundle, EvidencePassage


def _load_script() -> ModuleType:
    path = Path("scripts/regenerate_luna_reader_fallback_cases.py")
    spec = importlib.util.spec_from_file_location("regenerate_fallbacks", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _sha(value: object) -> str:
    payload = value if isinstance(value, bytes) else _canonical(value)
    return hashlib.sha256(payload).hexdigest()


def _submission(qid: str, language: str, docid: str) -> dict[str, object]:
    return {
        "query_id": qid,
        "language": language,
        "retriever": "retriever",
        "llm": "openai/gpt-5.6-luna-20260709",
        "tool_call_counts": {"search": 1},
        "retrieved_docids": [[docid]],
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
                "arguments": json.dumps({"cited_docids": [docid]}),
                "output": "Explanation: Legacy explanation. Exact Answer: Ada",
            },
        ],
    }


def _write_case(run_dir: Path, qid: str, *, fallback: bool) -> bytes:
    language = qid.split("-", 1)[0]
    text = "Ada supplied the result."
    passage = EvidencePassage(
        handle="DOC_001",
        docid="doc-1",
        passage_id="passage-1",
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        reranker_score=1.0,
    )
    question = "Who supplied the result?"
    bundle = EvidenceBundle(
        schema="mast-evidence-bundle-v1",
        qid=qid,
        language=language,
        question=question,
        question_sha256=hashlib.sha256(question.encode()).hexdigest(),
        retrieved_docids=(passage.docid,),
        passages=(passage,),
    )
    result = {
        "qid": qid,
        "answer": "Ada",
        "citations": ["DOC_001"],
        "evidence_status": "supported",
        "unresolved_needs": [],
        "searches": [],
        "documents_read": [
            {
                "docid": "doc-1",
                "selection_stage": "answer_passage",
                "accepted_fact": True,
            }
        ],
        "usage": {},
    }
    submission = _submission(qid, language, passage.docid)
    audit = {
        "schema": "mast-reader-audit-v1",
        "qid": qid,
        "assembled_bundle": msgspec.to_builtins(bundle),
        "answer_model": "openai/gpt-5.6-luna-20260709",
        "answer_usage": {"latency_ms": 10, "cost_usd": 0.01},
        "answer_fallback_reason": "missing_citation" if fallback else None,
    }
    envelope = {
        "schema": "mast-research-case-envelope-v2",
        "result_sha256": _sha(result),
        "submission_sha256": _sha(submission),
        "reader_audit_sha256": _sha(audit),
        "result": result,
        "submission": submission,
        "reader_audit": audit,
    }
    payload = _canonical(envelope) + b"\n"
    path = run_dir / "cases" / f"{qid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return payload


def test_regenerate_rewrites_only_forced_fallback_cases(tmp_path: Path) -> None:
    module = _load_script()
    source = tmp_path / "source"
    changed_source = _write_case(source, "en-1", fallback=True)
    unchanged_source = _write_case(source, "de-1", fallback=False)
    (source / "manifest.json").write_text(
        json.dumps({"schema": "source", "case_count": 2}), encoding="utf-8"
    )

    manifest = module.regenerate(source, tmp_path / "output", expected_count=1)

    assert manifest["corrected_qids"] == ["en-1"]
    assert (
        tmp_path / "output" / "cases" / "de-1.json"
    ).read_bytes() == unchanged_source
    assert (tmp_path / "output" / "cases" / "en-1.json").read_bytes() != changed_source
    corrected = json.loads(
        (tmp_path / "output" / "cases" / "en-1.json").read_text()
    )
    assert corrected["result"]["citations"] == []
    assert corrected["result"]["evidence_status"] == "best_effort"
    assert corrected["result"]["documents_read"][0]["accepted_fact"] is False
    assert json.loads(corrected["submission"]["result"][-1]["arguments"]) == {
        "cited_docids": []
    }
    assert corrected["submission"]["result"][-1]["output"].endswith(
        "Exact Answer: Ada"
    )
    assert (
        corrected["reader_audit_sha256"]
        == json.loads(changed_source)["reader_audit_sha256"]
    )


def test_regenerate_fails_closed_on_unexpected_correction_count(tmp_path: Path) -> None:
    module = _load_script()
    source = tmp_path / "source"
    _write_case(source, "en-1", fallback=True)
    (source / "manifest.json").write_text("{}", encoding="utf-8")

    try:
        module.regenerate(source, tmp_path / "output", expected_count=2)
    except ValueError as exc:
        assert "correction count" in str(exc)
    else:
        raise AssertionError("unexpected correction count was accepted")
