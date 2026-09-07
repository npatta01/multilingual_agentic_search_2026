from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

RUNNER_PATH = Path(__file__).parents[1] / "scripts/run_parametric_fallback_trial.py"
SPEC = importlib.util.spec_from_file_location("parametric_fallback_runner", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _case_fixture(tmp_path: Path, *, evidence_status: str = "partial") -> Path:
    source = tmp_path / "source"
    _write_json(
        source / "starting-pools.json",
        {
            "pools": [
                {
                    "qid": "en-1",
                    "question": "Which person matches both clues?",
                    "original_facts": [
                        {
                            "fact_id": "F1",
                            "claim": "Ada matches the first clue.",
                            "exact_quote": "secret raw quotation",
                            "passage_id": "private-passage",
                            "requirement_ids": ["R1"],
                        }
                    ],
                }
            ]
        },
    )
    _write_json(
        source / "results" / "en-1" / "answer.json",
        {
            "answer": "Ada is the tentative answer.",
            "evidence_status": evidence_status,
            "cited_fact_ids": ["F1"],
            "unresolved": ["R2: verify the second clue"],
            "usage": {},
        },
    )
    _write_json(
        source
        / "results"
        / "en-1"
        / "step-02"
        / "requirement-ledger-audit.json",
        {
            "qid": "en-1",
            "requirements": [
                {
                    "requirement_id": "R1",
                    "need": "Identify the person.",
                    "status": "supported",
                    "support_fact_ids": ["F1"],
                    "contradictions": [],
                },
                {
                    "requirement_id": "R2",
                    "need": "Verify the second clue.",
                    "status": "missing",
                    "support_fact_ids": [],
                    "contradictions": [],
                },
            ],
        },
    )
    return source


def test_compact_case_keeps_claims_but_excludes_raw_quotes_and_passages(
    tmp_path: Path,
) -> None:
    case = RUNNER.load_compact_case(_case_fixture(tmp_path), "en-1")

    encoded = json.dumps(case)
    assert case["question"] == "Which person matches both clues?"
    assert case["grounded_claims"] == [
        {"fact_id": "F1", "claim": "Ada matches the first clue."}
    ]
    assert "secret raw quotation" not in encoded
    assert "private-passage" not in encoded


def test_supported_case_does_not_qualify_for_parametric_fallback(
    tmp_path: Path,
) -> None:
    case = RUNNER.load_compact_case(
        _case_fixture(tmp_path, evidence_status="supported"), "en-1"
    )

    assert RUNNER.should_invoke_fallback(case) is False


def test_fallback_payload_cannot_claim_corpus_support() -> None:
    payload = RUNNER.ParametricFallbackPayload(
        answer="Ada",
        confidence="medium",
        resolved_requirement_ids=("R2",),
        remaining_uncertainties=(),
        corpus_supported=False,
    )
    assert RUNNER.validate_parametric_payload(payload, {"R1", "R2"}) == payload

    with pytest.raises(ValueError, match="must not claim corpus support"):
        RUNNER.validate_parametric_payload(
            RUNNER.ParametricFallbackPayload(
                answer="Ada",
                confidence="high",
                resolved_requirement_ids=("R2",),
                remaining_uncertainties=(),
                corpus_supported=True,
            ),
            {"R1", "R2"},
        )

    with pytest.raises(ValueError, match="unknown requirement"):
        RUNNER.validate_parametric_payload(
            RUNNER.ParametricFallbackPayload(
                answer="Ada",
                confidence="high",
                resolved_requirement_ids=("R9",),
                remaining_uncertainties=(),
                corpus_supported=False,
            ),
            {"R1", "R2"},
        )


def test_fallback_payload_has_provider_compatible_json_schema() -> None:
    schema = RUNNER.BUDGET._rooted_json_schema(RUNNER.ParametricFallbackPayload)

    assert schema["properties"]["corpus_supported"]["type"] == "boolean"


def test_flag_is_required_for_live_parametric_run() -> None:
    parser = RUNNER.build_parser()
    args = parser.parse_args(
        [
            "run",
            "--source-run",
            "/tmp/source",
            "--run-dir",
            "/tmp/output",
            "--qid",
            "en-1",
            "--max-cost-usd",
            "0.05",
        ]
    )
    with pytest.raises(ValueError, match="--allow-parametric-fallback"):
        RUNNER.validate_args(args)
