"""Offline V20 boundary replay for the V21 release gate.

The private replay directory is optional in a clean checkout.  The literal
fixtures below keep the structural boundaries in CI without copying native
questions, source documents, provider responses, or traces into Git.
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import msgspec
import pytest
from scripts import run_budgeted_subresearcher_trial as runner

from mast_retrieval.candidate_context import CandidateRegistry
from mast_retrieval.final_evidence import project_final_evidence
from mast_retrieval.subresearch import (
    CandidateDisposition,
    RequirementEvidence,
    ResearchUsage,
    reduce_requirement_evidence,
    validate_research_answer,
)

PRIVATE_V20 = (
    Path(__file__).parents[1]
    / "artifacts"
    / "private"
    / "runs"
    / "mast-multilingual-team-canary-v20"
)


def _json_prefix(value: str) -> dict[str, Any]:
    decoded, _end = json.JSONDecoder().raw_decode(value)
    if not isinstance(decoded, dict):
        raise TypeError("saved request must begin with an object")
    return decoded


def _failure_paths() -> list[Path]:
    return sorted(PRIVATE_V20.glob("cases/*/structured-failures/*.json"))


def _one_failure(response_name: str) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    for path in _failure_paths():
        envelope, request = _saved_failure(path)
        if envelope["response_name"] == response_name:
            return path, envelope, request
    raise AssertionError(f"no saved {response_name} failure")


def test_v20_checksum_manifest_verifies_before_replay() -> None:
    if not PRIVATE_V20.is_dir():
        pytest.skip("private V20 replay artifacts are not available")
    _verify_v20_manifest()


def _verify_v20_manifest() -> None:
    result = subprocess.run(
        ["sha256sum", "-c", "SHA256SUMS"],
        cwd=PRIVATE_V20,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("V20 SHA256SUMS verification failed")


def test_replay_handle_map_delegates_to_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _failure_paths():
        pytest.skip("private V20 replay artifacts are not available")
    _path, _envelope, request = _one_failure("coordinator_plan_v2")
    sentinel = runner.CoordinatorFactHandleMap(
        case_scope="production-sentinel",
        pairs=(("handle", "fact"),),
        mapping_sha256="digest",
    )
    monkeypatch.setattr(
        runner,
        "_coordinator_fact_handle_map",
        lambda _pool: sentinel,
    )
    assert _handle_map(request) is sentinel


def _saved_failure(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    envelope = json.loads(path.read_text(encoding="utf-8"))
    request = _json_prefix(envelope["request"]["messages"][-1]["content"])
    return envelope, request


def _host_requirement_ids(request: dict[str, Any]) -> set[str]:
    assignment = request.get("assignment")
    if not isinstance(assignment, dict):
        raise ValueError("host-owned assignment context is unavailable")
    parent_need_ids = assignment.get("parent_need_ids")
    if (
        not isinstance(parent_need_ids, list)
        or not parent_need_ids
        or any(not isinstance(value, str) or not value for value in parent_need_ids)
    ):
        raise ValueError("host-owned assignment requirement scope is unavailable")
    return set(parent_need_ids)


@dataclass(frozen=True, slots=True)
class _PacketScopes:
    relevant_fact_ids: frozenset[str]
    known_fact_ids: frozenset[str]
    new_fact_ids: frozenset[str]
    allowed_relationship_ids: frozenset[str]
    allowed_contradictions: frozenset[str]


def _packet_scopes(request: dict[str, Any]) -> _PacketScopes:
    original_rows = request.get("validated_original_facts")
    new_rows = request.get("validated_facts")
    allowlist = request.get("accepted_new_fact_id_allowlist")
    if not isinstance(original_rows, list) or not isinstance(new_rows, list):
        raise ValueError("packet host fact context is unavailable")
    if not isinstance(allowlist, list):
        raise ValueError("packet host new-fact scope is unavailable")
    original_ids = {
        row["fact_id"] for row in original_rows if isinstance(row, dict)
    }
    new_ids = {row["fact_id"] for row in new_rows if isinstance(row, dict)}
    if set(allowlist) != new_ids:
        raise ValueError("packet host new-fact allowlist diverges from validated facts")
    context = runner.EvidenceContext.from_ids(
        (*original_ids, *new_ids),
        new_ids,
    )
    all_rows = (*original_rows, *new_rows)
    allowed_contradictions = {
        contradiction
        for reflection in request.get("reflections", [])
        for contradiction in reflection.get("contradictions", [])
    }
    allowed_contradictions.update(
        conflict.description
        for conflict in runner.numeric_interval_conflicts(tuple(new_rows))
    )
    return _PacketScopes(
        relevant_fact_ids=context.new_fact_ids,
        known_fact_ids=context.known_fact_ids,
        new_fact_ids=context.new_fact_ids,
        allowed_relationship_ids=frozenset(
            runner._relationship_ids_for_facts(all_rows)
        ),
        allowed_contradictions=frozenset(allowed_contradictions),
    )


def test_extraction_replay_rejects_a_self_declared_unknown_requirement() -> None:
    if not _failure_paths():
        pytest.skip("private V20 replay artifacts are not available")
    _path, envelope, request = next(
        (path, *(_saved_failure(path)))
        for path in _failure_paths()
        if (
            (loaded := _saved_failure(path))[0]["response_name"]
            == "document_extraction"
            and loaded[0]["diagnostic"]["reason_code"]
            == "candidate_direct_has_assumptions"
        )
    )
    payload = msgspec.json.decode(
        envelope["content"].encode("utf-8"), type=runner.ExtractionPayload
    )
    first = payload.facts[0]
    mutated = msgspec.structs.replace(
        payload,
        facts=(
            msgspec.structs.replace(
                first,
                requirement_ids=(*first.requirement_ids, "self-declared-unknown"),
            ),
            *payload.facts[1:],
        ),
    )
    mutated_envelope = dict(envelope, content=msgspec.json.encode(mutated).decode())
    with pytest.raises(ValueError, match="links are invalid|requirement"):
        _replay_extraction(mutated_envelope, request)


def test_packet_replay_scopes_match_the_host_stage() -> None:
    if not _failure_paths():
        pytest.skip("private V20 replay artifacts are not available")
    _path, _envelope, request = _one_failure("evidence_packet")
    scopes = _packet_scopes(request)
    new_ids = {
        row["fact_id"] for row in request.get("validated_facts", [])
    }
    original_ids = {
        row["fact_id"] for row in request.get("validated_original_facts", [])
    }
    assert scopes.relevant_fact_ids == frozenset(new_ids)
    assert scopes.new_fact_ids == frozenset(new_ids)
    assert scopes.known_fact_ids == frozenset(original_ids | new_ids)
    assert set(request["accepted_new_fact_id_allowlist"]) == new_ids


def test_packet_scope_rejects_an_inherited_fact_as_new_evidence() -> None:
    payload = runner.PacketSynthesis(
        status="partial",
        accepted_fact_ids=("F_ORIGINAL",),
        candidate_updates=(),
        candidate_rejections=(),
        contradictions=(),
        remaining_gap="The new evidence remains partial.",
        suggested_next_investigation=None,
        candidate_dispositions=(),
        candidate_fact_ids=(),
    )
    with pytest.raises(ValueError, match="fact citations are invalid"):
        runner._validate_packet_synthesis(
            payload,
            relevant_fact_ids={"F_NEW"},
            known_fact_ids={"F_ORIGINAL", "F_NEW"},
            new_fact_ids={"F_NEW"},
        )


def _canonical_facts(request: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = [
        *request.get("validated_original_facts", []),
        *request.get("validated_facts", []),
        *request.get("validated_new_facts", []),
        *request.get("validated_prior_search_facts", []),
        *request.get("accepted_new_fact_details", []),
    ]
    return {
        row["fact_id"]: dict(row)
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("fact_id"), str)
    }


def _dispositions(rows: list[dict[str, Any]]) -> tuple[CandidateDisposition, ...]:
    return tuple(
        CandidateDisposition(
            candidate_handle=row["candidate_handle"],
            disposition=row["disposition"],
            fact_ids=tuple(row.get("fact_ids", ())),
            relationship_ids=tuple(row.get("relationship_ids", ())),
            basis=row.get("basis", "unspecified"),
            assumptions=tuple(row.get("assumptions", ())),
            rationale=row.get("rationale", ""),
            revises_prior=bool(row.get("revises_prior", False)),
        )
        for row in rows
    )


def _ledger(request: dict[str, Any]) -> tuple[RequirementEvidence, ...]:
    result = []
    for row in request["requirement_evidence_ledger"]:
        result.append(
            RequirementEvidence(
                requirement_id=row["requirement_id"],
                need=row["need"],
                status=row.get("status", "missing"),
                support_fact_ids=tuple(row.get("support_fact_ids", ())),
                contradictions=tuple(row.get("contradictions", ())),
                assignment_ids=tuple(row.get("assignment_ids", ())),
                acceptance_condition=row.get("acceptance_condition"),
                candidate_rejections=tuple(row.get("candidate_rejections", ())),
                candidate_dispositions=_dispositions(
                    row.get("candidate_dispositions", [])
                ),
                assessment_history=_dispositions(
                    row.get("assessment_history", [])
                ),
            )
        )
    return tuple(result)


def _replay_pool(request: dict[str, Any]) -> runner.CachedPassagePool:
    question = request["question_context"]
    rows = request.get("validated_original_facts")
    if not isinstance(rows, list) or not rows:
        raise ValueError("coordinator host fact context is unavailable")
    original_facts = tuple(
        runner.OriginalFact(
            fact_id=row["fact_id"],
            claim=row["claim"],
            exact_quote=row["exact_quote"],
            passage_id=row["passage_id"],
            requirement_ids=tuple(row.get("requirement_ids", ())),
            candidate_handle=row.get("candidate_handle"),
            candidate_disposition=row.get("candidate_disposition"),
            relationship_ids=tuple(row.get("relationship_ids", ())),
            numeric_interval=row.get("numeric_interval"),
            deterministic_rejection=bool(row.get("deterministic_rejection", False)),
            basis=row.get("basis", "unspecified"),
            assumptions=tuple(row.get("assumptions", ())),
            rationale=row.get("rationale", ""),
        )
        for row in rows
    )
    return runner.CachedPassagePool(
        qid=question["qid"],
        question=question["original_question"],
        question_sha256=question["question_sha256"],
        original_query_verified=True,
        passages=(),
        original_fact_ids=tuple(fact.fact_id for fact in original_facts),
        original_documents=(),
        original_facts=original_facts,
        original_requirements=(),
    )


def _handle_map(request: dict[str, Any]) -> runner.CoordinatorFactHandleMap:
    return runner._coordinator_fact_handle_map(_replay_pool(request))


def _wire_with_production_handles(
    plan: runner.CoordinatorPlanWire,
    handles: runner.CoordinatorFactHandleMap,
) -> runner.CoordinatorPlanWire:
    saved_to_production = {
        fact_id: handle for handle, fact_id in handles.pairs
    }

    def remap(values: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(saved_to_production.get(value, value) for value in values)

    requirements = tuple(
        msgspec.structs.replace(
            row,
            candidate_dispositions=tuple(
                msgspec.structs.replace(
                    disposition,
                    fact_ids=remap(disposition.fact_ids),
                    relationship_ids=tuple(disposition.relationship_ids),
                )
                for disposition in row.candidate_dispositions
            ),
        )
        for row in plan.requirements
    )
    corrections = tuple(
        msgspec.structs.replace(
            row,
            fact_ids=remap(row.fact_ids),
            invalidates_fact_ids=remap(row.invalidates_fact_ids),
        )
        for row in plan.corrections
    )
    return msgspec.structs.replace(
        plan,
        requirements=requirements,
        corrections=corrections,
    )


def _replay_extraction(
    envelope: dict[str, Any], request: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = msgspec.json.decode(
        envelope["content"].encode("utf-8"), type=runner.ExtractionPayload
    )
    passages = {
        passage["handle"]: passage["text"]
        for passage in request["document"]["passages"]
    }
    requirement_ids = _host_requirement_ids(request)
    audit: list[dict[str, Any]] = []
    normalized = runner._validate_extraction_payload(
        payload,
        requirement_ids=requirement_ids,
        passages=passages,
        audit=audit,
    )
    return normalized, audit


def _replay_annotation(
    envelope: dict[str, Any], request: dict[str, Any]
) -> tuple[object, list[dict[str, Any]]]:
    audit: list[dict[str, Any]] = []
    name = envelope["response_name"]
    if name == "worker_reflection":
        payload = msgspec.json.decode(
            envelope["content"].encode("utf-8"), type=runner.WorkerReflection
        )
        facts = _canonical_facts(request)
        allowed_relationships = {
            relationship_id
            for fact in facts.values()
            for relationship_id in fact.get("relationship_ids", ())
        }
        normalized = runner._validate_reflection_payload(
            payload,
            allowed_fact_ids=set(facts),
            allowed_relationship_ids=allowed_relationships,
            attempted_queries=tuple(request.get("attempted_queries", ())),
            original_question=request["question_context"]["original_question"],
            audit=audit,
        )
        return normalized, audit
    if name == "evidence_packet":
        payload = msgspec.json.decode(
            envelope["content"].encode("utf-8"), type=runner.PacketSynthesis
        )
        scopes = _packet_scopes(request)
        normalized = runner._validate_packet_synthesis(
            payload,
            relevant_fact_ids=set(scopes.relevant_fact_ids),
            known_fact_ids=set(scopes.known_fact_ids),
            new_fact_ids=set(scopes.new_fact_ids),
            allowed_relationship_ids=set(scopes.allowed_relationship_ids),
            allowed_contradictions=set(scopes.allowed_contradictions),
            audit=audit,
        )
        return normalized, audit
    raise AssertionError(f"unsupported annotation response: {name}")


def test_saved_v20_rejections_replay_at_each_production_boundary() -> None:
    paths = _failure_paths()
    if not paths:
        pytest.skip("private V20 replay artifacts are not available")
    _verify_v20_manifest()

    counts: Counter[tuple[str, str]] = Counter()
    safe_normalized = 0
    unsupported_quotes = 0
    coordinator_replayed = 0
    final_citation_rejected = 0

    for path in paths:
        envelope, request = _saved_failure(path)
        category = envelope["diagnostic"]["reason_code"]
        counts[(envelope["response_name"], category)] += 1
        if envelope["response_name"] == "document_extraction":
            if category == "candidate_direct_has_assumptions":
                normalized, _audit = _replay_extraction(envelope, request)
                assert normalized["facts"]
                assert any(
                    row["basis"] == "inferred" and row["assumptions"]
                    for row in normalized["facts"]
                )
                assert all(
                    not row["assumptions"] or row["basis"] == "inferred"
                    for row in normalized["facts"]
                )
                safe_normalized += 1
            else:
                with pytest.raises(ValueError, match="unsupported quote"):
                    _replay_extraction(envelope, request)
                unsupported_quotes += 1
        elif envelope["response_name"] in {"worker_reflection", "evidence_packet"}:
            normalized, _audit = _replay_annotation(envelope, request)
            assert any(
                row.basis == "inferred"
                for row in normalized.candidate_dispositions
            )
            safe_normalized += 1
        elif envelope["response_name"].startswith("coordinator_plan"):
            wire = msgspec.json.decode(
                envelope["content"].encode("utf-8"),
                type=runner.CoordinatorPlanWire,
            )
            facts = _canonical_facts(request)
            current = _ledger(request)
            handles = _handle_map(request)
            wire = _wire_with_production_handles(wire, handles)
            normalized = runner._normalize_wire_coordinator_plan(
                wire,
                fact_handles=handles,
                canonical_facts=facts,
                current_ledger=current,
            )
            for row in normalized.requirements:
                current_row = next(
                    value
                    for value in current
                    if value.requirement_id == row.requirement_id
                )
                proposed = _dispositions(
                    [msgspec.to_builtins(value) for value in row.candidate_dispositions]
                )
                transition = reduce_requirement_evidence(
                    current_row,
                    canonical_facts=facts,
                    proposed_dispositions=proposed,
                    proposed_support_fact_ids=row.support_fact_ids,
                    proposed_status=row.status,
                )
                assert row.support_fact_ids == transition.requirement.support_fact_ids
            coordinator_replayed += 1
        elif envelope["response_name"] == "coordinated_final_answer_v3":
            payload = msgspec.json.decode(
                envelope["content"].encode("utf-8"),
                type=runner.CoordinatedAnswerPayload,
            )
            facts = _canonical_facts(request)
            with pytest.raises(ValueError, match="outside the ledger"):
                runner._validate_coordinated_answer_payload(
                    payload,
                    allowed_fact_ids=set(facts),
                    ledger_support_ids={
                        fact_id
                        for row in request["requirement_evidence_ledger"]
                        for fact_id in row.get("support_fact_ids", ())
                    },
                    citation_required=True,
                    fact_candidate_handles={
                        fact_id: {fact["candidate_handle"]}
                        for fact_id, fact in facts.items()
                        if fact.get("candidate_handle")
                    },
                    fact_quotes={
                        fact_id: fact.get("exact_quote", "")
                        for fact_id, fact in facts.items()
                    },
                    candidate_registry=CandidateRegistry(
                        tuple(
                            (row["candidate_id"], row["label"])
                            for row in request["candidate_registry"]
                        )
                    ),
                )
            final_citation_rejected += 1

    assert sum(counts.values()) == 41
    assert safe_normalized == 29
    assert unsupported_quotes == 4
    assert coordinator_replayed == 6
    assert final_citation_rejected == 2
    assert counts[("document_extraction", "candidate_direct_has_assumptions")] == 26
    assert counts[("worker_reflection", "candidate_direct_has_assumptions")] == 2
    assert counts[("evidence_packet", "candidate_direct_has_assumptions")] == 1
    assert counts[("document_extraction", "extraction_quote_not_supported")] == 4


def _fact(
    fact_id: str,
    *,
    candidate: str | None,
    requirement: str,
    disposition: str | None = "support",
    assumptions: tuple[str, ...] = (),
    exact_quote: str | None = None,
) -> dict[str, Any]:
    return {
        "fact_id": fact_id,
        "claim": f"Sanitized observation {fact_id}.",
        "exact_quote": exact_quote or f"Sanitized observation {fact_id}.",
        "passage_id": f"sanitized-{fact_id}",
        "requirement_ids": [requirement],
        "candidate_handle": candidate,
        "candidate_disposition": disposition,
        "relationship_ids": [],
        "deterministic_rejection": False,
        "basis": "direct",
        "assumptions": list(assumptions),
        "rationale": "The sanitized source observation is retained for replay.",
    }


def _support(
    candidate: str,
    fact_id: str,
    *,
    assumptions: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "candidate_handle": candidate,
        "disposition": "support",
        "fact_ids": [fact_id],
        "relationship_ids": [],
        "basis": "inferred" if assumptions else "direct",
        "assumptions": list(assumptions),
        "rationale": "The sanitized replay relationship is explicit.",
        "revises_prior": False,
    }


def test_arabic_five_versus_one_uses_canonical_support() -> None:
    facts = {
        f"F{index}": _fact(
            f"F{index}", candidate=f"source-{index}", requirement="answer-target"
        )
        for index in range(1, 6)
    }
    facts["F2"]["candidate_disposition"] = "uncertain"
    facts["F3"]["candidate_disposition"] = "other"
    facts["F4"]["candidate_disposition"] = "reject"
    facts["F5"]["deterministic_rejection"] = True
    transition = reduce_requirement_evidence(
        RequirementEvidence("answer-target", "Sanitized answer target."),
        canonical_facts=facts,
        proposed_dispositions=tuple(
            _dispositions(
                [
                    _support(
                        "answer",
                        fact_id,
                        assumptions=("The source-to-answer relationship is explicit.",),
                    )
                ]
            )[0]
            for fact_id in facts
        ),
        proposed_support_fact_ids=tuple(facts),
        proposed_status="partial",
    )
    assert transition.requirement.support_fact_ids == ("F1",)
    assert transition.withheld_support_fact_ids == ("F2", "F3", "F4", "F5")


def test_malayalam_zero_canonical_support_has_no_answer_proposal() -> None:
    facts = [
        _fact("F_UNCERTAIN", candidate="source", requirement="answer-target"),
        _fact("F_INCOMPLETE", candidate="source", requirement="answer-target"),
    ]
    facts[0]["candidate_disposition"] = "uncertain"
    ledger = [
        {
            "requirement_id": "answer-target",
            "need": "Sanitized native answer target.",
            "status": "partial",
            "support_fact_ids": [],
            "contradictions": [],
            "acceptance_condition": "A canonical answer witness is required.",
            "candidate_rejections": [],
            "candidate_dispositions": [_support("source", "F_UNCERTAIN")],
        }
    ]
    view = project_final_evidence(
        facts=facts,
        accepted_facts=[],
        packets=[],
        requirement_ledger=ledger,
        base_payload={"original_question": "Sanitized native question."},
    )
    assert view["answer_proposals"] == []
    assert view["eligible_answer_candidates"] == []


def test_final_citation_is_host_derived_from_the_answer_target() -> None:
    facts = [
        _fact("F_TARGET", candidate="target", requirement="answer-target"),
        _fact("F_CONTEXT", candidate="context", requirement="ancillary"),
    ]
    ledger = [
        {
            "requirement_id": "answer-target",
            "need": "Sanitized requested value.",
            "status": "supported",
            "support_fact_ids": ["F_TARGET"],
            "contradictions": [],
            "acceptance_condition": "The requested value is witnessed.",
            "candidate_rejections": [],
            "candidate_dispositions": [_support("target", "F_TARGET")],
        },
        {
            "requirement_id": "ancillary",
            "need": "Sanitized context.",
            "status": "supported",
            "support_fact_ids": ["F_CONTEXT"],
            "contradictions": [],
            "acceptance_condition": "Context is observed.",
            "candidate_rejections": [],
            "candidate_dispositions": [_support("context", "F_CONTEXT")],
        },
    ]
    view = project_final_evidence(
        facts=facts,
        accepted_facts=[],
        packets=[],
        requirement_ledger=ledger,
        base_payload={"original_question": "Sanitized native question."},
    )
    proposal = view["answer_proposals"][0]
    resolved = runner.resolve_answer_proposal(
        proposal_id=proposal["proposal_id"],
        answer="Sanitized value.",
        final_view=view,
        copied_fact_ids=("F_CONTEXT",),
    )
    assert resolved.cited_fact_ids == ("F_TARGET",)
    assert resolved.answer_candidate_handle == "target"


def test_russian_conditional_value_recovers_as_tentative_answer() -> None:
    fact = _fact(
        "F_VALUE",
        candidate="conditional-target",
        requirement="answer-target",
        assumptions=("The candidate identity remains conditional.",),
        exact_quote="Sanitized value witness.",
    )
    ledger = [
        {
            "requirement_id": "answer-target",
            "need": "Sanitized requested value.",
            "status": "partial",
            "support_fact_ids": ["F_VALUE"],
            "contradictions": [],
            "acceptance_condition": "A value witness is present.",
            "candidate_rejections": [],
            "candidate_dispositions": [
                _support(
                    "conditional-target",
                    "F_VALUE",
                    assumptions=("The candidate identity remains conditional.",),
                )
            ],
        }
    ]
    view = project_final_evidence(
        facts=[fact],
        accepted_facts=[],
        packets=[],
        requirement_ledger=ledger,
        base_payload={"original_question": "Sanitized conditional question."},
    )
    proposal = view["answer_proposals"][0]
    checkpoint = runner.ProposalCheckpoint(
        proposal_id=proposal["proposal_id"],
        answer_wording="Sanitized value witness.",
        evidence_state_sha256=runner.evidence_state_digest(view),
    )
    result = runner.total_finalize_from_checkpoint(
        selected_proposal=checkpoint,
        final_view=view,
        answer_wording=None,
        research_stop_reason="ProviderTransportError",
        finalization_status="failed",
        audit_status="unavailable",
    )
    assert result.answer_kind == "tentative_answer"
    assert result.cited_fact_ids == ("F_VALUE",)
    validate_research_answer(
        {
            "answer": result.answer,
            "answer_kind": result.answer_kind,
            "evidence_status": "partial",
            "cited_fact_ids": list(result.cited_fact_ids),
            "unresolved": list(result.assumptions),
            "usage": asdict(ResearchUsage()),
        },
        allowed_fact_ids={"F_VALUE"},
    )
