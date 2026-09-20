#!/usr/bin/env python3
# ruff: noqa: E501
"""Run the frozen Issue #7 original-vs-planning passage experiment.

All outputs from this runner are private. Only the separately reviewed aggregate
report under ``reports/experiments`` belongs in Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import msgspec
import numpy as np
from verify_full_index import EXPECTED_DIMENSION, load_shard_inputs

from mast_retrieval.artifact_store import (
    ArtifactStore,
    ArtifactValidationError,
)
from mast_retrieval.embedding import load_validated_passages
from mast_retrieval.issue7_eval import (
    equalize_candidate_pools,
    filter_planned_searches,
    fuse_document_rankings,
    judge_agreement,
    ndcg_at_k,
    paired_bootstrap_interval,
    precision_at_k,
    rank_passages,
    select_stratified_qids,
)
from mast_retrieval.llm_cache import LLMCacheIdentity, LLMResponseCache
from mast_retrieval.models.hf_embedding import (
    load_embedding_model,
    load_model_registry,
)
from mast_retrieval.models.qwen_reranker import (
    OFFICIAL_INSTRUCTION,
    QwenReranker,
    load_reranker_registry,
)
from mast_retrieval.query_embedding_cache import (
    QueryEmbeddingCache,
    QueryEmbeddingIdentity,
)
from mast_retrieval.quick_screen import rank_exact_manifests
from mast_retrieval.types import Passage, RankedDocument, ScoredPassage

SCHEMA = "mast-issue7-planning-eval-v1"
QUERY_REVISION = "a03771f51db22a0385e1ee36ff2776f11092ec53"
CORPUS_REVISION = "8c0eab1689410716fe699083b4ea5898e7cc3673"
EMBEDDING_REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
RERANKER_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
PLANNER_MODEL = "google/gemini-3.7-flash"
PLANNER_ENDPOINT_REVISION = "google/gemini-3.7-flash-20260813"
JUDGE_MODEL = PLANNER_MODEL
FALLBACK_JUDGE_MODEL = "openai/gpt-5.4-mini"
FALLBACK_JUDGE_ENDPOINT_REVISION = "openai/gpt-5.4-mini-20260317"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_ENDPOINTS_URL = (
    "https://openrouter.ai/api/v1/models/google/gemini-3.7-flash/endpoints"
)
SAMPLE_SEED = 20260823
BOOTSTRAP_SEED = 20260823
BOOTSTRAP_SAMPLES = 10_000
RANK_CONSTANT = 60
TOP_DOCUMENTS = 100
PASSAGES_PER_DOCUMENT = 2
RERANKER_INPUT_LIMIT = 200
FINAL_DEPTH = 20
QUERY_EMBEDDING_INFERENCE_DTYPE = "float16"
QUERY_EMBEDDING_BATCH_SIZE = 4
RERANKER_MAX_TOKENS = 4096
RERANKER_BATCH_SIZE = 4
PLANNER_COST_CAP_USD = 0.10
JUDGE_COST_CAP_USD = 4.00
TOTAL_EXTERNAL_COST_CAP_USD = 5.50
AGREEMENT_SAMPLE_SIZE = 50
AGREEMENT_BINARY_MINIMUM = 0.80
AGREEMENT_KAPPA_MINIMUM = 0.60
SMALLEST_WORTHWHILE_EFFECT = 0.05
MAXIMUM_REGRESSION_RATE = 0.30
EXPANSION_QUERY_COUNT = 24

PLANNER_SYSTEM_PROMPT = """You plan semantic searches for an embedding-based document retriever.

Given one question, produce the smallest set of independently useful semantic searches needed to retrieve evidence for answering it. Use one search by default. Use zero planned searches only when the original question is already the best complete semantic retrieval description. Add another search only when it targets a genuinely separate evidence source that the first search does not cover. Each search must be executable before seeing retrieval results.

Requirements:
- Make each query_source one or two grammatical natural-language sentences describing the evidence needed for semantic matching.
- Do not write keyword lists, quoted-term strings, Boolean expressions, or web-search syntax.
- Preserve important names, relationships, dates, numbers, comparisons, exclusions, and quoted phrases.
- Write query_source in the same language as the question.
- Write plan_en and debug_en in concise English for audit only.
- Use only facts explicitly stated in the question. Do not answer, infer, or guess any missing name, event, title, organization, technical term, or other fact, even when the inference seems obvious.
- If the question refers generically to an unknown item such as a person, drug, battle, book, or company, keep it generic rather than supplying a likely identity.
- Do not create searches that depend on results from another search.
- Every additional search must have a distinct evidence purpose and substantially different constraints. Merge overlapping searches.
- Return only the requested JSON schema.
"""

JUDGE_SYSTEM_PROMPT = """You judge whether one passage helps answer one question.

Use only the supplied question and passage. Do not use outside knowledge. Do not infer relevance from missing context. Return relevance 0 when unrelated, 1 when topically related but not useful, 2 when it supplies useful intermediate, identifying, bridge, or supporting evidence, and 3 when it supplies direct or decisive evidence. Similarity to another passage is irrelevant: judge this passage independently. Return only the requested JSON schema.
"""


class PlannedSearch(msgspec.Struct, frozen=True):
    query_source: str
    debug_en: str


class SearchPlan(msgspec.Struct, frozen=True):
    plan_en: str
    searches: tuple[PlannedSearch, ...]


class PlannerRecord(msgspec.Struct, frozen=True):
    model_requested: str
    model_returned: str
    provider: str
    endpoint_revision: str
    latency_seconds: float
    usage: dict[str, Any]
    plan: SearchPlan


class Judgment(msgspec.Struct, frozen=True):
    relevance: int
    reason: str


class JudgeRecord(msgspec.Struct, frozen=True):
    model_requested: str
    model_returned: str
    provider: str
    endpoint_revision: str
    latency_seconds: float
    usage: dict[str, Any]
    judgment: Judgment


class JudgeSafetyBlock(RuntimeError):
    def __init__(self, *, provider_calls: int, reported_cost: float) -> None:
        super().__init__("judge provider blocked prohibited content")
        self.provider_calls = provider_calls
        self.reported_cost = reported_cost


PLANNER_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "semantic_search_plan",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["plan_en", "searches"],
            "properties": {
                "plan_en": {"type": "string", "minLength": 1, "maxLength": 400},
                "searches": {
                    "type": "array",
                    "minItems": 0,
                    "maxItems": 6,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["query_source", "debug_en"],
                        "properties": {
                            "query_source": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": 1000,
                            },
                            "debug_en": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": 400,
                            },
                        },
                    },
                },
            },
        },
    },
}

JUDGE_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "passage_relevance",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["relevance", "reason"],
            "properties": {
                "relevance": {"type": "integer", "minimum": 0, "maximum": 3},
                "reason": {"type": "string", "minLength": 1, "maxLength": 300},
            },
        },
    },
}


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(value.encode())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(_canonical_json(value) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"private artifact is not a JSON object: {path.name}")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_questions(path: Path) -> dict[str, str]:
    rows = _load_jsonl(path)
    questions = {str(row["qid"]): str(row["query"]) for row in rows}
    if len(questions) != len(rows):
        raise ValueError("private query file contains duplicate qids")
    return questions


def _prompt_hashes() -> dict[str, str]:
    return {
        "planner_system_prompt_sha256": _sha256_text(PLANNER_SYSTEM_PROMPT),
        "planner_response_schema_sha256": _sha256_text(
            _canonical_json(PLANNER_RESPONSE_SCHEMA)
        ),
        "judge_system_prompt_sha256": _sha256_text(JUDGE_SYSTEM_PROMPT),
        "judge_response_schema_sha256": _sha256_text(
            _canonical_json(JUDGE_RESPONSE_SCHEMA)
        ),
        "reranker_instruction_sha256": _sha256_text(OFFICIAL_INSTRUCTION),
    }


def freeze(args: argparse.Namespace) -> dict[str, Any]:
    labels = {
        str(row["qid"]): str(row["route"]) for row in _load_jsonl(args.audit_labels)
    }
    if len(labels) != 50:
        raise ValueError("structural audit must contain exactly 50 English qids")
    development_rows = _read_json(args.planner_development).get("results")
    if not isinstance(development_rows, list) or len(development_rows) != 6:
        raise ValueError("planner development artifact must contain six rows")
    prompt_development_qids = tuple(str(row["qid"]) for row in development_rows)
    if len(set(prompt_development_qids)) != 6:
        raise ValueError("planner development qids must be unique")
    calibration_qids = prompt_development_qids[:5]
    allocations = {
        "original_only_candidate": 2,
        "one_shot_plan": 8,
        "iterative_likely": 10,
    }
    heldout_qids = select_stratified_qids(
        labels,
        excluded=set(prompt_development_qids),
        allocations=allocations,
        seed=SAMPLE_SEED,
    )
    expansion_qids = tuple(
        qid
        for qid in labels
        if qid not in set(prompt_development_qids) | set(heldout_qids)
    )
    if len(expansion_qids) != EXPANSION_QUERY_COUNT:
        raise ValueError("remaining expansion sample must contain exactly 24 qids")
    questions = _load_questions(args.queries)
    required = (
        set(prompt_development_qids) | set(heldout_qids) | set(expansion_qids)
    )
    if not required <= questions.keys():
        raise ValueError("frozen sample qid is absent from the private query file")
    ordered_heldout = tuple(heldout_qids)
    frozen = {
        "schema": SCHEMA,
        "status": "frozen_before_heldout_retrieval",
        "query_revision": QUERY_REVISION,
        "query_file_sha256": _sha256_file(args.queries),
        "audit_labels_sha256": _sha256_file(args.audit_labels),
        "planner_development_sha256": _sha256_file(args.planner_development),
        "eligible_query_count": 50,
        "prompt_development_qids": list(prompt_development_qids),
        "prompt_development_qids_sha256": _sha256_text(
            _canonical_json(prompt_development_qids)
        ),
        "calibration_qids": list(calibration_qids),
        "calibration_qids_sha256": _sha256_text(_canonical_json(calibration_qids)),
        "heldout_qids": list(ordered_heldout),
        "heldout_qids_sha256": _sha256_text(_canonical_json(ordered_heldout)),
        "expansion_qids": list(expansion_qids),
        "expansion_qids_sha256": _sha256_text(_canonical_json(expansion_qids)),
        "sample_seed": SAMPLE_SEED,
        "heldout_strata": allocations,
        "planner": {
            "provider": "openrouter",
            "base_url": OPENROUTER_URL,
            "model": PLANNER_MODEL,
            "endpoint_revision": PLANNER_ENDPOINT_REVISION,
            "upstream_provider": "Google",
            "provider_route": "google-vertex",
            "provider_fallbacks": False,
            "require_parameters": False,
            "data_collection_restricted": False,
            "zero_data_retention_required": False,
            "cache_schema": "mast-semantic-planner-v3",
            "reasoning_effort": "low",
            "max_tokens": 1000,
            "temperature": 0,
            "seed": 42,
            "maximum_searches": 6,
            "repair_attempts": 1,
            "invalid_fallback": "zero_planned_searches",
            "duplicate_policy": "NFKC case punctuation whitespace equality only",
            "semantic_duplicate_suppression": False,
            "specific_guardrail": "reject introduced numbers and non-initial capitalized tokens",
        },
        "retrieval": {
            "corpus_revision": CORPUS_REVISION,
            "embedding_model": "Qwen/Qwen3-Embedding-8B",
            "embedding_revision": EMBEDDING_REVISION,
            "exact_search": True,
            "top_documents": TOP_DOCUMENTS,
            "passages_per_document": PASSAGES_PER_DOCUMENT,
            "rank_constant": RANK_CONSTANT,
            "reranker_input_limit": RERANKER_INPUT_LIMIT,
            "equalize_candidate_pool_sizes": True,
        },
        "reranker": {
            "model": "Qwen/Qwen3-Reranker-0.6B",
            "model_revision": RERANKER_REVISION,
            "tokenizer_revision": RERANKER_REVISION,
            "prompt": "official_model_card_yes_no",
            "max_input_tokens": RERANKER_MAX_TOKENS,
            "over_limit_policy": "reject_before_any_inference_for_query",
            "dtype": "float16",
            "attention_implementation": "sdpa",
            "batch_size": RERANKER_BATCH_SIZE,
            "tie_break": "passage_id_ascending",
            "query": "untouched_organizer_question_for_both_arms",
            "final_depth": FINAL_DEPTH,
        },
        "judge": {
            "provider": "openrouter",
            "base_url": OPENROUTER_URL,
            "model": JUDGE_MODEL,
            "endpoint_revision": PLANNER_ENDPOINT_REVISION,
            "upstream_provider": "Google",
            "provider_route": "google-vertex",
            "provider_fallbacks": False,
            "require_parameters": False,
            "data_collection_restricted": False,
            "zero_data_retention_required": False,
            "cache_schema": "mast-pointwise-passage-judge-v2",
            "reference_answer": None,
            "reasoning_effort": "low",
            "temperature": 0,
            "max_tokens": 200,
            "primary_seed": 42,
            "secondary_seed": 43,
            "invalid_attempts": 2,
            "agreement_sample_size": AGREEMENT_SAMPLE_SIZE,
            "binary_agreement_minimum": AGREEMENT_BINARY_MINIMUM,
            "quadratic_weighted_kappa_minimum": AGREEMENT_KAPPA_MINIMUM,
            "safety_block_policy": "rejudge_all_pooled_passages_for_question",
            "safety_fallback": {
                "model": FALLBACK_JUDGE_MODEL,
                "endpoint_revision": FALLBACK_JUDGE_ENDPOINT_REVISION,
                "upstream_provider": "Azure",
                "provider_route": "azure",
                "provider_fallbacks": False,
                "require_parameters": False,
                "cache_schema": "mast-pointwise-passage-judge-fallback-v1",
                "normal_max_tokens": 400,
                "repair_max_tokens": 1000,
            },
        },
        "metrics": {
            "primary": "paired_delta_judged_precision_at_10_relevance_gte_2_post_rerank",
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_interval": 0.95,
            "win": "delta_precision_at_10_gt_0",
            "tie": "delta_precision_at_10_eq_0",
            "regression": "delta_precision_at_10_lt_0",
        },
        "decision": {
            "smallest_worthwhile_effect": SMALLEST_WORTHWHILE_EFFECT,
            "maximum_regression_rate": MAXIMUM_REGRESSION_RATE,
            "retain": "mean_delta_gte_0.05 and ci_low_gte_-0.02 and regression_rate_lte_0.30",
            "reject": "mean_delta_lte_0 or regression_rate_gt_0.50",
            "expand": "otherwise",
            "expansion_query_count": EXPANSION_QUERY_COUNT,
        },
        "cost_caps_usd": {
            "planner": PLANNER_COST_CAP_USD,
            "judge": JUDGE_COST_CAP_USD,
            "total_external": TOTAL_EXTERNAL_COST_CAP_USD,
        },
        "hashes": _prompt_hashes(),
    }
    _atomic_json(args.run_dir / "frozen.json", frozen)
    return {
        "status": frozen["status"],
        "eligible_query_count": 50,
        "calibration_query_count": len(calibration_qids),
        "heldout_query_count": len(heldout_qids),
        "expansion_query_count": len(expansion_qids),
        "heldout_strata": allocations,
        "heldout_qids_sha256": frozen["heldout_qids_sha256"],
        "frozen_sha256": _sha256_file(args.run_dir / "frozen.json"),
        "hashes": frozen["hashes"],
    }


def _store() -> ArtifactStore:
    return ArtifactStore.from_env()


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    frozen = _read_json(args.run_dir / "frozen.json")
    if frozen.get("schema") != SCHEMA:
        raise ValueError("frozen experiment schema is invalid")
    if _sha256_file(args.queries) != frozen["query_file_sha256"]:
        raise ValueError("private query file does not match the frozen experiment")
    request = urllib.request.Request(OPENROUTER_ENDPOINTS_URL, method="GET")
    with urllib.request.urlopen(request, timeout=30) as response:
        endpoint_payload = json.loads(response.read().decode())
    endpoints = endpoint_payload.get("data", {}).get("endpoints", [])
    matching = [
        row
        for row in endpoints
        if row.get("provider_name") == "Google"
        and PLANNER_ENDPOINT_REVISION in str(row.get("name", ""))
    ]
    if not matching:
        raise RuntimeError("frozen OpenRouter upstream endpoint is unavailable")
    store = _store()
    canary = _canonical_json(
        {"schema": SCHEMA, "purpose": "private-cache-preflight"}
    ).encode()
    canary_key = f"{store.namespace}/preflight/{SCHEMA}/{_sha256_bytes(canary)}.json"
    if not store.write(canary_key, canary):
        raise RuntimeError("private L2 cache preflight write failed")
    store.evict_local(canary_key)

    def decode_canary(payload: bytes) -> bytes:
        if payload != canary:
            raise ArtifactValidationError("cache preflight canary mismatch")
        return payload

    if store.read_validated(canary_key, decode_canary) != canary:
        raise RuntimeError("private L2 cache preflight read failed")
    largest_partition = max(
        len(frozen["heldout_qids"]), len(frozen["expansion_qids"])
    )
    return {
        "status": "passed",
        "private_l2_round_trip": True,
        "planner_endpoint_revision": PLANNER_ENDPOINT_REVISION,
        "maximum_planner_calls": largest_partition * 2,
        "maximum_judge_pairs": largest_partition * 4 * FINAL_DEPTH,
        "maximum_reranker_pairs": largest_partition * 2 * RERANKER_INPUT_LIMIT,
        "planner_cost_cap_usd": PLANNER_COST_CAP_USD,
        "judge_cost_cap_usd": JUDGE_COST_CAP_USD,
        "total_external_cost_cap_usd": TOTAL_EXTERNAL_COST_CAP_USD,
    }


def _provider_options() -> dict[str, Any]:
    return {
        "order": ["google-vertex"],
        "allow_fallbacks": False,
        "require_parameters": False,
    }


def _planner_body(question: str, *, repair: bool) -> dict[str, Any]:
    prompt = PLANNER_SYSTEM_PROMPT
    if repair:
        prompt += (
            "\nThis is the single permitted repair attempt. The prior response was "
            "not valid. Re-emit a complete response matching the schema exactly.\n"
        )
    return {
        "model": PLANNER_MODEL,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": question},
        ],
        "response_format": PLANNER_RESPONSE_SCHEMA,
        "reasoning": {"effort": "low"},
        "temperature": 0,
        "max_tokens": 1000,
        "seed": 42,
        "provider": _provider_options(),
    }


def _judge_body(
    question: str,
    passage: str,
    *,
    seed: int,
    repair: bool,
    model: str = JUDGE_MODEL,
    provider_options: Mapping[str, Any] | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    prompt = JUDGE_SYSTEM_PROMPT
    if repair:
        prompt += (
            "\nThis is the single permitted repair attempt. Return a complete valid "
            "judgment matching the schema exactly.\n"
        )
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": f"Question:\n{question}\n\nPassage:\n{passage}",
            },
        ],
        "response_format": JUDGE_RESPONSE_SCHEMA,
        "reasoning": {"effort": "low"},
        "temperature": 0,
        "max_tokens": max_tokens or (200 if not repair else 400),
        "seed": seed,
        "provider": dict(provider_options or _provider_options()),
    }


def _openrouter(body: Mapping[str, Any]) -> tuple[dict[str, Any], float]:
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required for an uncached call")
    request = urllib.request.Request(
        OPENROUTER_URL,
        data=_canonical_json(body).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://mast-benchmark.github.io/",
            "X-Title": "MAST 2026 private Issue 7 evaluation",
        },
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            value = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"OpenRouter request failed with HTTP {exc.code}") from None
    if not isinstance(value, dict):
        raise ValueError("OpenRouter response was not a JSON object")
    return value, time.monotonic() - started


def _response_content(raw: Mapping[str, Any]) -> bytes:
    try:
        content = raw["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ValueError("OpenRouter response has no structured content") from None
    if not isinstance(content, str):
        raise ValueError("OpenRouter structured content is not text")
    return content.encode()


def _usage(raw: Mapping[str, Any]) -> dict[str, Any]:
    usage = raw.get("usage")
    if not isinstance(usage, dict):
        raise ValueError("OpenRouter response has no usage record")
    cost = usage.get("cost")
    if not isinstance(cost, (int, float)) or cost < 0:
        raise ValueError("OpenRouter response has no valid reported cost")
    return dict(usage)


def _planner_call(
    question: str, cache: LLMResponseCache
) -> tuple[PlannerRecord | None, bool, bool, int, float]:
    provider_calls = 0
    reported_cost = 0.0
    for repair in (False, True):
        body = _planner_body(question, repair=repair)
        identity = LLMCacheIdentity(
            schema="mast-semantic-planner-v3",
            provider="openrouter",
            base_url=OPENROUTER_URL,
            model=PLANNER_MODEL,
            request=body,
        )
        cached = cache.read(identity, PlannerRecord)
        if cached is not None:
            return cached, provider_calls == 0, repair, provider_calls, reported_cost
        raw, latency = _openrouter(body)
        usage = _usage(raw)
        provider_calls += 1
        reported_cost += float(usage["cost"])
        try:
            plan = msgspec.json.decode(_response_content(raw), type=SearchPlan)
            if not plan.plan_en.strip() or len(plan.searches) > 6:
                raise ValueError("planner response domain validation failed")
            if any(
                not row.query_source.strip() or not row.debug_en.strip()
                for row in plan.searches
            ):
                raise ValueError("planner search fields are empty")
            record = PlannerRecord(
                model_requested=PLANNER_MODEL,
                model_returned=str(raw.get("model", "")),
                provider=str(raw.get("provider", "")),
                endpoint_revision=PLANNER_ENDPOINT_REVISION,
                latency_seconds=latency,
                usage=usage,
                plan=plan,
            )
            if record.provider != "Google" or record.model_returned != PLANNER_MODEL:
                raise ValueError("planner returned unexpected model or provider")
            if not cache.write(identity, record, PlannerRecord):
                raise RuntimeError("planner response retained only in L1; stop")
            return record, False, repair, provider_calls, reported_cost
        except (msgspec.DecodeError, msgspec.ValidationError, ValueError):
            if repair:
                return None, False, True, provider_calls, reported_cost
    raise AssertionError("unreachable")


def plan(args: argparse.Namespace) -> dict[str, Any]:
    frozen = _read_json(args.run_dir / "frozen.json")
    qids = tuple(str(value) for value in frozen[f"{args.partition}_qids"])
    questions = _load_questions(args.queries)
    cache = LLMResponseCache(_store(), namespace=os.environ["MAST_CACHE_NAMESPACE"])
    rows: list[dict[str, Any]] = []
    new_calls = 0
    cache_hits = 0
    new_cost = 0.0
    for qid in qids:
        record, cache_hit, repaired, provider_calls, reported_cost = _planner_call(
            questions[qid], cache
        )
        new_calls += provider_calls
        new_cost += reported_cost
        if record is None:
            rows.append(
                {
                    "qid": qid,
                    "query_sha256": _sha256_text(questions[qid]),
                    "fallback": True,
                    "cache_hit": False,
                    "repair_used": True,
                    "plan": None,
                    "accepted_searches": [],
                    "rejected_searches": [],
                }
            )
            continue
        if cache_hit:
            cache_hits += 1
        if new_cost > PLANNER_COST_CAP_USD:
            raise RuntimeError("planner cost cap exceeded")
        filtered = filter_planned_searches(
            questions[qid], tuple(row.query_source for row in record.plan.searches)
        )
        rows.append(
            {
                "qid": qid,
                "query_sha256": _sha256_text(questions[qid]),
                "fallback": False,
                "cache_hit": cache_hit,
                "repair_used": repaired,
                "model_returned": record.model_returned,
                "provider": record.provider,
                "latency_seconds": record.latency_seconds,
                "usage": record.usage,
                "plan": msgspec.to_builtins(record.plan),
                "accepted_searches": list(filtered.accepted),
                "rejected_searches": [
                    {"text": row.text, "reason": row.reason}
                    for row in filtered.rejected
                ],
            }
        )
    result = {
        "schema": SCHEMA,
        "status": "planned",
        "partition": args.partition,
        "frozen_sha256": _sha256_file(args.run_dir / "frozen.json"),
        "query_count": len(rows),
        "new_provider_calls": new_calls,
        "cache_hits": cache_hits,
        "new_reported_cost_usd": new_cost,
        "fallback_count": sum(row["fallback"] for row in rows),
        "accepted_search_count": sum(len(row["accepted_searches"]) for row in rows),
        "rejected_search_count": sum(len(row["rejected_searches"]) for row in rows),
        "items": rows,
    }
    output = args.run_dir / args.partition / "plans.json"
    _atomic_json(output, result)
    return {key: value for key, value in result.items() if key != "items"}


def _ordered_passages(documents: Sequence[RankedDocument]) -> tuple[ScoredPassage, ...]:
    values = [row for document in documents for row in document.passages]
    values.sort(key=lambda row: (-row.score, row.passage.passage_id))
    return tuple(values)


def _passage_payload(passage: Passage) -> dict[str, Any]:
    return {
        "passage_id": passage.passage_id,
        "docid": passage.docid,
        "ordinal": passage.ordinal,
        "start_char": passage.start_char,
        "end_char": passage.end_char,
        "text": passage.text,
        "text_sha256": passage.text_sha256,
    }


def _document_payload(document: RankedDocument) -> dict[str, Any]:
    return {
        "docid": document.docid,
        "score": document.score,
        "passages": [
            {"passage_id": row.passage.passage_id, "score": row.score}
            for row in document.passages
        ],
    }


def _planned_lane_texts(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[str], list[tuple[int, int]]]:
    plans_path = args.run_dir / args.partition / "plans.json"
    plans = _read_json(plans_path)
    if plans.get("status") != "planned" or plans.get("partition") != args.partition:
        raise ValueError("planner artifact is invalid")
    questions = _load_questions(args.queries)
    lane_texts: list[str] = []
    spans: list[tuple[int, int]] = []
    for item in plans["items"]:
        start = len(lane_texts)
        lane_texts.append(questions[item["qid"]])
        lane_texts.extend(str(value) for value in item["accepted_searches"])
        spans.append((start, len(lane_texts)))
    return plans, lane_texts, spans


def _embed_query_lanes(
    lane_texts: Sequence[str], *, device: str
) -> tuple[np.ndarray, QueryEmbeddingIdentity, bool, bool]:
    registry = load_model_registry()
    spec = registry["qwen3_8b"]
    if spec.max_input_tokens is None:
        raise ValueError("Qwen embedding token limit is missing from registry")
    identity = QueryEmbeddingIdentity(
        model_id=spec.model_id,
        model_revision=spec.revision,
        tokenizer_revision=spec.tokenizer_revision or spec.revision,
        query_instruction=spec.query_instruction,
        query_template=spec.query_template or "Instruct: {instruction}\nQuery: {text}",
        pooling=spec.pooling,
        max_input_tokens=spec.max_input_tokens,
        normalize=spec.normalize,
        inference_dtype=QUERY_EMBEDDING_INFERENCE_DTYPE,
        model_batch_size=QUERY_EMBEDDING_BATCH_SIZE,
        dimension=EXPECTED_DIMENSION,
        output_dtype="float32",
        text_sha256=tuple(_sha256_text(value) for value in lane_texts),
    )
    store = _store()
    query_cache = QueryEmbeddingCache(
        store, namespace=os.environ["MAST_CACHE_NAMESPACE"]
    )
    vectors = query_cache.read(identity)
    embedding_cache_hit = vectors is not None
    model_loaded = False
    if vectors is None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("torch is required to embed retrieval queries") from exc
        model = load_embedding_model(
            "qwen3_8b",
            device=device,
            dtype=torch.float16,
            inference_dtype=QUERY_EMBEDDING_INFERENCE_DTYPE,
            batch_size=QUERY_EMBEDDING_BATCH_SIZE,
        )
        model_loaded = True
        vectors = np.asarray(model.embed_queries(lane_texts), dtype=np.float32)
        if not query_cache.write(identity, vectors):
            raise RuntimeError("query embeddings retained only in L1; stop")
    return vectors, identity, embedding_cache_hit, model_loaded


def embed_queries(args: argparse.Namespace) -> dict[str, Any]:
    _plans, lane_texts, _spans = _planned_lane_texts(args)
    _vectors, identity, cache_hit, model_loaded = _embed_query_lanes(
        lane_texts, device=args.device
    )
    return {
        "schema": SCHEMA,
        "status": "query_embeddings_ready",
        "partition": args.partition,
        "lane_count": len(lane_texts),
        "query_embedding_identity": identity.fingerprint(),
        "query_embedding_cache_hit": cache_hit,
        "query_embedding_model_loaded": model_loaded,
        "query_embedding_l2_published": True,
    }


def retrieve(args: argparse.Namespace) -> dict[str, Any]:
    plans, lane_texts, spans = _planned_lane_texts(args)
    vectors, identity, embedding_cache_hit, model_loaded = _embed_query_lanes(
        lane_texts, device=args.device
    )
    plans_path = args.run_dir / args.partition / "plans.json"
    inputs = load_shard_inputs(args.inputs)
    shards = tuple(
        (row.embedding_manifest_path, load_validated_passages(row.passage_path))
        for row in inputs
    )
    stats: dict[str, int | bool] = {}
    started = time.monotonic()
    rankings = rank_exact_manifests(
        vectors,
        shards,
        top_documents=TOP_DOCUMENTS,
        passages_per_document=PASSAGES_PER_DOCUMENT,
        device=args.search_device,
        query_batch_size=len(vectors),
        normalized=True,
        stats=stats,
    )
    retrieval_seconds = time.monotonic() - started
    items: list[dict[str, Any]] = []
    for plan_item, span in zip(plans["items"], spans, strict=True):
        lanes = rankings[span[0] : span[1]]
        baseline_documents = lanes[0]
        treatment_documents = fuse_document_rankings(
            lanes,
            rank_constant=RANK_CONSTANT,
            top_documents=TOP_DOCUMENTS,
            passages_per_document=PASSAGES_PER_DOCUMENT,
        )
        baseline_pool = _ordered_passages(baseline_documents)
        treatment_pool = _ordered_passages(treatment_documents)
        pools = equalize_candidate_pools(
            baseline_pool, treatment_pool, limit=RERANKER_INPUT_LIMIT
        )
        passage_values: dict[str, Passage] = {}
        passage_lanes: dict[str, list[int]] = {}
        for lane_index, lane in enumerate(lanes):
            for document in lane:
                for row in document.passages:
                    passage_values[row.passage.passage_id] = row.passage
                    passage_lanes.setdefault(row.passage.passage_id, []).append(
                        lane_index
                    )
        items.append(
            {
                "qid": plan_item["qid"],
                "query_sha256": plan_item["query_sha256"],
                "planned_search_count": len(lanes) - 1,
                "lanes": [
                    {
                        "lane_index": lane_index,
                        "query_sha256": _sha256_text(lane_texts[span[0] + lane_index]),
                        "documents": [_document_payload(row) for row in lane],
                    }
                    for lane_index, lane in enumerate(lanes)
                ],
                "passages": {
                    passage_id: _passage_payload(passage)
                    for passage_id, passage in passage_values.items()
                },
                "passage_lanes": passage_lanes,
                "baseline_candidates": [
                    row.passage.passage_id for row in pools.baseline
                ],
                "treatment_candidates": [
                    row.passage.passage_id for row in pools.treatment
                ],
                "candidate_pool_size": pools.size,
            }
        )
    result = {
        "schema": SCHEMA,
        "status": "retrieved",
        "partition": args.partition,
        "frozen_sha256": _sha256_file(args.run_dir / "frozen.json"),
        "plans_sha256": _sha256_file(plans_path),
        "query_count": len(items),
        "lane_count": len(vectors),
        "query_embedding_identity": identity.fingerprint(),
        "query_embedding_cache_hit": embedding_cache_hit,
        "query_embedding_model_loaded": model_loaded,
        "query_embedding_l2_published": True,
        "retrieval_seconds": retrieval_seconds,
        "retrieval_stats": stats,
        "candidate_pool_min": min(item["candidate_pool_size"] for item in items),
        "candidate_pool_max": max(item["candidate_pool_size"] for item in items),
        "items": items,
    }
    output = args.run_dir / args.partition / "retrieval.json"
    _atomic_json(output, result)
    return {key: value for key, value in result.items() if key != "items"}


def _passage_from_payload(value: Mapping[str, Any]) -> Passage:
    text = str(value["text"])
    passage = Passage(
        passage_id=str(value["passage_id"]),
        docid=str(value["docid"]),
        ordinal=int(value["ordinal"]),
        start_char=int(value["start_char"]),
        end_char=int(value["end_char"]),
        text=text,
        text_sha256=str(value["text_sha256"]),
    )
    if _sha256_text(text) != passage.text_sha256:
        raise ValueError("private passage text checksum mismatch")
    return passage


def _load_reranker(device: str) -> QwenReranker:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("torch and transformers are required for reranking") from exc
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA-compatible device is unavailable")
    spec = load_reranker_registry()["qwen3_0_6b"]
    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_id,
        revision=spec.tokenizer_revision,
        padding_side="left",
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        spec.model_id,
        revision=spec.revision,
        dtype=torch.float16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    return QwenReranker(
        spec.model_id,
        spec.revision,
        tokenizer_revision=spec.tokenizer_revision,
        tokenizer=tokenizer,
        model=model,
        max_input_tokens=RERANKER_MAX_TOKENS,
        batch_size=RERANKER_BATCH_SIZE,
        device=device,
    )


def rerank(args: argparse.Namespace) -> dict[str, Any]:
    retrieval_path = args.run_dir / args.partition / "retrieval.json"
    retrieval = _read_json(retrieval_path)
    if retrieval.get("status") != "retrieved":
        raise ValueError("retrieval artifact is invalid")
    output = args.run_dir / args.partition / "reranker.json"
    retrieval_sha = _sha256_file(retrieval_path)
    existing: dict[str, Any] | None = None
    if output.exists():
        candidate = _read_json(output)
        if (
            candidate.get("schema") == SCHEMA
            and candidate.get("retrieval_sha256") == retrieval_sha
        ):
            existing = candidate
            if candidate.get("status") == "reranked":
                return {
                    key: value for key, value in candidate.items() if key != "items"
                } | {"artifact_cache_hit": True}
    completed = list(existing.get("items", [])) if existing else []
    completed_qids = {str(row["qid"]) for row in completed}
    questions = _load_questions(args.queries)
    model = _load_reranker(args.device)
    model_started = time.monotonic()
    for item in retrieval["items"]:
        qid = str(item["qid"])
        if qid in completed_qids:
            continue
        passages = {
            passage_id: _passage_from_payload(value)
            for passage_id, value in item["passages"].items()
        }
        baseline_ids = tuple(str(value) for value in item["baseline_candidates"])
        treatment_ids = tuple(str(value) for value in item["treatment_candidates"])
        union_ids = tuple(dict.fromkeys((*baseline_ids, *treatment_ids)))
        scores = model.score_pairs(
            questions[qid], tuple(passages[value] for value in union_ids)
        )
        score_by_id = dict(
            zip(union_ids, (float(value) for value in scores), strict=True)
        )
        baseline = rank_passages(
            tuple(ScoredPassage(passages[value], 0.0) for value in baseline_ids),
            tuple(score_by_id[value] for value in baseline_ids),
        )
        treatment = rank_passages(
            tuple(ScoredPassage(passages[value], 0.0) for value in treatment_ids),
            tuple(score_by_id[value] for value in treatment_ids),
        )
        completed.append(
            {
                "qid": qid,
                "qid_sha256": _sha256_text(qid),
                "query_sha256": item["query_sha256"],
                "unique_scored_passages": len(union_ids),
                "baseline_pre": list(baseline_ids[:FINAL_DEPTH]),
                "treatment_pre": list(treatment_ids[:FINAL_DEPTH]),
                "baseline_post": [
                    row.passage.passage_id for row in baseline[:FINAL_DEPTH]
                ],
                "treatment_post": [
                    row.passage.passage_id for row in treatment[:FINAL_DEPTH]
                ],
                "scores": score_by_id,
                "stats": model.last_stats.as_dict(),
            }
        )
        checkpoint = {
            "schema": SCHEMA,
            "status": "partial",
            "partition": args.partition,
            "retrieval_sha256": retrieval_sha,
            "model_id": model.model_id,
            "model_revision": model.model_revision,
            "max_input_tokens": RERANKER_MAX_TOKENS,
            "over_limit_policy": "reject_before_any_inference_for_query",
            "dtype": "float16",
            "attention_implementation": "sdpa",
            "batch_size": RERANKER_BATCH_SIZE,
            "items": completed,
        }
        _atomic_json(output, checkpoint)
    result = {
        "schema": SCHEMA,
        "status": "reranked",
        "partition": args.partition,
        "retrieval_sha256": retrieval_sha,
        "model_id": model.model_id,
        "model_revision": model.model_revision,
        "tokenizer_revision": model.tokenizer_revision,
        "max_input_tokens": RERANKER_MAX_TOKENS,
        "over_limit_policy": "reject_before_any_inference_for_query",
        "dtype": "float16",
        "attention_implementation": "sdpa",
        "batch_size": RERANKER_BATCH_SIZE,
        "query_count": len(completed),
        "unique_scored_passages": sum(
            row["unique_scored_passages"] for row in completed
        ),
        "inference_seconds": time.monotonic() - model_started,
        "items": completed,
    }
    _atomic_json(output, result)
    return {key: value for key, value in result.items() if key != "items"}


def _judge_call(
    question: str,
    passage: str,
    *,
    seed: int,
    cache: LLMResponseCache,
    model: str = JUDGE_MODEL,
    expected_provider: str = "Google",
    endpoint_revision: str = PLANNER_ENDPOINT_REVISION,
    provider_options: Mapping[str, Any] | None = None,
    cache_schema: str = "mast-pointwise-passage-judge-v2",
    max_tokens: int | None = None,
    repair_max_tokens: int | None = None,
) -> tuple[JudgeRecord, bool, bool, int, float]:
    provider_calls = 0
    reported_cost = 0.0
    attempts: list[tuple[bool, dict[str, Any], LLMCacheIdentity]] = []
    for repair in (False, True):
        body = _judge_body(
            question,
            passage,
            seed=seed,
            repair=repair,
            model=model,
            provider_options=provider_options,
            max_tokens=repair_max_tokens if repair else max_tokens,
        )
        identity = LLMCacheIdentity(
            schema=cache_schema,
            provider="openrouter",
            base_url=OPENROUTER_URL,
            model=model,
            request=body,
        )
        attempts.append((repair, body, identity))
        cached = cache.read(identity, JudgeRecord)
        if cached is not None:
            return cached, True, repair, provider_calls, reported_cost

    for repair, body, identity in attempts:
        raw, latency = _openrouter(body)
        provider_calls += 1
        error = raw.get("error")
        if isinstance(error, dict):
            if (
                error.get("code") == 400
                and error.get("message")
                == "Gemini blocked the request: PROHIBITED_CONTENT"
            ):
                raise JudgeSafetyBlock(
                    provider_calls=provider_calls,
                    reported_cost=reported_cost,
                )
            raise RuntimeError(
                f"OpenRouter returned error envelope code {error.get('code', 'unknown')}"
            )
        usage = _usage(raw)
        reported_cost += float(usage["cost"])
        try:
            judgment = msgspec.json.decode(_response_content(raw), type=Judgment)
            if not 0 <= judgment.relevance <= 3 or not judgment.reason.strip():
                raise ValueError("judge response domain validation failed")
            record = JudgeRecord(
                model_requested=model,
                model_returned=str(raw.get("model", "")),
                provider=str(raw.get("provider", "")),
                endpoint_revision=endpoint_revision,
                latency_seconds=latency,
                usage=usage,
                judgment=judgment,
            )
            if record.provider != expected_provider or record.model_returned != model:
                raise ValueError("judge returned unexpected model or provider")
            if not cache.write(identity, record, JudgeRecord):
                raise RuntimeError("judge response retained only in L1; stop")
            return record, False, repair, provider_calls, reported_cost
        except (msgspec.DecodeError, msgspec.ValidationError, ValueError):
            if repair:
                raise RuntimeError("judge returned two invalid responses") from None
    raise AssertionError("unreachable")


def _judging_pairs(
    retrieval: Mapping[str, Any], reranker: Mapping[str, Any]
) -> list[tuple[str, str, str]]:
    retrieval_by_qid = {str(row["qid"]): row for row in retrieval["items"]}
    pairs: list[tuple[str, str, str]] = []
    for row in reranker["items"]:
        qid = str(row["qid"])
        passage_values = retrieval_by_qid[qid]["passages"]
        passage_ids = tuple(
            dict.fromkeys(
                (
                    *row["baseline_pre"],
                    *row["treatment_pre"],
                    *row["baseline_post"],
                    *row["treatment_post"],
                )
            )
        )
        pairs.extend(
            (qid, str(passage_id), str(passage_values[passage_id]["text"]))
            for passage_id in passage_ids
        )
    return pairs


def judge(args: argparse.Namespace) -> dict[str, Any]:
    retrieval_path = args.run_dir / args.partition / "retrieval.json"
    reranker_path = args.run_dir / args.partition / "reranker.json"
    retrieval = _read_json(retrieval_path)
    reranker = _read_json(reranker_path)
    if reranker.get("status") != "reranked":
        raise ValueError("reranker artifact is incomplete")
    if args.partition != "calibration":
        calibration = _read_json(args.run_dir / "calibration" / "labels.json")
        if calibration.get("agreement_gate") != "passed":
            raise RuntimeError("calibration judge agreement gate has not passed")
    questions = _load_questions(args.queries)
    pairs = _judging_pairs(retrieval, reranker)
    output_path = args.run_dir / args.partition / "labels.json"
    if output_path.exists():
        completed = _read_json(output_path)
        expected = {(qid, passage_id): passage for qid, passage_id, passage in pairs}
        rows = completed.get("items")
        valid = (
            completed.get("status") == "judged"
            and completed.get("retrieval_sha256") == _sha256_file(retrieval_path)
            and completed.get("reranker_sha256") == _sha256_file(reranker_path)
            and isinstance(rows, list)
            and len(rows) == len(expected)
            and completed.get("unique_pair_count") == len(expected)
        )
        if valid:
            seen: set[tuple[str, str]] = set()
            for row in rows:
                qid = str(row.get("qid", ""))
                passage_id = str(row.get("passage_id", ""))
                key = (qid, passage_id)
                passage = expected.get(key)
                if (
                    passage is None
                    or key in seen
                    or row.get("qid_sha256") != _sha256_text(qid)
                    or row.get("query_sha256") != _sha256_text(questions.get(qid, ""))
                    or row.get("passage_text_sha256") != _sha256_text(passage)
                    or not isinstance(row.get("relevance"), int)
                    or not 0 <= row["relevance"] <= 3
                    or not str(row.get("reason", "")).strip()
                ):
                    valid = False
                    break
                seen.add(key)
        if valid:
            summary = {key: value for key, value in completed.items() if key != "items"}
            summary.update(
                {
                    "artifact_cache_hit": True,
                    "new_provider_calls": 0,
                    "cache_hits": len(expected),
                    "new_reported_cost_usd": 0.0,
                }
            )
            return summary

    cache = LLMResponseCache(_store(), namespace=os.environ["MAST_CACHE_NAMESPACE"])
    pairs_by_qid: dict[str, list[tuple[str, str]]] = {}
    for qid, passage_id, passage in pairs:
        pairs_by_qid.setdefault(qid, []).append((passage_id, passage))
    labels: list[dict[str, Any]] = []
    new_calls = 0
    cache_hits = 0
    new_cost = 0.0
    fallback_qid_hashes: list[str] = []

    def label_row(
        qid: str,
        passage_id: str,
        passage: str,
        record: JudgeRecord,
        hit: bool,
        repaired: bool,
    ) -> dict[str, Any]:
        return {
            "qid": qid,
            "qid_sha256": _sha256_text(qid),
            "query_sha256": _sha256_text(questions[qid]),
            "passage_id": passage_id,
            "passage_text_sha256": _sha256_text(passage),
            "relevance": record.judgment.relevance,
            "reason": record.judgment.reason,
            "judge_model": record.model_requested,
            "judge_provider": record.provider,
            "cache_hit": hit,
            "repair_used": repaired,
        }

    for qid, question_pairs in pairs_by_qid.items():
        question_labels: list[dict[str, Any]] = []
        question_cache_hits = 0
        try:
            for passage_id, passage in question_pairs:
                record, hit, repaired, provider_calls, reported_cost = _judge_call(
                    questions[qid], passage, seed=42, cache=cache
                )
                new_calls += provider_calls
                new_cost += reported_cost
                question_cache_hits += int(hit)
                if new_cost > JUDGE_COST_CAP_USD:
                    raise RuntimeError("judge cost cap exceeded")
                question_labels.append(
                    label_row(qid, passage_id, passage, record, hit, repaired)
                )
        except JudgeSafetyBlock as exc:
            new_calls += exc.provider_calls
            new_cost += exc.reported_cost
            fallback_qid_hashes.append(_sha256_text(qid))
            question_labels = []
            question_cache_hits = 0
            fallback_provider = {
                "order": ["azure"],
                "allow_fallbacks": False,
                "require_parameters": False,
            }
            for passage_id, passage in question_pairs:
                record, hit, repaired, provider_calls, reported_cost = _judge_call(
                    questions[qid],
                    passage,
                    seed=42,
                    cache=cache,
                    model=FALLBACK_JUDGE_MODEL,
                    expected_provider="Azure",
                    endpoint_revision=FALLBACK_JUDGE_ENDPOINT_REVISION,
                    provider_options=fallback_provider,
                    cache_schema="mast-pointwise-passage-judge-fallback-v1",
                    max_tokens=400,
                    repair_max_tokens=1000,
                )
                new_calls += provider_calls
                new_cost += reported_cost
                question_cache_hits += int(hit)
                if new_cost > JUDGE_COST_CAP_USD:
                    raise RuntimeError(
                        "judge cost cap exceeded during safety fallback"
                    ) from None
                question_labels.append(
                    label_row(qid, passage_id, passage, record, hit, repaired)
                )
        labels.extend(question_labels)
        cache_hits += question_cache_hits
    agreement_payload: dict[str, Any] | None = None
    agreement_gate = "not_applicable"
    if args.partition == "calibration":
        generator = random.Random(BOOTSTRAP_SEED)
        selected_indexes = sorted(
            generator.sample(range(len(pairs)), min(AGREEMENT_SAMPLE_SIZE, len(pairs)))
        )
        secondary: list[int] = []
        primary: list[int] = []
        for index in selected_indexes:
            qid, _passage_id, passage = pairs[index]
            record, hit, repaired, provider_calls, reported_cost = _judge_call(
                questions[qid], passage, seed=43, cache=cache
            )
            new_calls += provider_calls
            new_cost += reported_cost
            if hit:
                cache_hits += 1
            if new_cost > JUDGE_COST_CAP_USD:
                raise RuntimeError("judge cost cap exceeded during agreement sample")
            primary.append(int(labels[index]["relevance"]))
            secondary.append(record.judgment.relevance)
        agreement = judge_agreement(primary, secondary)
        agreement_payload = {
            "count": agreement.count,
            "binary_agreement": agreement.binary_agreement,
            "quadratic_weighted_kappa": agreement.quadratic_weighted_kappa,
            "binary_minimum": AGREEMENT_BINARY_MINIMUM,
            "kappa_minimum": AGREEMENT_KAPPA_MINIMUM,
        }
        agreement_gate = (
            "passed"
            if agreement.binary_agreement >= AGREEMENT_BINARY_MINIMUM
            and agreement.quadratic_weighted_kappa >= AGREEMENT_KAPPA_MINIMUM
            else "failed"
        )
    result = {
        "schema": SCHEMA,
        "status": "judged",
        "partition": args.partition,
        "retrieval_sha256": _sha256_file(retrieval_path),
        "reranker_sha256": _sha256_file(reranker_path),
        "unique_pair_count": len(labels),
        "new_provider_calls": new_calls,
        "cache_hits": cache_hits,
        "new_reported_cost_usd": new_cost,
        "artifact_cache_hit": False,
        "fallback_question_count": len(fallback_qid_hashes),
        "fallback_qid_hashes": fallback_qid_hashes,
        "fallback_model": (
            FALLBACK_JUDGE_MODEL if fallback_qid_hashes else None
        ),
        "agreement": agreement_payload,
        "agreement_gate": agreement_gate,
        "items": labels,
    }
    _atomic_json(args.run_dir / args.partition / "labels.json", result)
    return {key: value for key, value in result.items() if key != "items"}


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _arm_metrics(
    passage_ids: Sequence[str],
    labels: Mapping[str, int],
    pooled_grades: Sequence[int],
) -> dict[str, float]:
    grades = tuple(labels[value] for value in passage_ids)
    return {
        "precision_at_10": precision_at_k(grades, cutoff=10),
        "precision_at_20": precision_at_k(grades, cutoff=20),
        "mean_grade_at_10": _mean(grades[:10]),
        "mean_grade_at_20": _mean(grades[:20]),
        "ndcg_at_10": ndcg_at_k(grades, ideal_grades=pooled_grades, cutoff=10),
        "ndcg_at_20": ndcg_at_k(grades, ideal_grades=pooled_grades, cutoff=20),
    }


def _summarize_rows(partition: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("analysis requires at least one query row")
    deltas = tuple(float(row["primary_delta"]) for row in rows)
    interval = paired_bootstrap_interval(
        deltas,
        samples=BOOTSTRAP_SAMPLES,
        seed=BOOTSTRAP_SEED,
        confidence=0.95,
    )
    regression_rate = sum(value < 0 for value in deltas) / len(deltas)
    if (
        interval.mean >= SMALLEST_WORTHWHILE_EFFECT
        and interval.low >= -0.02
        and regression_rate <= MAXIMUM_REGRESSION_RATE
    ):
        decision = "retain"
    elif interval.mean <= 0 or regression_rate > 0.50:
        decision = "reject"
    else:
        decision = "expand"
    arm_names = (
        "baseline_pre",
        "treatment_pre",
        "baseline_post",
        "treatment_post",
    )
    metric_names = (
        "precision_at_10",
        "precision_at_20",
        "mean_grade_at_10",
        "mean_grade_at_20",
        "ndcg_at_10",
        "ndcg_at_20",
    )
    aggregates = {
        arm: {
            metric: _mean([float(row["metrics"][arm][metric]) for row in rows])
            for metric in metric_names
        }
        for arm in arm_names
    }
    return {
        "schema": SCHEMA,
        "status": "analyzed",
        "partition": partition,
        "query_count": len(rows),
        "primary": {
            "metric": "paired_delta_precision_at_10_relevance_gte_2_post_rerank",
            "mean_delta": interval.mean,
            "ci_95_low": interval.low,
            "ci_95_high": interval.high,
            "bootstrap_samples": interval.samples,
            "wins": sum(value > 0 for value in deltas),
            "ties": sum(value == 0 for value in deltas),
            "regressions": sum(value < 0 for value in deltas),
            "regression_rate": regression_rate,
        },
        "aggregates": aggregates,
        "useful_treatment_only_count": sum(
            row["useful_treatment_only_count"] for row in rows
        ),
        "useful_baseline_displaced_count": sum(
            row["useful_baseline_displaced_count"] for row in rows
        ),
        "planned_only_top20_count": sum(
            row["planned_only_top20_count"] for row in rows
        ),
        "planned_lane_any_top20_count": sum(
            row["planned_lane_any_top20_count"] for row in rows
        ),
        "decision": decision,
        "expansion_query_count": EXPANSION_QUERY_COUNT if decision == "expand" else 0,
        "items": rows,
    }


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    retrieval = _read_json(args.run_dir / args.partition / "retrieval.json")
    reranker = _read_json(args.run_dir / args.partition / "reranker.json")
    judged = _read_json(args.run_dir / args.partition / "labels.json")
    if judged.get("status") != "judged":
        raise ValueError("judge artifact is incomplete")
    retrieval_by_qid = {str(row["qid"]): row for row in retrieval["items"]}
    labels_by_qid: dict[str, dict[str, int]] = {}
    for row in judged["items"]:
        labels_by_qid.setdefault(str(row["qid"]), {})[str(row["passage_id"])] = int(
            row["relevance"]
        )
    rows: list[dict[str, Any]] = []
    for row in reranker["items"]:
        qid = str(row["qid"])
        labels = labels_by_qid[qid]
        pooled = tuple(labels.values())
        metrics = {
            name: _arm_metrics(row[name], labels, pooled)
            for name in (
                "baseline_pre",
                "treatment_pre",
                "baseline_post",
                "treatment_post",
            )
        }
        delta = (
            metrics["treatment_post"]["precision_at_10"]
            - metrics["baseline_post"]["precision_at_10"]
        )
        baseline_ids = set(row["baseline_post"])
        treatment_ids = set(row["treatment_post"])
        retrieval_item = retrieval_by_qid[qid]
        planned_only = {
            passage_id
            for passage_id, lanes in retrieval_item["passage_lanes"].items()
            if 0 not in lanes and any(index > 0 for index in lanes)
        }
        planned_any = {
            passage_id
            for passage_id, lanes in retrieval_item["passage_lanes"].items()
            if any(index > 0 for index in lanes)
        }
        rows.append(
            {
                "qid_sha256": row["qid_sha256"],
                "query_sha256": row["query_sha256"],
                "planned_search_count": retrieval_item["planned_search_count"],
                "candidate_pool_size": retrieval_item["candidate_pool_size"],
                "metrics": metrics,
                "primary_delta": delta,
                "useful_treatment_only_count": sum(
                    labels[value] >= 2 for value in treatment_ids - baseline_ids
                ),
                "useful_baseline_displaced_count": sum(
                    labels[value] >= 2 for value in baseline_ids - treatment_ids
                ),
                "planned_only_top20_count": len(treatment_ids & planned_only),
                "planned_lane_any_top20_count": len(treatment_ids & planned_any),
            }
        )
    result = _summarize_rows(args.partition, rows)
    _atomic_json(args.run_dir / args.partition / "summary.json", result)
    return {key: value for key, value in result.items() if key != "items"}


def combine(args: argparse.Namespace) -> dict[str, Any]:
    partitions = ("heldout", "expansion")
    rows: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}
    seen: set[str] = set()
    for partition in partitions:
        path = args.run_dir / partition / "summary.json"
        payload = _read_json(path)
        if (
            payload.get("status") != "analyzed"
            or payload.get("partition") != partition
            or not isinstance(payload.get("items"), list)
        ):
            raise ValueError(f"{partition} summary artifact is invalid")
        for row in payload["items"]:
            qid_hash = str(row.get("qid_sha256", ""))
            if len(qid_hash) != 64 or qid_hash in seen:
                raise ValueError("combined summaries contain invalid or duplicate qids")
            seen.add(qid_hash)
            rows.append(row)
        source_hashes[partition] = _sha256_file(path)
    result = _summarize_rows("combined", rows)
    result["source_partitions"] = list(partitions)
    result["source_summary_sha256"] = source_hashes
    if result["decision"] == "expand":
        result["decision"] = "inconclusive_after_expansion"
        result["expansion_query_count"] = 0
    _atomic_json(args.run_dir / "combined" / "summary.json", result)
    return {key: value for key, value in result.items() if key != "items"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=(
            "freeze",
            "preflight",
            "plan",
            "embed-queries",
            "retrieve",
            "rerank",
            "judge",
            "analyze",
            "combine",
        ),
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--audit-labels", type=Path)
    parser.add_argument("--planner-development", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument(
        "--partition", choices=("calibration", "heldout", "expansion")
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--search-device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.command == "freeze":
        if None in (args.queries, args.audit_labels, args.planner_development):
            parser.error(
                "freeze requires queries, audit labels, and planner development"
            )
        result = freeze(args)
    elif args.command == "preflight":
        if args.queries is None:
            parser.error("preflight requires queries")
        result = preflight(args)
    elif args.command == "combine":
        result = combine(args)
    else:
        if args.partition is None or args.queries is None:
            parser.error(f"{args.command} requires partition and queries")
        if args.command == "plan":
            result = plan(args)
        elif args.command == "embed-queries":
            result = embed_queries(args)
        elif args.command == "retrieve":
            if args.inputs is None:
                parser.error("retrieve requires inputs")
            result = retrieve(args)
        elif args.command == "rerank":
            result = rerank(args)
        elif args.command == "judge":
            result = judge(args)
        else:
            result = analyze(args)
    print(_canonical_json(result))


if __name__ == "__main__":
    main()
