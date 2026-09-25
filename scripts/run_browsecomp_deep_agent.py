#!/usr/bin/env python3
"""Run the canonical Deep Agents BrowseComp pipeline over JSONL cases."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from langchain_core.globals import set_llm_cache

from mast_retrieval.deep_research.config import (
    DeepResearchConfig,
    load_deep_research_config,
    load_prompt,
)
from mast_retrieval.deep_research.langchain_cache import (
    ArtifactLangChainCache,
    LocalCacheStore,
)
from mast_retrieval.deep_research.provider import (
    StructuredReaderProvider,
    build_openrouter_model,
)
from mast_retrieval.deep_research.reader import IsolatedDocumentReader
from mast_retrieval.deep_research.runner import BenchmarkCase, Runtime, run_case
from mast_retrieval.deep_research.tools import (
    BudgetState,
    CaseSearchState,
    ResearchToolset,
)
from mast_retrieval.deep_research.trace import TrajectoryRecorder
from mast_retrieval.integrations.browsecomp_plus import (
    BrowseCompConfig,
    BrowseCompRetrievalAdapter,
    SearchTrace,
)


def _cases(path: Path) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        if not isinstance(raw, dict):
            raise ValueError(f"line {line_number} is not an object")
        case_id = raw.get("case_id", raw.get("id"))
        question = raw.get("question")
        if not isinstance(case_id, str) or not isinstance(question, str):
            raise ValueError(f"line {line_number} needs string case_id/id and question")
        cases.append(BenchmarkCase(case_id, question))
    if not cases:
        raise ValueError("input has no cases")
    return cases


def _runtime_for_case(
    *,
    case: BenchmarkCase,
    config: DeepResearchConfig,
    openrouter_key: str,
    retrieval_url: str,
    retrieval_key: str | None,
    artifact_directory: Path,
) -> tuple[Runtime, Callable[[], None]]:
    lead_model = build_openrouter_model(
        config.models.lead, config.runtime, api_key=openrouter_key
    )
    researcher_model = build_openrouter_model(
        config.models.researcher, config.runtime, api_key=openrouter_key
    )
    finalizer_model = build_openrouter_model(
        config.models.finalizer, config.runtime, api_key=openrouter_key
    )
    reader_role = config.models.reader or config.models.researcher
    reader_model = build_openrouter_model(
        reader_role, config.runtime, api_key=openrouter_key
    )
    global_budget = BudgetState(
        max_searches=config.global_budget.max_searches,
        max_document_reads=config.global_budget.max_document_reads,
    )
    case_search_state = CaseSearchState(case.question)
    resources: dict[str, object] = {}

    def toolset_factory(recorder: TrajectoryRecorder) -> ResearchToolset:
        adapter = resources.get("adapter")
        reader = resources.get("reader")
        if not isinstance(adapter, BrowseCompRetrievalAdapter):

            def trace_search(event: SearchTrace) -> None:
                recorder.record(
                    "retrieval_search",
                    role="search",
                    details=asdict(event),
                )

            adapter = BrowseCompRetrievalAdapter(
                BrowseCompConfig(
                    endpoint_base=retrieval_url,
                    api_key=retrieval_key,
                    result_documents=config.runtime.result_documents,
                    timeout_seconds=config.runtime.retrieval_timeout_seconds,
                ),
                trace_sink=trace_search,
            )
            provider = StructuredReaderProvider(
                reader_model,
                callbacks=[recorder],
                model_identity=reader_role.model,
            )
            reader = IsolatedDocumentReader(
                adapter,
                provider,
                config.reader,
                select_prompt=load_prompt(config.prompts.reader_select),
                write_prompt=load_prompt(config.prompts.reader_write),
            )
            resources["adapter"] = adapter
            resources["reader"] = reader
        assert reader is not None
        return ResearchToolset(
            adapter,
            reader,
            original_question=case.question,
            researcher_budget=config.researcher,
            global_budget=global_budget,
            case_search_state=case_search_state,
            event_sink=lambda kind, details: recorder.record(
                kind,
                role="focused-researcher",
                details=details,
            ),
        )

    def close() -> None:
        adapter = resources.get("adapter")
        if isinstance(adapter, BrowseCompRetrievalAdapter):
            adapter.close()

    return (
        Runtime(
            config=config,
            lead_model=lead_model,
            researcher_model=researcher_model,
            finalizer_model=finalizer_model,
            lead_prompt=load_prompt(config.prompts.lead),
            researcher_prompt=load_prompt(config.prompts.researcher),
            finalizer_prompt=load_prompt(config.prompts.finalizer),
            toolset_factory=toolset_factory,
            artifact_directory=artifact_directory,
        ),
        close,
    )


async def _run(args: argparse.Namespace) -> int:
    config = load_deep_research_config(args.config)
    local_cache_root = Path(
        os.environ.get(
            "MAST_ARTIFACT_CACHE_DIR",
            str(Path.home() / ".cache" / "mast-retrieval" / "artifacts"),
        )
    )
    set_llm_cache(
        ArtifactLangChainCache(
            LocalCacheStore(local_cache_root / "deep-agent-llm"),
            namespace=os.environ.get("MAST_CACHE_NAMESPACE", "mast-2026-v1"),
        )
    )
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not openrouter_key:
        raise ValueError("OPENROUTER_API_KEY is required")
    retrieval_url = args.retrieval_url or os.environ.get(
        "MAST_RETRIEVAL_BASE_URL", config.runtime.retrieval_base_url
    )
    retrieval_key = os.environ.get("MAST_RETRIEVAL_API_KEY") or os.environ.get(
        "RUNPOD_API_KEY"
    )
    output_rows: list[dict[str, Any]] = []
    for case in _cases(args.input):
        runtime, close = _runtime_for_case(
            case=case,
            config=config,
            openrouter_key=openrouter_key,
            retrieval_url=retrieval_url,
            retrieval_key=retrieval_key,
            artifact_directory=args.artifact_directory,
        )
        try:
            result = await run_case(case, runtime)
            row = {
                "case_id": case.case_id,
                "answer": result.answer.model_dump(),
                "finalizer_fallback_used": result.finalizer_fallback_used,
                "trace_path": str(result.trace_path) if result.trace_path else None,
            }
        except Exception as exc:
            row = {
                "case_id": case.case_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        finally:
            close()
        output_rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output_rows),
            encoding="utf-8",
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="Private JSONL cases")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/browsecomp-deep-agent.yaml"),
    )
    parser.add_argument("--retrieval-url")
    parser.add_argument(
        "--artifact-directory",
        type=Path,
        default=Path("artifacts/private/deep-research"),
    )
    parser.add_argument("--output", type=Path)
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
