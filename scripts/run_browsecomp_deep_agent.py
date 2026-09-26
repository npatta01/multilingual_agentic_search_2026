#!/usr/bin/env python3
"""Run the canonical Deep Agents BrowseComp pipeline over JSONL cases."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from mast_retrieval.deep_research.config import (
    DeepResearchConfig,
    load_deep_research_config,
    load_prompt,
)
from mast_retrieval.deep_research.provider import (
    StructuredReaderProvider,
    build_openrouter_model,
)
from mast_retrieval.deep_research.reader import IsolatedDocumentReader
from mast_retrieval.deep_research.runner import BenchmarkCase, Runtime, run_case
from mast_retrieval.deep_research.submission import export_mast_submission_files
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


def _git_revision() -> str | None:
    configured = os.environ.get("MAST_GIT_REVISION")
    if configured:
        return configured
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    revision = result.stdout.strip()
    return revision or None


def _cases(path: Path) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        if not isinstance(raw, dict):
            raise ValueError(f"line {line_number} is not an object")
        case_id = raw.get("case_id", raw.get("id", raw.get("qid")))
        question = raw.get("question", raw.get("query"))
        if not isinstance(case_id, str) or not isinstance(question, str):
            raise ValueError(
                f"line {line_number} needs string case_id/id/qid and question/query"
            )
        cases.append(BenchmarkCase(case_id, question))
    if not cases:
        raise ValueError("input has no cases")
    return cases


def _runtime_for_case(
    *,
    case: BenchmarkCase,
    config: DeepResearchConfig,
    openrouter_key: str,
    retrieval_key: str | None,
    artifact_directory: Path,
    git_revision: str | None,
) -> tuple[Runtime, Callable[[], None]]:
    lead_prompt = load_prompt(config.prompts.lead)
    researcher_prompt = load_prompt(config.prompts.researcher)
    reader_select_prompt = load_prompt(config.prompts.reader_select)
    reader_write_prompt = load_prompt(config.prompts.reader_write)
    finalizer_prompt = load_prompt(config.prompts.finalizer)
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
                    endpoint_base=config.runtime.retrieval_base_url,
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
                model_settings={
                    "reasoning": reader_role.reasoning,
                    "max_output_tokens": reader_role.max_output_tokens,
                },
            )
            reader = IsolatedDocumentReader(
                adapter,
                provider,
                config.reader,
                select_prompt=reader_select_prompt,
                write_prompt=reader_write_prompt,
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
            lead_prompt=lead_prompt,
            researcher_prompt=researcher_prompt,
            finalizer_prompt=finalizer_prompt,
            toolset_factory=toolset_factory,
            artifact_directory=artifact_directory,
            git_revision=git_revision,
            reader_select_prompt=reader_select_prompt,
            reader_write_prompt=reader_write_prompt,
        ),
        close,
    )


async def _run(args: argparse.Namespace) -> int:
    config = load_deep_research_config(args.config)
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not openrouter_key:
        raise ValueError("OPENROUTER_API_KEY is required")
    retrieval_url = args.retrieval_url or os.environ.get(
        "MAST_RETRIEVAL_ENDPOINT_BASE", config.runtime.retrieval_base_url
    )
    config = config.model_copy(
        update={
            "runtime": config.runtime.model_copy(
                update={"retrieval_base_url": retrieval_url}
            )
        }
    )
    retrieval_key = os.environ.get("MAST_RETRIEVAL_API_KEY") or os.environ.get(
        "RUNPOD_API_KEY"
    )
    if args.output is not None and args.output.exists():
        raise FileExistsError(
            f"refusing to mix runs in existing output file: {args.output}"
        )
    git_revision = _git_revision()
    rows: list[dict[str, object]] = []
    for case in _cases(args.input):
        runtime, close = _runtime_for_case(
            case=case,
            config=config,
            openrouter_key=openrouter_key,
            retrieval_key=retrieval_key,
            artifact_directory=args.artifact_directory,
            git_revision=git_revision,
        )
        try:
            result = await run_case(case, runtime)
            row = {
                "case_id": case.case_id,
                "answer": result.answer.model_dump(),
                "finalizer_fallback_used": result.finalizer_fallback_used,
                "terminal_reason": result.terminal_reason,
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
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.submission_directory is not None:
        counts = export_mast_submission_files(
            rows=rows,
            output_directory=args.submission_directory,
            retriever=config.submission.retriever,
            llm=config.models.finalizer.model,
        )
        print(
            json.dumps(
                {
                    "submission_directory": str(args.submission_directory),
                    "counts": counts,
                },
                ensure_ascii=False,
            ),
            flush=True,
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
    parser.add_argument(
        "--submission-directory",
        type=Path,
        help="Write organizer-format <language>.jsonl files after all cases succeed",
    )
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
