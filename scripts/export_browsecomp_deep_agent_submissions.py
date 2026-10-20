#!/usr/bin/env python3
"""Export completed private deep-research runs to organizer JSONL files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mast_retrieval.deep_research.config import load_deep_research_config
from mast_retrieval.deep_research.submission import export_mast_submission_files


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("answers", type=Path, help="Internal answers JSONL")
    parser.add_argument("output_directory", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/browsecomp-deep-agent.yaml"),
    )
    args = parser.parse_args()
    config = load_deep_research_config(args.config)
    rows = [
        json.loads(line)
        for line in args.answers.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    counts = export_mast_submission_files(
        rows=rows,
        output_directory=args.output_directory,
        retriever=config.submission.retriever,
        llm=config.models.finalizer.model,
    )
    print(
        json.dumps(
            {"output_directory": str(args.output_directory), "counts": counts}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
