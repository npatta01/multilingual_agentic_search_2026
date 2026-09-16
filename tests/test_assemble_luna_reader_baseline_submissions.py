from __future__ import annotations

import importlib.util
import json
import tarfile
from pathlib import Path
from types import ModuleType


def _load_script() -> ModuleType:
    path = Path("scripts/assemble_luna_reader_baseline_submissions.py")
    spec = importlib.util.spec_from_file_location("assemble_baseline", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(language: str, index: int) -> dict[str, object]:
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


def test_assemble_writes_complete_deterministic_track_archives(tmp_path: Path) -> None:
    module = _load_script()
    groups = (
        ("ar", "bn", "cy"),
        ("de", "en", "es"),
        ("fi", "fr", "gu"),
        ("hi", "kn", "ml"),
        ("or", "pa", "ru"),
        ("sw", "ta", "te"),
        ("th", "ur", "zh"),
    )
    run_dirs = []
    for group_index, languages in enumerate(groups):
        run_dir = tmp_path / f"run-{group_index}"
        submission_dir = run_dir / "submission-files"
        submission_dir.mkdir(parents=True)
        for language in languages:
            (submission_dir / f"{language}.jsonl").write_text(
                "".join(
                    json.dumps(_row(language, index), sort_keys=True) + "\n"
                    for index in range(50)
                ),
                encoding="utf-8",
            )
        run_dirs.append(run_dir)

    first = module.assemble(run_dirs, tmp_path / "output")
    second = module.assemble(run_dirs, tmp_path / "output")

    assert first == second
    assert first["tracks"]["multilingual"]["row_count"] == 750
    assert first["tracks"]["indic"]["row_count"] == 450
    for track, expected in (("multilingual", 15), ("indic", 9)):
        path = tmp_path / "output" / f"mast-luna-reader-baseline-{track}-v1.tar.gz"
        with tarfile.open(path, "r:gz") as archive:
            assert len(archive.getnames()) == expected

    versioned = module.assemble(
        run_dirs, tmp_path / "output-v2", artifact_version="v2"
    )
    assert versioned["artifact_version"] == "v2"
    assert (
        tmp_path
        / "output-v2"
        / "mast-luna-reader-baseline-multilingual-v2.tar.gz"
    ).is_file()
