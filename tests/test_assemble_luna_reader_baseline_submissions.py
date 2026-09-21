from __future__ import annotations

import importlib.util
import json
import tarfile
from pathlib import Path
from types import ModuleType

import pytest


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


def _indic_run(tmp_path: Path, *, omit: str | None = None) -> Path:
    run_dir = tmp_path / "indic-run"
    submission_dir = run_dir / "submission-files"
    submission_dir.mkdir(parents=True)
    for language in ("bn", "gu", "hi", "kn", "ml", "or", "pa", "ta", "te"):
        if language == omit:
            continue
        (submission_dir / f"{language}.jsonl").write_text(
            "".join(
                json.dumps(_row(language, index), sort_keys=True) + "\n"
                for index in range(50)
            ),
            encoding="utf-8",
        )
    return run_dir


def test_indic_mode_writes_deterministic_nine_language_archive(tmp_path: Path) -> None:
    module = _load_script()
    run_dir = _indic_run(tmp_path)

    first = module.assemble([run_dir], tmp_path / "out", track="indic")
    second = module.assemble([run_dir], tmp_path / "out", track="indic")

    assert first == second
    assert first["tracks"]["indic"]["row_count"] == 450
    archive_path = tmp_path / "out" / "mast-luna-reader-indic-embedding-v1.tar.gz"
    with tarfile.open(archive_path, "r:gz") as archive:
        assert archive.getnames() == [
            f"{language}.jsonl"
            for language in ("bn", "gu", "hi", "kn", "ml", "or", "pa", "ta", "te")
        ]


def test_indic_mode_rejects_missing_or_non_indic_languages(tmp_path: Path) -> None:
    module = _load_script()
    missing = _indic_run(tmp_path / "missing", omit="te")
    with pytest.raises(ValueError, match="exactly the nine Indic languages"):
        module.assemble([missing], tmp_path / "missing-out", track="indic")

    extra = _indic_run(tmp_path / "extra")
    submission_dir = extra / "submission-files"
    (submission_dir / "de.jsonl").write_text(
        "".join(
            json.dumps(_row("de", index), sort_keys=True) + "\n"
            for index in range(50)
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exactly the nine Indic languages"):
        module.assemble([extra], tmp_path / "extra-out", track="indic")


def test_indic_mode_rejects_duplicate_language_and_wrong_row_count(
    tmp_path: Path,
) -> None:
    module = _load_script()
    first = _indic_run(tmp_path / "duplicate-a")
    second = tmp_path / "duplicate-b"
    (second / "submission-files").mkdir(parents=True)
    source = first / "submission-files" / "bn.jsonl"
    (second / "submission-files" / "bn.jsonl").write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="duplicate language"):
        module.assemble([first, second], tmp_path / "duplicate-out", track="indic")

    short = _indic_run(tmp_path / "short")
    path = short / "submission-files" / "bn.jsonl"
    path.write_text("".join(path.read_text(encoding="utf-8").splitlines(True)[:49]))
    with pytest.raises(ValueError, match="exactly 50 records"):
        module.assemble([short], tmp_path / "short-out", track="indic")
