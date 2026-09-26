from __future__ import annotations

import importlib.util
import json
from pathlib import Path


_SCRIPT = Path(__file__).parents[2] / "scripts/run_browsecomp_deep_agent.py"
_SPEC = importlib.util.spec_from_file_location("run_browsecomp_deep_agent", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def test_cases_accepts_organizer_qid_query_schema(tmp_path: Path) -> None:
    source = tmp_path / "queries.jsonl"
    source.write_text(
        json.dumps({"qid": "cy-553", "query": "Beth yw'r ateb?"}) + "\n",
        encoding="utf-8",
    )

    cases = _MODULE._cases(source)

    assert [(case.case_id, case.question) for case in cases] == [
        ("cy-553", "Beth yw'r ateb?")
    ]
