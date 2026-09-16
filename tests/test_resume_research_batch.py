from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SCRIPT = Path(__file__).parents[1] / "scripts" / "resume_research_batch.py"
_SPEC = importlib.util.spec_from_file_location("resume_research_batch", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
run_with_checkpoint_retries = _MODULE.run_with_checkpoint_retries


def _write_flaky_command(path: Path) -> None:
    path.write_text(
        """
from pathlib import Path
import sys

state = Path(sys.argv[1])
run_dir = Path(sys.argv[2])
attempt = int(state.read_text()) + 1 if state.exists() else 1
state.write_text(str(attempt))
if attempt == 1:
    (run_dir / "cases").mkdir(parents=True, exist_ok=True)
    (run_dir / "cases" / "en-1.json").write_text("{}")
    raise SystemExit(7)
raise SystemExit(0)
""".lstrip(),
        encoding="utf-8",
    )


def test_retries_after_checkpoint_progress_and_then_succeeds(tmp_path: Path) -> None:
    command = tmp_path / "flaky.py"
    state = tmp_path / "attempts.txt"
    run_dir = tmp_path / "run"
    _write_flaky_command(command)

    result = run_with_checkpoint_retries(
        (sys.executable, str(command), str(state), str(run_dir)),
        run_dir=run_dir,
        max_attempts=4,
        max_stagnant_attempts=2,
    )

    assert result == 0
    assert state.read_text(encoding="utf-8") == "2"
    assert (run_dir / "cases" / "en-1.json").is_file()


def test_stops_after_bounded_failures_without_checkpoint_progress(
    tmp_path: Path,
) -> None:
    command = tmp_path / "always_fails.py"
    state = tmp_path / "attempts.txt"
    run_dir = tmp_path / "run"
    command.write_text(
        """
from pathlib import Path
import sys

state = Path(sys.argv[1])
attempt = int(state.read_text()) + 1 if state.exists() else 1
state.write_text(str(attempt))
raise SystemExit(9)
""".lstrip(),
        encoding="utf-8",
    )

    result = run_with_checkpoint_retries(
        (sys.executable, str(command), str(state)),
        run_dir=run_dir,
        max_attempts=8,
        max_stagnant_attempts=2,
    )

    assert result == 9
    assert state.read_text(encoding="utf-8") == "2"
