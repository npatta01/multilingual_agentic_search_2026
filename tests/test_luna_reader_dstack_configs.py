from pathlib import Path

import yaml


def test_partial_recovery_jobs_do_not_request_complete_language_validation() -> None:
    config_dir = Path("configs/dstack")
    partial_paths = sorted(
        config_dir.glob("luna-reader-baseline-*-remainder-v1.dstack.yml")
    )
    partial_paths += sorted(
        config_dir.glob("luna-reader-baseline-*-tail-*-v1.dstack.yml")
    )
    partial_paths.append(
        config_dir / "luna-reader-baseline-group-3-final-v1.dstack.yml"
    )

    assert len(partial_paths) == 14
    for path in partial_paths:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert config["env"]["MAST_VALIDATE_COMPLETE"] == "false", path
