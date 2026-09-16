from pathlib import Path

import yaml


def test_partial_recovery_jobs_do_not_request_complete_language_validation() -> None:
    config_dir = Path(
        "configs/archive/mast-luna-reader-baseline-v1/dstack"
    )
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


def test_only_reusable_luna_baseline_configs_remain_active() -> None:
    research = sorted(
        path.name for path in Path("configs/research").glob("luna-baseline-*")
    )
    dstack = sorted(
        path.name
        for path in Path("configs/dstack").glob("luna-reader-baseline-*")
    )

    assert research == ["luna-baseline-canary.toml", "luna-baseline-full.toml"]
    assert dstack == ["luna-reader-baseline-canary-v1.dstack.yml"]


def test_archived_luna_baseline_dstack_mount_sources_still_resolve() -> None:
    config_dir = Path("configs/archive/mast-luna-reader-baseline-v1/dstack")
    paths = sorted(config_dir.glob("*.dstack.yml"))

    assert len(paths) == 24
    for path in paths:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        for mount in config["files"]:
            source = mount.split(":", 1)[0]
            assert (path.parent / source).resolve().exists(), (path, source)
