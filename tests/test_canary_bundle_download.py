"""Exercise the wrapper's actual download block without a GPU or network."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "mode", ["complete", "noop", "partial", "failed", "wrong_index"]
)
def test_manifest_declared_downloads_fail_closed(tmp_path, monkeypatch, mode):
    digest = "a" * 64
    manifest = dict(
        schema="mast-retrieval-bundle-v1",
        bundle_id="mast-full-index-" + "a" * 20,
        index_inputs_sha256=digest,
        corpus_id="fixture",
        corpus_revision="a" * 40,
        embedding_model_id="fixture/model",
        embedding_model_revision="a" * 40,
        tokenizer_revision="a" * 40,
        embedding_config_sha256=digest,
        code_revision="a" * 40,
        shards=[
            dict(
                shard="0000",
                archive="shard-0000.tar",
                size=4,
                sha256=digest,
                source_sha256=digest,
                passage_manifest_sha256=digest,
                embedding_manifest_sha256=digest,
                cache_identity_sha256=digest,
                members=[dict(path="shard-0000/data", size=4, sha256=digest)],
            )
        ],
    )
    (tmp_path / "bundle-manifest.json").write_text(json.dumps(manifest))
    calls = []

    def copy(argv, *, check):
        assert check is True
        assert argv[:3] == ["hf", "buckets", "cp"]
        assert argv[3] == "hf://buckets/fixture/bundle/shard-0000.tar"
        calls.append(argv)
        if mode == "failed":
            raise subprocess.CalledProcessError(1, argv)
        if mode != "noop":
            Path(argv[4]).write_bytes(b"ab" if mode == "partial" else b"abcd")

    monkeypatch.setattr(subprocess, "run", copy)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download",
            "hf://buckets/fixture/bundle",
            str(tmp_path),
            "b" * 64 if mode == "wrong_index" else digest,
        ],
    )
    script = Path("scripts/run_multilingual_team_canary_dstack.sh").read_text()
    block = script.split("<<'BUNDLE_DOWNLOAD_PY'\n", 1)[1].split(
        "\nBUNDLE_DOWNLOAD_PY", 1
    )[0]
    if mode == "complete":
        exec(compile(block, "wrapper-download", "exec"), {})
        assert len(calls) == 1
    else:
        with pytest.raises(
            (ValueError, FileNotFoundError, subprocess.CalledProcessError)
        ):
            exec(compile(block, "wrapper-download", "exec"), {})
        if mode == "wrong_index":
            assert calls == []
