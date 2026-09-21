from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from typer.testing import CliRunner

import mast_retrieval.cli as cli_module
from mast_retrieval.bm25_artifact import (
    BM25ArtifactManifest,
    BM25ArtifactMember,
)
from mast_retrieval.cli import app
from mast_retrieval.research.bundle import (
    BundleMember,
    BundleShard,
    RetrievalBundleManifest,
)
from mast_retrieval.research.contracts import (
    ResearchPreflight,
    ResearchRunResult,
    ResearchUsage,
)


class FakeResearchRunner:
    calls: list[tuple[str, Path, Path]] = []

    @classmethod
    def from_config(cls, path: Path) -> FakeResearchRunner:
        cls.config = path
        return cls()

    def preflight(self, *, query_source: Path, run_dir: Path) -> ResearchPreflight:
        self.calls.append(("preflight", query_source, run_dir))
        return ResearchPreflight(
            schema="mast-research-preflight-v1",
            run_id="research-1234",
            frozen_manifest_sha256="a" * 64,
            config_sha256="b" * 64,
            query_source_sha256="c" * 64,
            selected_query_sha256=("d" * 64,),
            query_count=1,
            maximum_reserved_cost_usd=1.25,
        )

    def run(self, *, query_source: Path, run_dir: Path) -> ResearchRunResult:
        self.calls.append(("run", query_source, run_dir))
        return ResearchRunResult(
            schema="mast-research-result-v1",
            run_id="research-1234",
            cases=(),
            usage=ResearchUsage(),
            frozen_manifest_sha256="a" * 64,
        )


def _bundle_manifest() -> RetrievalBundleManifest:
    shards = tuple(
        BundleShard(
            shard=f"{index:04d}",
            archive=f"shard-{index:04d}.tar",
            size=index + 1,
            sha256=f"{index + 1:064x}",
            source_sha256="a" * 64,
            passage_manifest_sha256="b" * 64,
            embedding_manifest_sha256="c" * 64,
            cache_identity_sha256="d" * 64,
            members=(
                BundleMember(
                    path=(
                        f"shard-{index:04d}/passages/tokens-2048.parquet"
                    ),
                    size=1,
                    sha256="e" * 64,
                ),
            ),
        )
        for index in range(7)
    )
    return RetrievalBundleManifest(
        schema="mast-retrieval-bundle-v1",
        bundle_id="mast-full-index-0123456789abcdef0123",
        index_inputs_sha256="f" * 64,
        corpus_id="corpus",
        corpus_revision="1" * 40,
        embedding_model_id="model",
        embedding_model_revision="2" * 40,
        tokenizer_revision="3" * 40,
        embedding_config_sha256="4" * 64,
        code_revision="5" * 40,
        shards=shards,
    )


def _bm25_manifest() -> BM25ArtifactManifest:
    return BM25ArtifactManifest(
        schema="mast-bm25-artifact-v1",
        artifact_id="mast-bm25-0123456789abcdef0123",
        bm25s_version="0.3.11",
        tokenization="bm25s-unicode-word-casefold-v1",
        passage_count=123,
        passage_order_sha256="a" * 64,
        k1=1.5,
        b=0.75,
        members=(BM25ArtifactMember("data.csc.index.npy", 42, "b" * 64),),
    )


def test_research_bm25_build_cli_reports_sanitized_identity(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    calls: list[tuple[object, Path]] = []
    sentinel = object()

    monkeypatch.setattr(
        cli_module,
        "load_canonical_passages",
        lambda path: sentinel,
    )

    def fake_build(passages: object, output: Path) -> BM25ArtifactManifest:
        calls.append((passages, output))
        return _bm25_manifest()

    monkeypatch.setattr(cli_module, "build_bm25_artifact", fake_build)
    inputs = tmp_path / "private inputs.json"
    inputs.write_text("private sentinel", encoding="utf-8")
    output = tmp_path / "bm25"

    result = CliRunner().invoke(
        app,
        [
            "research",
            "bm25-build",
            "--index-inputs",
            str(inputs),
            "--output-dir",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout) == {
        "artifact_bytes": 42,
        "artifact_id": "mast-bm25-0123456789abcdef0123",
        "passage_count": 123,
        "passage_order_sha256": "a" * 64,
        "schema": "mast-bm25-artifact-v1",
        "status": "built",
    }
    assert "private sentinel" not in result.stdout
    assert calls == [(sentinel, output)]

def test_research_preflight_cli_prints_safe_summary(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    FakeResearchRunner.calls.clear()
    monkeypatch.setattr(cli_module, "ResearchRunner", FakeResearchRunner)
    config = tmp_path / "config.toml"
    queries = tmp_path / "queries.jsonl"
    config.write_text("private question text", encoding="utf-8")
    queries.write_text("private question text", encoding="utf-8")
    run_dir = tmp_path / "private-run"

    result = CliRunner().invoke(
        app,
        [
            "research",
            "preflight",
            "--config",
            str(config),
            "--queries",
            str(queries),
            "--run-dir",
            str(run_dir),
        ],
    )

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] == "preflight_passed"
    assert payload["query_count"] == 1
    assert "private question text" not in result.stdout
    assert FakeResearchRunner.calls == [("preflight", queries, run_dir)]


def test_research_run_cli_forwards_to_runner(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    FakeResearchRunner.calls.clear()
    monkeypatch.setattr(cli_module, "ResearchRunner", FakeResearchRunner)
    config = tmp_path / "config.toml"
    queries = tmp_path / "queries.jsonl"
    config.write_text("config", encoding="utf-8")
    queries.write_text("query", encoding="utf-8")
    run_dir = tmp_path / "private-run"

    result = CliRunner().invoke(
        app,
        [
            "research",
            "run",
            "--config",
            str(config),
            "--queries",
            str(queries),
            "--run-dir",
            str(run_dir),
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["status"] == "complete"
    assert FakeResearchRunner.calls == [("run", queries, run_dir)]


def test_research_summary_needs_no_provider_credentials(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    run_dir = tmp_path / "private-run"
    run_dir.mkdir()
    summary = {
        "schema": "mast-research-result-v1",
        "status": "complete",
        "case_count": 1,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        ["research", "summary", "--run-dir", str(run_dir)],
    )

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout) == summary


def test_research_bundle_build_cli_forwards_and_prints_safe_summary(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    calls: list[tuple[Path, Path, str, Path]] = []

    def fake_build(
        *,
        index_inputs_path: Path,
        cache_root: Path,
        cache_namespace: str,
        output_dir: Path,
    ) -> RetrievalBundleManifest:
        calls.append(
            (index_inputs_path, cache_root, cache_namespace, output_dir)
        )
        return _bundle_manifest()

    monkeypatch.setattr(
        cli_module,
        "build_retrieval_bundle_from_cache_directory",
        fake_build,
        raising=False,
    )
    monkeypatch.setenv("MAST_CACHE_NAMESPACE", "mast-test-v1")
    inputs = tmp_path / "private inputs.json"
    inputs.write_text("private sentinel", encoding="utf-8")
    cache_root = tmp_path / "bulk cache"
    cache_root.mkdir()
    output = tmp_path / "private bundle"

    result = CliRunner().invoke(
        app,
        [
            "research",
            "bundle-build",
            "--index-inputs",
            str(inputs),
            "--cache-root",
            str(cache_root),
            "--output-dir",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout) == {
        "archive_bytes": 28,
        "bundle_id": "mast-full-index-0123456789abcdef0123",
        "schema": "mast-retrieval-bundle-v1",
        "shard_count": 7,
        "status": "built",
    }
    assert "private sentinel" not in result.stdout
    assert calls == [(inputs, cache_root, "mast-test-v1", output)]


def test_research_bundle_restore_cli_needs_no_provider_credentials(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    calls: list[tuple[Path, Path]] = []

    def fake_restore(
        *, bundle_dir: Path, index_inputs_path: Path
    ) -> RetrievalBundleManifest:
        calls.append((bundle_dir, index_inputs_path))
        return _bundle_manifest()

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(
        cli_module, "restore_retrieval_bundle", fake_restore, raising=False
    )
    inputs = tmp_path / "private inputs.json"
    inputs.write_text("private sentinel", encoding="utf-8")
    bundle = tmp_path / "private bundle"
    bundle.mkdir()

    result = CliRunner().invoke(
        app,
        [
            "research",
            "bundle-restore",
            "--bundle-dir",
            str(bundle),
            "--index-inputs",
            str(inputs),
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["status"] == "restored"
    assert "private sentinel" not in result.stdout
    assert calls == [(bundle, inputs)]


def test_serve_build_release_cli_forwards_and_prints_safe_summary(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    from mast_retrieval.serving import release as release_module

    calls: list[dict[str, object]] = []
    private_text = "private document sentinel"
    documents = (SimpleNamespace(text=private_text),)
    index_rows = (SimpleNamespace(shard="0000"),)
    serving_config = SimpleNamespace(name="serving")

    monkeypatch.setattr(cli_module, "load_config", lambda _path: object())
    monkeypatch.setattr(
        cli_module, "_load_document_source_manifest", lambda _config: object()
    )
    monkeypatch.setattr(cli_module, "iter_documents", lambda _manifest: documents)
    monkeypatch.setattr(
        cli_module, "load_serving_config", lambda _path: serving_config, raising=False
    )
    monkeypatch.setattr(
        cli_module,
        "load_shard_index_inputs",
        lambda _path: index_rows,
        raising=False,
    )

    def fake_build(**kwargs):  # type: ignore[no-untyped-def]
        calls.append(kwargs)
        return SimpleNamespace(
            release_sha256="sha256:" + "a" * 64,
            total_documents=3,
            total_passages=4,
            vector_dimension=2,
            files=(SimpleNamespace(size=10), SimpleNamespace(size=20)),
        )

    monkeypatch.setattr(release_module, "build_serving_release", fake_build)
    experiment = tmp_path / "experiment.toml"
    serving = tmp_path / "serving.toml"
    inputs = tmp_path / "index-inputs.json"
    for path in (experiment, serving, inputs):
        path.write_text(private_text, encoding="utf-8")
    output = tmp_path / "release"

    result = CliRunner().invoke(
        app,
        [
            "serve",
            "build-release",
            "--experiment-config",
            str(experiment),
            "--serving-config",
            str(serving),
            "--index-inputs",
            str(inputs),
            "--output-dir",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout) == {
        "release_sha256": "sha256:" + "a" * 64,
        "total_bytes": 30,
        "total_documents": 3,
        "total_passages": 4,
        "vector_dimension": 2,
    }
    assert private_text not in result.stdout
    assert calls == [
        {
            "config": serving_config,
            "index_inputs": index_rows,
            "documents": documents,
            "output_dir": output,
            "expected_documents_by_shard": cli_module.MAST_DOCUMENTS_BY_SHARD,
        }
    ]
