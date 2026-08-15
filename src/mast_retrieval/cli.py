"""Command-line entry point for the retrieval pilot."""

import json
from pathlib import Path
from typing import Annotated

import typer

from mast_retrieval.config import load_config
from mast_retrieval.data import (
    SourceFile,
    SourceManifest,
    prepare_sources,
    secure_artifact_root,
)
from mast_retrieval.queries import build_query_catalog, qid_partition

app = typer.Typer(add_completion=False, no_args_is_help=True)
_CONFIG_OPTION = typer.Option(..., "--config", exists=True, readable=True)
_CANARY_OPTION = typer.Option(
    ...,
    "--canary",
    envvar="MAST_QUERY_CANARY",
    help="Benchmark query canary; never printed or written to artifacts.",
)


@app.callback()
def main() -> None:
    """Run staged retrieval-pilot commands."""


@app.command("validate-config")
def validate_config(
    config: Annotated[Path, _CONFIG_OPTION],
) -> None:
    """Validate a pilot configuration and print its stage."""

    loaded = load_config(config)
    typer.echo(
        f"valid configuration: stage={loaded.stage} "
        f"retrieved_unique_docs={loaded.retrieved_unique_docs} "
        f"rerank_unique_docs={loaded.rerank_unique_docs}"
    )


@app.command("prepare-sources")
def prepare_sources_command(
    config: Annotated[Path, _CONFIG_OPTION],
    metadata_only: Annotated[
        bool,
        typer.Option(
            "--metadata-only",
            help="Resolve pinned revisions without downloading benchmark contents.",
        ),
    ] = False,
) -> None:
    """Resolve, download, and validate the revision-pinned benchmark sources."""

    loaded = load_config(config)
    manifest = prepare_sources(loaded, metadata_only=metadata_only)
    statuses = "metadata-only" if metadata_only else "validated"
    typer.echo(
        f"source validation: status={statuses} "
        f"query_id_count={len(manifest.query_ids)} "
        f"document_id_count={len(manifest.document_ids)} "
        f"artifact_root={manifest.root}"
    )
    for name in sorted(manifest.revisions):
        typer.echo(f"source revision: {name}={manifest.revisions[name]}")


def _load_query_source_manifest(config: object) -> SourceManifest:
    """Load an existing validated source manifest without downloading data."""

    root = secure_artifact_root(config) / "sources"
    manifest_path = root / "source-manifest.json"
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            "validated source manifest is required; run prepare-sources first"
        ) from exc
    if payload.get("validation") != "validated":
        raise ValueError("query preparation requires a validated source manifest")
    configured_revisions = getattr(config, "source_revisions", None)
    manifest_revisions = payload.get("revisions", {})
    if (
        configured_revisions is not None
        and dict(configured_revisions) != manifest_revisions
    ):
        raise ValueError("source manifest revisions do not match the loaded config")
    files: dict[str, tuple[SourceFile, ...]] = {}
    for kind, values in payload.get("files", {}).items():
        if not isinstance(values, list):
            raise ValueError("source manifest files are malformed")
        parsed: list[SourceFile] = []
        for value in values:
            if not isinstance(value, dict):
                raise ValueError("source manifest file metadata is malformed")
            parsed.append(
                SourceFile(
                    path=Path(value["path"]),
                    revision=str(value.get("revision", "")),
                    sha256=str(value.get("sha256", "")),
                    byte_count=value.get("byte_count"),
                    row_count=value.get("row_count"),
                    columns=tuple(value.get("columns", ())),
                )
            )
        files[kind] = tuple(parsed)
    if not files.get("multilingual_queries") and not files.get("indic_queries"):
        raise ValueError("source manifest has no query files")
    return SourceManifest(
        root=root,
        revisions={str(key): str(value) for key, value in manifest_revisions.items()},
        files=files,
        validation_mode="validated",
    )


@app.command("prepare-queries")
def prepare_queries_command(
    config: Annotated[Path, _CONFIG_OPTION],
    canary: Annotated[str, _CANARY_OPTION] = "",
) -> None:
    """Build encrypted query metadata and persist the locked qid split."""

    loaded = load_config(config)
    # Query preparation consumes the already validated private source files;
    # unlike source acquisition it must never trigger another corpus download.
    source_manifest = _load_query_source_manifest(loaded)
    catalog = build_query_catalog(source_manifest, canary=canary)
    partition = qid_partition(catalog.qids, loaded.split_seed)
    # Populate hashes through the same lazy model-input path used by later
    # stages, while retaining no plaintext beyond the yielded record lifetime.
    for _record in catalog.iter_condition("native", partition):
        pass
    if "en" in catalog.languages:
        for _record in catalog.iter_condition("oracle_en", partition):
            pass
    catalog.write_manifest(source_manifest.root / "query-manifest.json", partition)
    catalog.write_partition(
        source_manifest.root / "qid-partition.json",
        partition,
        seed=loaded.split_seed,
    )
    typer.echo(
        f"query preparation: record_count={catalog.record_count} "
        f"qid_count={len(catalog.qids)} "
        f"development_qids={len(partition.development)} "
        f"holdout_qids={len(partition.holdout)} "
        f"artifact_root={source_manifest.root}"
    )


if __name__ == "__main__":
    app()
