"""Command-line entry point for the retrieval pilot."""

import json
from pathlib import Path
from typing import Annotated

import typer

from mast_retrieval.chunking import (
    ChunkSpec,
    chunk_document,
    write_passage_manifest,
    write_passage_parquet,
)
from mast_retrieval.config import load_config
from mast_retrieval.data import (
    SourceFile,
    SourceManifest,
    iter_documents,
    prepare_sources,
    secure_artifact_root,
)
from mast_retrieval.embedding import embed_shards
from mast_retrieval.models.hf_embedding import (
    load_embedding_model,
    load_model_registry,
    resolve_hub_revision,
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


def _load_document_source_manifest(config: object) -> SourceManifest:
    """Load the validated private source manifest for corpus chunking."""

    root = secure_artifact_root(config) / "sources"
    manifest_path = root / "source-manifest.json"
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            "validated source manifest is required; run prepare-sources first"
        ) from exc
    if payload.get("validation") != "validated":
        raise ValueError("chunking requires a validated source manifest")
    configured_revisions = getattr(config, "source_revisions", None)
    manifest_revisions = payload.get("revisions", {})
    if (
        configured_revisions is not None
        and dict(configured_revisions) != manifest_revisions
    ):
        raise ValueError("source manifest revisions do not match the loaded config")
    values = payload.get("files", {}).get("mast_corpus", ())
    if not isinstance(values, list) or not values:
        raise ValueError("source manifest has no corpus files")
    sources: list[SourceFile] = []
    for value in values:
        if not isinstance(value, dict):
            raise ValueError("source manifest file metadata is malformed")
        sources.append(
            SourceFile(
                path=Path(value["path"]),
                revision=str(value.get("revision", "")),
                sha256=str(value.get("sha256", "")),
                byte_count=value.get("byte_count"),
                row_count=value.get("row_count"),
                columns=tuple(value.get("columns", ())),
            )
        )
    return SourceManifest(
        root=root,
        revisions={str(key): str(value) for key, value in manifest_revisions.items()},
        files={"mast_corpus": tuple(sources)},
        validation_mode="validated",
    )


def _load_qwen_tokenizer() -> object:
    """Load the canonical Qwen3 tokenizer with truncation-free behavior."""

    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - optional chunk CLI dependency.
        raise RuntimeError(
            "transformers is required for chunking; install the pinned model runtime"
        ) from exc
    spec = load_model_registry()["qwen3_8b"]
    revision = resolve_hub_revision(
        spec.model_id, spec.tokenizer_revision or spec.revision
    )
    return AutoTokenizer.from_pretrained(
        spec.model_id,
        revision=revision,
        trust_remote_code=True,
    )


@app.command("model-smoke")
def model_smoke_command(
    config: Annotated[Path, _CONFIG_OPTION],
    model: Annotated[str, typer.Option(..., "--model")],
) -> None:
    """Resolve and load one embedding model, then run a tiny private smoke."""

    # Loading resolves immutable model and tokenizer commits before either
    # AutoTokenizer or AutoModel is allowed to download files.
    load_config(config)
    adapter = load_embedding_model(model)
    query = adapter.embed_queries(["smoke query"])
    passage = adapter.embed_passages(["smoke passage"])
    if query.shape != (1, adapter.dimension) or passage.shape != (1, adapter.dimension):
        raise ValueError("model smoke returned an unexpected embedding shape")
    typer.echo(
        f"model smoke: model={adapter.model_id} dimension={adapter.dimension} "
        f"model_revision={adapter.model_revision} "
        f"tokenizer_revision={adapter.tokenizer_revision}"
    )


@app.command("embed")
def embed_command(
    config: Annotated[Path, _CONFIG_OPTION],
    model: Annotated[str, typer.Option(..., "--model")],
    tokens: Annotated[
        int,
        typer.Option(..., "--tokens", help="Canonical passage token target."),
    ],
    shard: Annotated[
        str,
        typer.Option(..., "--shard", help="Four-digit corpus shard, for example 0000."),
    ],
    batch_size: int = typer.Option(32, "--batch-size", min=1),
) -> None:
    """Embed one private canonical passage shard with resumable batches."""

    loaded = load_config(config)
    try:
        shard_number = int(shard)
    except ValueError as exc:
        raise ValueError("shard must be an integer") from exc
    if shard_number < 0 or shard_number > 6 or f"{shard_number:04d}" != shard:
        raise ValueError("shard must be a four-digit value from 0000 through 0006")
    if tokens not in {size for size, _overlap in loaded.chunks}:
        raise ValueError("tokens must match an approved chunk size")
    passage_root = secure_artifact_root(loaded) / "passages" / f"shard-{shard}"
    passage_path = passage_root / f"tokens-{tokens}.parquet"
    metadata_path = passage_root / f"tokens-{tokens}.manifest.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("passage manifest is required; run chunk first") from exc
    passage_hash = metadata.get("manifest_sha256")
    if not isinstance(passage_hash, str) or not passage_hash:
        raise ValueError("passage manifest has no manifest hash")
    adapter = load_embedding_model(model)
    output = (
        secure_artifact_root(loaded)
        / "embeddings"
        / model.replace("/", "_")
        / f"shard-{shard}"
        / f"tokens-{tokens}"
    )
    manifest = embed_shards(
        adapter,
        passage_path,
        output,
        batch_size=batch_size,
        passage_manifest_hash=passage_hash,
    )
    typer.echo(
        f"embedded shard={shard} tokens={tokens} rows={manifest.total_rows} "
        f"batches={len(manifest.batches)} manifest={manifest.path}"
    )


@app.command("chunk")
def chunk_command(
    config: Annotated[Path, _CONFIG_OPTION],
    shard: Annotated[
        str,
        typer.Option(..., "--shard", help="Five-digit corpus shard, for example 0000."),
    ],
    tokens: Annotated[
        int,
        typer.Option(..., "--tokens", help="Approved canonical passage token target."),
    ],
) -> None:
    """Build canonical passages for one private corpus shard."""

    loaded = load_config(config)
    try:
        shard_number = int(shard)
    except ValueError as exc:
        raise ValueError("shard must be an integer") from exc
    if shard_number < 0 or shard_number > 6 or f"{shard_number:04d}" != shard:
        raise ValueError("shard must be a four-digit value from 0000 through 0006")
    matching = [size for size, _overlap in loaded.chunks if size == tokens]
    if not matching:
        raise ValueError("tokens must match an approved chunk size")
    spec = ChunkSpec(tokens=tokens, overlap=tokens // 8)
    source_manifest = _load_document_source_manifest(loaded)
    expected_name = f"train-{shard_number:05d}-of-00007.parquet"
    sources = tuple(
        source
        for source in source_manifest.files.get("mast_corpus", ())
        if Path(source.path if isinstance(source, SourceFile) else source).name
        == expected_name
    )
    if not sources:
        raise ValueError(f"source manifest has no corpus shard {shard}")
    selected_manifest = SourceManifest(
        root=source_manifest.root,
        revisions=source_manifest.revisions,
        files={"mast_corpus": sources},
        validation_mode="validated",
    )
    tokenizer = _load_qwen_tokenizer()
    passages = tuple(
        passage
        for document in iter_documents(selected_manifest)
        for passage in chunk_document(document, tokenizer, spec)
    )
    artifact_root = secure_artifact_root(loaded) / "passages" / f"shard-{shard}"
    parquet_path = artifact_root / f"tokens-{tokens}.parquet"
    manifest_path = artifact_root / f"tokens-{tokens}.manifest.json"
    write_passage_parquet(parquet_path, passages)
    write_passage_manifest(manifest_path, passages)
    typer.echo(
        f"chunked shard={shard} tokens={tokens} passage_count={len(passages)} "
        f"parquet={parquet_path} manifest={manifest_path}"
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
