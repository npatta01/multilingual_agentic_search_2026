"""Command-line entry point for the retrieval pilot."""

from pathlib import Path
from typing import Annotated

import typer

from mast_retrieval.config import load_config
from mast_retrieval.data import prepare_sources

app = typer.Typer(add_completion=False, no_args_is_help=True)
_CONFIG_OPTION = typer.Option(..., "--config", exists=True, readable=True)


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


if __name__ == "__main__":
    app()
