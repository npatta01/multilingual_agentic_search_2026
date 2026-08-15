"""Command-line entry point for the retrieval pilot."""

from pathlib import Path
from typing import Annotated

import typer

from mast_retrieval.config import load_config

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


if __name__ == "__main__":
    app()
