from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from mast_retrieval.config import load_config
from mast_retrieval.types import Document


def write_config(
    tmp_path: Path,
    *,
    stage: str = "shard_screen",
    allow_holdout: bool = False,
    candidate_docs: int = 100,
    retrieved_docs: int = 200,
    chunks: str = "[[512, 64], [1024, 128], [2048, 256], [4096, 512]]",
    extra: str = "",
) -> Path:
    path = tmp_path / "pilot.toml"
    path.write_text(
        f'''stage = "{stage}"
allow_holdout = {str(allow_holdout).lower()}
artifact_root = "artifacts/private"
split_seed = "mast-2026-pilot-v1"
retrieved_unique_docs = {retrieved_docs}
rerank_unique_docs = {candidate_docs}
passages_per_document = 2
chunks = {chunks}

[source_revisions]
mast_corpus = "8c0eab1689410716fe699083b4ea5898e7cc3673"
tevatron_corpus = "b27b02bc3e45511b8b82a13e6f90ce761df726f6"
multilingual_queries = "a03771f51db22a0385e1ee36ff2776f11092ec53"
indic_queries = "8136627a451329a860ecde6a67029136c4233f4f"
qrels = "046949032b0328319cc9a02663a759ec601d9402"
{extra}''',
        encoding="utf-8",
    )
    return path


def test_load_config_rejects_holdout_access_during_screening(tmp_path: Path) -> None:
    path = write_config(tmp_path, stage="shard_screen", allow_holdout=True)

    with pytest.raises(ValueError, match="holdout is locked"):
        load_config(path)


def test_candidate_budgets_are_ordered(tmp_path: Path) -> None:
    path = write_config(tmp_path, candidate_docs=100, retrieved_docs=50)

    with pytest.raises(ValueError, match="retrieved_docs"):
        load_config(path)


def test_load_config_rejects_unknown_fields(tmp_path: Path) -> None:
    path = write_config(tmp_path)
    path.write_text(path.read_text(encoding="utf-8").replace(
        'chunks = [[512, 64], [1024, 128], [2048, 256], [4096, 512]]\n',
        'chunks = [[512, 64], [1024, 128], [2048, 256], [4096, 512]]\n' +
        'unexpected = true\n',
    ), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown configuration"):
        load_config(path)


def test_load_config_rejects_invalid_revision_hash(tmp_path: Path) -> None:
    path = write_config(tmp_path)
    path.write_text(path.read_text(encoding="utf-8").replace(
        "8c0eab1689410716fe699083b4ea5898e7cc3673", "not-a-revision"
    ), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid revision hash"):
        load_config(path)


def test_load_config_rejects_duplicate_chunk_sizes(tmp_path: Path) -> None:
    path = write_config(tmp_path, chunks="[[512, 64], [512, 64]]")

    with pytest.raises(ValueError, match="duplicate chunk size"):
        load_config(path)


def test_load_config_rejects_non_percentage_chunk_overlap(tmp_path: Path) -> None:
    path = write_config(tmp_path, chunks="[[512, 32]]")

    with pytest.raises(ValueError, match="12.5%"):
        load_config(path)


def test_load_config_rejects_unapproved_chunk_grid(tmp_path: Path) -> None:
    path = write_config(tmp_path, chunks="[[256, 32]]")

    with pytest.raises(ValueError, match="approved chunk grid"):
        load_config(path)


def test_default_config_has_locked_safe_values() -> None:
    config = load_config(Path("configs/pilot.toml"))

    assert config.artifact_root == Path("artifacts/private")
    assert config.retrieved_unique_docs == 200
    assert config.rerank_unique_docs == 100
    assert config.passages_per_document == 2
    assert config.chunks == ((512, 64), (1024, 128), (2048, 256), (4096, 512))
    assert len(config.source_revisions) == 5


def test_core_records_are_immutable() -> None:
    document = Document(docid="d1", text="text", url="https://example.test/d1")

    with pytest.raises(FrozenInstanceError):
        document.text = "changed"
