from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import mast_retrieval.cli as cli_module
from mast_retrieval.translation import (
    DEFAULT_MODEL_ID,
    LANGUAGE_CODES,
    NLLBTranslator,
    TranslationError,
    iter_mt_queries,
    load_translation_registry,
    translate_catalog,
)
from mast_retrieval.types import QueryRecord


def record(qid: str, language: str, text: str) -> QueryRecord:
    return QueryRecord(
        qid=f"{language}-{qid}",
        source_qid=qid,
        language=language,
        condition="native",
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


class FakeTranslator:
    model_id = "facebook/nllb-200-3.3B"
    model_revision = "a" * 40
    tokenizer_revision = "b" * 40
    decoding = {"num_beams": 5, "do_sample": False, "max_new_tokens": 32}

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, str, str]] = []

    def translate(
        self,
        text: str,
        *,
        source_language: str,
        target_language: str = "eng_Latn",
        max_output_tokens: int = 32,
    ) -> str:
        self.calls.append((text, source_language, target_language))
        if self.fail:
            raise RuntimeError("translation backend failed")
        return f"English result for {text}"


def test_every_released_language_has_an_explicit_nllb_code() -> None:
    expected = {
        "ar",
        "bn",
        "cy",
        "de",
        "en",
        "es",
        "fi",
        "fr",
        "gu",
        "hi",
        "kn",
        "ml",
        "or",
        "pa",
        "ru",
        "sw",
        "ta",
        "te",
        "th",
        "ur",
        "zh",
    }
    assert set(LANGUAGE_CODES) == expected
    assert all(
        isinstance(code, str) and "_" in code for code in LANGUAGE_CODES.values()
    )


def test_translation_manifest_is_hashed_and_obfuscated_at_rest(tmp_path: Path) -> None:
    backend = FakeTranslator()
    manifest = translate_catalog(
        [record("1", "de", "private German query")],
        backend,
        tmp_path / "translations",
        canary="test-canary",
    )

    manifest_text = manifest.path.read_text(encoding="utf-8")
    cache_text = manifest.cache_path.read_text(encoding="utf-8")
    assert "private German query" not in manifest_text + cache_text
    payload = json.loads(manifest_text)
    assert payload["model_revision"] == "a" * 40
    assert payload["source_language_codes"]["de"] == "deu_Latn"
    assert len(payload["source_language_codes"]) == 21
    assert payload["records"][0]["source_text_sha256"]
    assert payload["records"][0]["translated_text_sha256"]
    assert payload["records"][0]["ciphertext_sha256"]
    translated = list(iter_mt_queries(manifest, canary="test-canary"))
    assert [(row.condition, row.language, row.text) for row in translated] == [
        ("mt_en", "de", "English result for private German query")
    ]


def test_translation_failure_is_not_replaced_with_oracle_text(tmp_path: Path) -> None:
    backend = FakeTranslator(fail=True)
    with pytest.raises(TranslationError, match="translation failed") as exc_info:
        translate_catalog(
            [record("1", "de", "private German query")],
            backend,
            tmp_path / "translations",
            canary="test-canary",
        )
    assert "private German query" not in str(exc_info.value)


def test_translation_is_deterministic_and_guards_output_length(tmp_path: Path) -> None:
    first = translate_catalog(
        [record("1", "fr", "bonjour")],
        FakeTranslator(),
        tmp_path / "first",
        canary="test-canary",
    )
    second = translate_catalog(
        [record("1", "fr", "bonjour")],
        FakeTranslator(),
        tmp_path / "second",
        canary="test-canary",
    )
    assert (
        first.records[0].translated_text_sha256
        == second.records[0].translated_text_sha256
    )

    class LongTranslator(FakeTranslator):
        def translate(self, text: str, **kwargs: object) -> str:
            return "one two three four"

    with pytest.raises(TranslationError, match="maximum output"):
        translate_catalog(
            [record("1", "fr", "bonjour")],
            LongTranslator(),
            tmp_path / "too-long",
            canary="test-canary",
            max_output_tokens=3,
        )


def test_unknown_source_language_fails_before_backend_call(tmp_path: Path) -> None:
    backend = FakeTranslator()
    with pytest.raises(TranslationError, match="explicit language code"):
        translate_catalog(
            [record("1", "xx", "secret")],
            backend,
            tmp_path / "translations",
            canary="test-canary",
        )
    assert backend.calls == []


def test_translate_cli_uses_registry_pins_without_model_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "pilot.toml"
    config_path.write_text("# synthetic\n", encoding="utf-8")
    config = SimpleNamespace(
        split_seed="seed",
        artifact_root=tmp_path,
        allow_holdout=False,
    )
    catalog = SimpleNamespace(qids=frozenset({1}))
    seen: dict[str, str] = {}

    class FakeTranslator:
        def __init__(self, **kwargs: str) -> None:
            seen.update({key: str(value) for key, value in kwargs.items()})

    monkeypatch.setattr(cli_module, "load_config", lambda _path: config)
    monkeypatch.setattr(
        cli_module,
        "_load_query_source_manifest",
        lambda _config: object(),
    )
    monkeypatch.setattr(
        cli_module,
        "build_query_catalog",
        lambda *_args, **_kwargs: catalog,
    )
    monkeypatch.setattr(
        cli_module,
        "qid_partition",
        lambda *_args: cli_module.QueryPartition(frozenset({1}), frozenset()),
    )
    monkeypatch.setattr(cli_module, "NLLBTranslator", FakeTranslator)
    monkeypatch.setattr(
        cli_module,
        "translate_catalog",
        lambda *_args, **_kwargs: SimpleNamespace(
            path=tmp_path / "translation-manifest.json",
            records=(),
        ),
    )

    result = CliRunner().invoke(
        cli_module.app,
        ["translate", "--config", str(config_path), "--canary", "test-canary"],
    )

    assert result.exit_code == 0, result.stdout
    assert seen["model_id"] == DEFAULT_MODEL_ID
    assert seen["model_revision"] == "1a07f7d195896b2114afcb79b7b57ab512e7b43e"
    assert seen["tokenizer_revision"] == seen["model_revision"]


def test_default_translation_registry_has_immutable_model_and_tokenizer_pins() -> None:
    spec = load_translation_registry()
    assert spec.model_id == DEFAULT_MODEL_ID
    assert len(spec.revision) == 40
    assert spec.revision == "1a07f7d195896b2114afcb79b7b57ab512e7b43e"
    assert spec.tokenizer_revision == spec.revision


def test_translation_adapter_rejects_unpinned_registry_override() -> None:
    with pytest.raises(TranslationError, match="immutable commit"):
        NLLBTranslator("main")

    with pytest.raises(TranslationError, match="immutable commit"):
        NLLBTranslator("a" * 40, tokenizer_revision="main")
