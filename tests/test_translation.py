from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from mast_retrieval.translation import (
    LANGUAGE_CODES,
    TranslationError,
    iter_mt_queries,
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
