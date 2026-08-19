"""Frozen, privacy-safe NLLB translation for paired query conditions.

Translation is deliberately a boundary around the private query catalog.  A
model receives plaintext only in memory, while the cache contains the same
canary-compatible XOR obfuscation used by :mod:`mast_retrieval.privacy` and
the tracked manifest contains hashes and provenance only.
"""

from __future__ import annotations

import base64
import hashlib
import json
import platform
import sys
import tomllib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from mast_retrieval.privacy import decrypt_string, safe_sha256
from mast_retrieval.types import QueryRecord

# NLLB's language tags are intentionally explicit rather than derived from a
# two-letter locale table: script matters for Arabic, Punjabi, Bengali, etc.
# This is the full 21-language release set used by the pilot.
LANGUAGE_CODES: Mapping[str, str] = MappingProxyType(
    {
        "ar": "arb_Arab",
        "bn": "ben_Beng",
        "cy": "cym_Latn",
        "de": "deu_Latn",
        "en": "eng_Latn",
        "es": "spa_Latn",
        "fi": "fin_Latn",
        "fr": "fra_Latn",
        "gu": "guj_Gujr",
        "hi": "hin_Deva",
        "kn": "kan_Knda",
        "ml": "mal_Mlym",
        "or": "ory_Orya",
        "pa": "pan_Guru",
        "ru": "rus_Cyrl",
        "sw": "swh_Latn",
        "ta": "tam_Taml",
        "te": "tel_Telu",
        "th": "tha_Thai",
        "ur": "urd_Arab",
        "zh": "zho_Hans",
    }
)
# Descriptive aliases keep the mapping discoverable for callers without
# creating a second source of truth.
NLLB_LANGUAGE_CODES = LANGUAGE_CODES
SUPPORTED_LANGUAGES = frozenset(LANGUAGE_CODES)
TARGET_LANGUAGE = "eng_Latn"
DEFAULT_MODEL_ID = "facebook/nllb-200-3.3B"
_DEFAULT_REGISTRY = Path("configs/models.toml")
DEFAULT_TRANSLATION_NAME = "nllb_200_3_3b"
_COMMIT = set("0123456789abcdef")
_SCHEMA = "mast-translation-manifest-v1"


class TranslationError(RuntimeError):
    """Raised when a translation cannot be produced safely."""


@dataclass(frozen=True, slots=True)
class TranslationSpec:
    """One strictly pinned translation model registry entry."""

    name: str
    model_id: str
    revision: str
    tokenizer_revision: str


def load_translation_registry(
    path: Path = _DEFAULT_REGISTRY,
    name: str = DEFAULT_TRANSLATION_NAME,
) -> TranslationSpec:
    """Load one translation entry without downloading model weights."""

    try:
        with Path(path).open("rb") as handle:
            raw = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise TranslationError(f"could not read model registry: {path}") from exc
    translations = raw.get("translations")
    if not isinstance(translations, dict) or not translations:
        raise TranslationError("model registry has no translations table")
    value = translations.get(name)
    if not isinstance(value, dict):
        raise TranslationError(f"translation model is not registered: {name}")
    required = {"model_id", "revision", "tokenizer_revision"}
    unknown = set(value) - required
    missing = required - set(value)
    if unknown:
        raise TranslationError(
            f"translation model has unknown fields: {', '.join(sorted(unknown))}"
        )
    if missing:
        raise TranslationError(
            f"translation model is missing fields: {', '.join(sorted(missing))}"
        )
    model_id = value["model_id"]
    revision = value["revision"]
    tokenizer_revision = value["tokenizer_revision"]
    if not isinstance(model_id, str) or not model_id.strip():
        raise TranslationError("translation model_id must be non-empty")
    _require_commit(revision, "model revision")
    _require_commit(tokenizer_revision, "tokenizer revision")
    return TranslationSpec(
        name=name,
        model_id=model_id,
        revision=revision,
        tokenizer_revision=tokenizer_revision,
    )


class Translator(Protocol):
    """Minimum interface accepted by :func:`translate_catalog`."""

    model_id: str
    model_revision: str
    tokenizer_revision: str
    decoding: Mapping[str, Any]

    def translate(
        self,
        text: str,
        *,
        source_language: str,
        target_language: str = TARGET_LANGUAGE,
        max_output_tokens: int = 128,
    ) -> str:
        """Translate one text with deterministic decoding."""


@dataclass(frozen=True, slots=True)
class TranslationRecord:
    """Metadata for one encrypted translation cache row."""

    qid: str
    source_qid: str
    source_language: str
    source_language_code: str
    target_language: str
    source_text_sha256: str
    translated_text_sha256: str
    ciphertext_sha256: str

    def as_dict(self) -> dict[str, str]:
        return {
            "qid": self.qid,
            "source_qid": self.source_qid,
            "source_language": self.source_language,
            "source_language_code": self.source_language_code,
            "target_language": self.target_language,
            "source_text_sha256": self.source_text_sha256,
            "translated_text_sha256": self.translated_text_sha256,
            "ciphertext_sha256": self.ciphertext_sha256,
        }


@dataclass(frozen=True, slots=True)
class TranslationManifest:
    """Tracked translation provenance with no plaintext query values."""

    path: Path
    cache_path: Path
    schema: str
    model_id: str
    model_revision: str
    tokenizer_revision: str
    source_language_codes: Mapping[str, str]
    target_language: str
    decoding: Mapping[str, Any]
    library_versions: Mapping[str, str]
    records: tuple[TranslationRecord, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        object.__setattr__(self, "cache_path", Path(self.cache_path))
        object.__setattr__(
            self,
            "source_language_codes",
            MappingProxyType(dict(self.source_language_codes)),
        )
        object.__setattr__(self, "decoding", MappingProxyType(dict(self.decoding)))
        object.__setattr__(
            self,
            "library_versions",
            MappingProxyType(dict(self.library_versions)),
        )
        object.__setattr__(self, "records", tuple(self.records))

    def as_dict(self) -> dict[str, Any]:
        """Return metadata suitable for a tracked JSON manifest."""

        cache_value = self.cache_path
        try:
            cache_value = self.cache_path.relative_to(self.path.parent)
        except ValueError:
            pass
        return {
            "schema": self.schema,
            "cache_path": str(cache_value),
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "source_language_codes": dict(sorted(self.source_language_codes.items())),
            "target_language": self.target_language,
            "decoding": dict(self.decoding),
            "library_versions": dict(sorted(self.library_versions.items())),
            "records": [record.as_dict() for record in self.records],
        }

    @property
    def entries(self) -> tuple[TranslationRecord, ...]:
        """Compatibility name for callers that call cache rows entries."""

        return self.records


class NLLBTranslator:
    """Revision-pinned NLLB adapter with deterministic beam decoding.

    ``tokenizer`` and ``model`` are injectable so tests do not download model
    weights.  Real loading is lazy and resolves both refs to immutable Hub
    commits before loading either component.
    """

    def __init__(
        self,
        model_revision: str,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        tokenizer_revision: str | None = None,
        tokenizer: Any = None,
        model: Any = None,
        num_beams: int = 5,
        max_new_tokens: int = 128,
        device: str = "cpu",
    ) -> None:
        _require_commit(model_revision, "model_revision")
        resolved_tokenizer = tokenizer_revision or model_revision
        _require_commit(resolved_tokenizer, "tokenizer_revision")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if type(num_beams) is not int or num_beams <= 0:
            raise ValueError("num_beams must be a positive integer")
        if type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        self.model_id = model_id
        self.model_revision = model_revision
        self.tokenizer_revision = resolved_tokenizer
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.device = device
        self.tokenizer = tokenizer
        self.model = model
        self.decoding: Mapping[str, Any] = MappingProxyType(
            {
                "num_beams": num_beams,
                "do_sample": False,
                "max_new_tokens": max_new_tokens,
                "early_stopping": True,
            }
        )

    @classmethod
    def from_registry(
        cls,
        name: str = DEFAULT_TRANSLATION_NAME,
        *,
        registry_path: Path = _DEFAULT_REGISTRY,
        **kwargs: Any,
    ) -> NLLBTranslator:
        """Construct the adapter from a pinned registry entry."""

        spec = load_translation_registry(registry_path, name)
        return cls(
            spec.revision,
            model_id=spec.model_id,
            tokenizer_revision=spec.tokenizer_revision,
            **kwargs,
        )

    def _load(self) -> None:
        if self.tokenizer is not None and self.model is not None:
            return
        try:
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForSeq2SeqLM,
                AutoTokenizer,
            )
        except ImportError as exc:  # pragma: no cover - optional runtime path.
            raise TranslationError(
                "transformers is required for NLLB translation"
            ) from exc
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            revision=self.tokenizer_revision,
            src_lang=LANGUAGE_CODES["en"],
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_id,
            revision=self.model_revision,
        )
        if hasattr(self.model, "to"):
            self.model.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()

    def translate(
        self,
        text: str,
        *,
        source_language: str,
        target_language: str = TARGET_LANGUAGE,
        max_output_tokens: int | None = None,
    ) -> str:
        if not isinstance(text, str) or not text.strip():
            raise TranslationError("translation input is empty")
        source_code = _source_code(source_language)
        if target_language != TARGET_LANGUAGE:
            raise TranslationError("only English NLLB output is supported")
        limit = max_output_tokens or self.max_new_tokens
        if type(limit) is not int or limit <= 0:
            raise TranslationError("maximum output tokens must be positive")
        self._load()
        assert self.tokenizer is not None
        assert self.model is not None
        try:
            if hasattr(self.tokenizer, "src_lang"):
                self.tokenizer.src_lang = source_code
            encoded = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=False,
            )
            if hasattr(encoded, "to"):
                encoded = encoded.to(self.device)
            elif isinstance(encoded, Mapping):
                encoded = {
                    key: value.to(self.device) if hasattr(value, "to") else value
                    for key, value in encoded.items()
                }
            forced_bos = self.tokenizer.convert_tokens_to_ids(TARGET_LANGUAGE)
            kwargs = {
                "forced_bos_token_id": forced_bos,
                "num_beams": self.num_beams,
                "do_sample": False,
                "max_new_tokens": limit,
                "early_stopping": True,
            }
            generated = self.model.generate(**encoded, **kwargs)
            token_count = _generated_token_count(generated)
            if token_count is not None and token_count > limit:
                raise TranslationError("translation exceeded maximum output")
            if hasattr(self.tokenizer, "batch_decode"):
                values = self.tokenizer.batch_decode(
                    generated,
                    skip_special_tokens=True,
                )
                result = values[0] if values else ""
            else:
                result = self.tokenizer.decode(generated[0], skip_special_tokens=True)
        except TranslationError:
            raise
        except Exception as exc:  # pragma: no cover - backend-specific failure.
            raise TranslationError("translation backend failed") from exc
        return _check_output(result, limit)


def translate_catalog(
    records: Iterable[QueryRecord] | Any,
    translator: Translator | Any,
    output_dir: Path | str,
    *,
    canary: str,
    partition: Any = None,
    target_language: str = TARGET_LANGUAGE,
    max_output_tokens: int = 128,
    model_id: str | None = None,
    model_revision: str | None = None,
    tokenizer_revision: str | None = None,
) -> TranslationManifest:
    """Translate native records and write an encrypted cache plus manifest.

    ``records`` may be an iterable of native ``QueryRecord`` values or a
    ``QueryCatalog``.  In the latter case ``partition`` is required and only
    the catalog's native condition is materialized.
    """

    _require_canary(canary)
    if target_language != TARGET_LANGUAGE:
        raise TranslationError("only English NLLB output is supported")
    if type(max_output_tokens) is not int or max_output_tokens <= 0:
        raise TranslationError("maximum output tokens must be positive")
    values = _native_records(records, partition)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    cache_path = root / "translations.jsonl"
    manifest_path = root / "translation-manifest.json"
    resolved_model_id = model_id or _metadata_string(
        translator,
        "model_id",
        DEFAULT_MODEL_ID,
    )
    resolved_model_revision = model_revision or _metadata_string(
        translator,
        "model_revision",
    )
    resolved_tokenizer_revision = tokenizer_revision or _metadata_string(
        translator,
        "tokenizer_revision",
        resolved_model_revision,
    )
    _require_commit(resolved_model_revision, "model_revision")
    _require_commit(resolved_tokenizer_revision, "tokenizer_revision")
    decoding = _decoding_metadata(translator, max_output_tokens)
    metadata: list[TranslationRecord] = []
    cache_rows: list[dict[str, str]] = []
    for row in values:
        if row.condition != "native":
            raise TranslationError("translation requires native query records")
        language = row.language.strip().lower()
        source_code = LANGUAGE_CODES.get(language)
        if source_code is None:
            raise TranslationError("source language has no explicit language code")
        try:
            translated = _call_translator(
                translator,
                row.text,
                source_language=language,
                target_language=target_language,
                max_output_tokens=max_output_tokens,
            )
        except TranslationError:
            raise
        except Exception as exc:
            raise TranslationError(
                f"translation failed for source qid {row.source_qid}"
            ) from exc
        translated = _check_output(translated, max_output_tokens)
        ciphertext = _encrypt_string(translated, canary)
        metadata.append(
            TranslationRecord(
                qid=row.qid,
                source_qid=row.source_qid,
                source_language=language,
                source_language_code=source_code,
                target_language=target_language,
                source_text_sha256=row.text_sha256,
                translated_text_sha256=safe_sha256(translated),
                ciphertext_sha256=safe_sha256(ciphertext),
            )
        )
        cache_rows.append(
            {
                "qid": row.qid,
                "source_qid": row.source_qid,
                "source_language": language,
                "ciphertext": ciphertext,
                "ciphertext_sha256": safe_sha256(ciphertext),
            }
        )
    # Mapping all 21 tags into every manifest makes missing-language support
    # auditable even for a partition containing only one or two languages.
    manifest = TranslationManifest(
        path=manifest_path,
        cache_path=cache_path,
        schema=_SCHEMA,
        model_id=resolved_model_id,
        model_revision=resolved_model_revision,
        tokenizer_revision=resolved_tokenizer_revision,
        source_language_codes=LANGUAGE_CODES,
        target_language=target_language,
        decoding=decoding,
        library_versions={
            "python": platform.python_version(),
            "mast_retrieval": "0.1.0",
            "platform": platform.platform(),
            "sys_implementation": sys.implementation.name,
        },
        records=tuple(metadata),
    )
    _write_text(
        cache_path,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in cache_rows),
    )
    _write_text(
        manifest_path,
        json.dumps(manifest.as_dict(), indent=2, sort_keys=True) + "\n",
    )
    return manifest


def iter_mt_queries(
    manifest: TranslationManifest | Path | str,
    canary: str,
    partition: Any = None,
) -> Iterator[QueryRecord]:
    """Decrypt cached translations lazily into ``mt_en`` query records."""

    _require_canary(canary)
    value = (
        read_translation_manifest(Path(manifest))
        if isinstance(manifest, (Path, str))
        else manifest
    )
    selected: set[int] | None = None
    if partition is not None:
        selected = {
            _numeric_qid(qid)
            for qid in partition.development | partition.holdout
        }
    try:
        rows = [
            json.loads(line)
            for line in value.cache_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
    except (OSError, json.JSONDecodeError) as exc:
        raise TranslationError("translation cache could not be read") from exc
    rows_by_key = {
        (str(row.get("source_qid", "")), str(row.get("source_language", ""))): row
        for row in rows
    }
    for metadata in value.records:
        if selected is not None and _numeric_qid(metadata.source_qid) not in selected:
            continue
        row = rows_by_key.get((metadata.source_qid, metadata.source_language))
        if row is None or not isinstance(row.get("ciphertext"), str):
            raise TranslationError("translation cache row is missing")
        ciphertext = row["ciphertext"]
        if safe_sha256(ciphertext) != metadata.ciphertext_sha256:
            raise TranslationError("translation cache hash mismatch")
        try:
            text = decrypt_string(ciphertext, canary)
        except ValueError as exc:
            raise TranslationError("translation cache decryption failed") from exc
        if safe_sha256(text) != metadata.translated_text_sha256:
            raise TranslationError("translated text hash mismatch")
        yield QueryRecord(
            qid=metadata.qid,
            source_qid=metadata.source_qid,
            language=metadata.source_language,
            condition="mt_en",
            text=text,
            text_sha256=metadata.translated_text_sha256,
        )


def read_translation_manifest(path: Path) -> TranslationManifest:
    """Read and validate a metadata-only translation manifest."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TranslationError("translation manifest could not be read") from exc
    if payload.get("schema") != _SCHEMA:
        raise TranslationError("unsupported translation manifest schema")
    records: list[TranslationRecord] = []
    for value in payload.get("records", []):
        if not isinstance(value, dict):
            raise TranslationError("translation manifest record is malformed")
        try:
            records.append(TranslationRecord(**value))
        except TypeError as exc:
            raise TranslationError("translation manifest record is malformed") from exc
    cache_path = Path(str(payload.get("cache_path", "")))
    if not cache_path.is_absolute():
        cache_path = path.parent / cache_path
    return TranslationManifest(
        path=path,
        cache_path=cache_path,
        schema=_SCHEMA,
        model_id=str(payload.get("model_id", "")),
        model_revision=str(payload.get("model_revision", "")),
        tokenizer_revision=str(payload.get("tokenizer_revision", "")),
        source_language_codes=payload.get("source_language_codes", {}),
        target_language=str(payload.get("target_language", "")),
        decoding=payload.get("decoding", {}),
        library_versions=payload.get("library_versions", {}),
        records=tuple(records),
    )


def _native_records(
    records: Iterable[QueryRecord] | Any,
    partition: Any,
) -> tuple[QueryRecord, ...]:
    if hasattr(records, "iter_condition"):
        if partition is None:
            raise TranslationError("query partition is required for a catalog")
        return tuple(records.iter_condition("native", partition))
    return tuple(records)


def _source_code(language: str) -> str:
    code = LANGUAGE_CODES.get(language.strip().lower())
    if code is None:
        raise TranslationError("source language has no explicit language code")
    return code


def _call_translator(
    translator: Translator | Any,
    text: str,
    *,
    source_language: str,
    target_language: str,
    max_output_tokens: int,
) -> str:
    function = getattr(translator, "translate", translator)
    if not callable(function):
        raise TranslationError("translator has no translate method")
    try:
        result = function(
            text,
            source_language=source_language,
            target_language=target_language,
            max_output_tokens=max_output_tokens,
        )
    except TypeError:
        # Small deterministic test doubles often expose only text + source.
        result = function(text, source_language=source_language)
    if not isinstance(result, str):
        raise TranslationError("translator returned a non-text result")
    return result


def _check_output(value: str, max_output_tokens: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TranslationError("translation returned empty text")
    # NLLB's tokenizer is not required at this privacy boundary.  A word count
    # catches ignored max_new_tokens in fakes and a generous character guard
    # catches runaway unspaced output without imposing a language-specific
    # tokenization policy.
    if len(value.split()) > max_output_tokens or len(value) > max_output_tokens * 256:
        raise TranslationError("translation exceeded maximum output")
    return value


def _decoding_metadata(translator: Any, max_output_tokens: int) -> dict[str, Any]:
    raw = getattr(translator, "decoding", {})
    values = dict(raw) if isinstance(raw, Mapping) else {}
    values.setdefault("num_beams", 5)
    values["do_sample"] = False
    values["max_new_tokens"] = max_output_tokens
    if type(values["num_beams"]) is not int or values["num_beams"] <= 0:
        raise TranslationError("deterministic decoding requires positive beams")
    return values


def _metadata_string(translator: Any, field: str, fallback: str | None = None) -> str:
    value = getattr(translator, field, fallback)
    if not isinstance(value, str) or not value.strip():
        raise TranslationError(f"translator {field} is missing")
    return value


def _require_commit(value: str, field: str) -> None:
    if not isinstance(value, str) or len(value) != 40 or set(value) - _COMMIT:
        raise TranslationError(f"{field} must be an immutable commit hash")


def _require_canary(canary: str) -> None:
    if not isinstance(canary, str) or not canary:
        raise TranslationError("translation canary must be non-empty")


def _encrypt_string(text: str, canary: str) -> str:
    key = hashlib.sha256(canary.encode("utf-8")).digest()
    raw = text.encode("utf-8")
    expanded = (key * ((len(raw) // len(key)) + 1))[: len(raw)]
    encrypted = bytes(
        left ^ right for left, right in zip(raw, expanded, strict=True)
    )
    return base64.b64encode(encrypted).decode("ascii")


def _numeric_qid(qid: object) -> int:
    value = str(qid).rsplit("-", 1)[-1]
    if not value.isdecimal():
        raise TranslationError("translation qid is not numeric")
    return int(value)


def _generated_token_count(value: Any) -> int | None:
    shape = getattr(value, "shape", None)
    if shape is not None:
        try:
            return int(shape[-1])
        except (IndexError, TypeError, ValueError):
            return None
    try:
        first = value[0]
        return len(first)
    except (IndexError, KeyError, TypeError):
        return None


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_TRANSLATION_NAME",
    "LANGUAGE_CODES",
    "TranslationSpec",
    "load_translation_registry",
    "NLLB_LANGUAGE_CODES",
    "NLLBTranslator",
    "SUPPORTED_LANGUAGES",
    "TARGET_LANGUAGE",
    "TranslationError",
    "TranslationManifest",
    "TranslationRecord",
    "iter_mt_queries",
    "read_translation_manifest",
    "translate_catalog",
]
