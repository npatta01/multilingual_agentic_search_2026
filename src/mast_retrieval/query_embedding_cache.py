"""Content-addressed cache for small query-embedding matrices."""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import asdict, dataclass

import msgspec
import numpy as np

from mast_retrieval.artifact_store import ArtifactStoreLike, ArtifactValidationError

_SCHEMA = "mast-query-embedding-cache-v3"
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PATH_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True, slots=True)
class QueryEmbeddingIdentity:
    """Every input that changes one query-embedding matrix."""

    model_id: str
    model_revision: str
    tokenizer_revision: str
    query_instruction: str
    query_template: str
    pooling: str
    max_input_tokens: int
    normalize: bool
    inference_dtype: str
    model_batch_size: int
    dimension: int
    output_dtype: str
    text_sha256: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.model_id.strip() or not self.query_template.strip():
            raise ValueError("query embedding identity strings must be non-empty")
        if not _COMMIT.fullmatch(self.model_revision) or not _COMMIT.fullmatch(
            self.tokenizer_revision
        ):
            raise ValueError("query embedding revisions must be immutable commits")
        if type(self.dimension) is not int or self.dimension <= 0:
            raise ValueError("query embedding dimension must be positive")
        if not self.pooling.strip():
            raise ValueError("query embedding pooling must be non-empty")
        if type(self.max_input_tokens) is not int or self.max_input_tokens <= 0:
            raise ValueError("query embedding token limit must be positive")
        if self.inference_dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("query embedding inference dtype is invalid")
        if type(self.model_batch_size) is not int or self.model_batch_size <= 0:
            raise ValueError("query embedding model batch size must be positive")
        if self.output_dtype != "float32":
            raise ValueError("query embedding output dtype must be float32")
        if not self.text_sha256 or any(
            not _SHA256.fullmatch(value) for value in self.text_sha256
        ):
            raise ValueError("query embedding text hashes are invalid")

    def fingerprint(self) -> str:
        payload = json.dumps(
            {"schema": _SCHEMA, **asdict(self)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(payload).hexdigest()

    def object_key(self, namespace: str) -> str:
        if not _PATH_PART.fullmatch(namespace):
            raise ValueError("query embedding namespace is invalid")
        return f"{namespace}/query-embeddings/{_SCHEMA}/{self.fingerprint()}.mpk"


class _Envelope(msgspec.Struct, frozen=True):
    schema: str
    identity_sha256: str
    vectors_sha256: str
    vectors_npy: bytes


class QueryEmbeddingCache:
    """Validate matrix provenance and numerical domain before every hit."""

    def __init__(self, store: ArtifactStoreLike, *, namespace: str) -> None:
        if not _PATH_PART.fullmatch(namespace):
            raise ValueError("query embedding namespace is invalid")
        self.store = store
        self.namespace = namespace

    @staticmethod
    def _validate(
        identity: QueryEmbeddingIdentity, vectors: np.ndarray
    ) -> np.ndarray:
        values = np.asarray(vectors)
        expected = (len(identity.text_sha256), identity.dimension)
        if values.shape != expected or str(values.dtype) != identity.output_dtype:
            raise ArtifactValidationError(
                "query embedding matrix shape or dtype is invalid"
            )
        if not np.isfinite(values).all():
            raise ArtifactValidationError("query embeddings must be finite")
        if identity.normalize and not np.allclose(
            np.linalg.norm(values, axis=1), 1.0, rtol=0.0, atol=1e-4
        ):
            raise ArtifactValidationError(
                "query embeddings must be unit-normalized"
            )
        return np.asarray(values, dtype=np.float32)

    @classmethod
    def _decode(
        cls, payload: bytes, identity: QueryEmbeddingIdentity
    ) -> np.ndarray:
        try:
            envelope = msgspec.msgpack.decode(payload, type=_Envelope)
            if (
                envelope.schema != _SCHEMA
                or envelope.identity_sha256 != identity.fingerprint()
                or envelope.vectors_sha256
                != hashlib.sha256(envelope.vectors_npy).hexdigest()
            ):
                raise ValueError("query embedding provenance mismatch")
            vectors = np.load(io.BytesIO(envelope.vectors_npy), allow_pickle=False)
            return cls._validate(identity, vectors)
        except ArtifactValidationError:
            raise
        except (msgspec.DecodeError, msgspec.ValidationError, OSError, ValueError):
            raise ArtifactValidationError(
                "query embedding cache object failed validation"
            ) from None

    def read(self, identity: QueryEmbeddingIdentity) -> np.ndarray | None:
        """Return a verified matrix without loading the embedding model."""

        return self.store.read_validated(
            identity.object_key(self.namespace),
            lambda payload: self._decode(payload, identity),
        )

    def write(self, identity: QueryEmbeddingIdentity, vectors: np.ndarray) -> bool:
        """Write one complete verified matrix to L1 and private L2."""

        values = self._validate(identity, vectors)
        buffer = io.BytesIO()
        np.save(buffer, values, allow_pickle=False)
        payload = buffer.getvalue()
        envelope = _Envelope(
            schema=_SCHEMA,
            identity_sha256=identity.fingerprint(),
            vectors_sha256=hashlib.sha256(payload).hexdigest(),
            vectors_npy=payload,
        )
        return self.store.write(
            identity.object_key(self.namespace), msgspec.msgpack.encode(envelope)
        )


__all__ = ["QueryEmbeddingCache", "QueryEmbeddingIdentity"]
