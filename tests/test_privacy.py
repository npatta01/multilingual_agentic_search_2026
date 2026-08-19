"""Privacy invariants for in-memory benchmark decryption."""

import base64
import hashlib

import pytest

from mast_retrieval.privacy import decrypt_string, safe_sha256


def encrypt_for_test(plaintext: str, canary: str) -> str:
    """Create the same canary-compatible ciphertext as the benchmark tooling."""

    raw = plaintext.encode("utf-8")
    key = hashlib.sha256(canary.encode("utf-8")).digest()
    expanded = (key * ((len(raw) // len(key)) + 1))[: len(raw)]
    return base64.b64encode(
        bytes(a ^ b for a, b in zip(raw, expanded, strict=True))
    ).decode("ascii")


def test_decrypt_round_trip_does_not_log_plaintext(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ciphertext = encrypt_for_test("secret query", "test-canary")

    assert decrypt_string(ciphertext, "test-canary") == "secret query"
    assert "secret query" not in caplog.text


def test_decrypt_rejects_invalid_ciphertext() -> None:
    with pytest.raises(ValueError, match="ciphertext"):
        decrypt_string("not-base64", "test-canary")


def test_decrypt_matches_fixed_compatibility_vector() -> None:
    # This vector is fixed independently of decrypt_string or the helper above.
    assert decrypt_string("+VSySGVoUO5pUznB", "test-canary") == "fixed vector"


def test_safe_sha256_is_stable_without_logging_plaintext(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert safe_sha256("secret query") == hashlib.sha256(b"secret query").hexdigest()
    assert "secret query" not in caplog.text
