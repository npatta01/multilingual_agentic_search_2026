"""Privacy-preserving helpers for benchmark artifacts.

The released benchmark uses a repeated SHA-256-derived XOR key.  Decryption is
deliberately a small, side-effect-free function: plaintext is returned to the
caller and is never placed in logs, exceptions, or manifests.
"""

import base64
import binascii
import hashlib


def safe_sha256(text: str) -> str:
    """Return the SHA-256 digest of UTF-8 text without exposing the text."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def decrypt_string(ciphertext_b64: str, canary: str) -> str:
    """Decrypt one benchmark value in caller memory.

    The key is the SHA-256 digest of ``canary``, repeated to the ciphertext
    length.  Invalid data is reported without echoing the ciphertext or its
    decoded contents.
    """

    if not isinstance(ciphertext_b64, str) or not ciphertext_b64:
        raise ValueError("ciphertext must be a non-empty base64 string")
    if not isinstance(canary, str) or not canary:
        raise ValueError("canary must be a non-empty string")
    try:
        encrypted = base64.b64decode(ciphertext_b64, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("ciphertext is not valid base64") from exc
    key = hashlib.sha256(canary.encode("utf-8")).digest()
    expanded_key = (key * ((len(encrypted) // len(key)) + 1))[: len(encrypted)]
    try:
        return bytes(
            a ^ b for a, b in zip(encrypted, expanded_key, strict=True)
        ).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("ciphertext did not decrypt as UTF-8") from exc
