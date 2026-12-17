"""Ed25519 key material resolution for the asymmetric tokens.

Two supported forms per key, checked in order:

1. ``<VAR>_FILE`` — a path to a PEM file (Docker/Compose secrets, Kubernetes volumes).
2. ``<VAR>_B64`` — base64 of the same PEM, on a single line.

The base64 form exists because a multi-line PEM cannot be carried in a Compose
``env_file:``. Compose's parser is line-oriented and has no quoted-multiline support,
while ``python-dotenv`` does — so a raw PEM in a ``.env`` works locally and fails only
once containerised, which is the worst way to find out.

Nothing here is cached: `get_settings()` is `lru_cache`'d and the test suite already
needs a `cache_clear` fixture to compensate. Re-reading a small file per call keeps the
environment authoritative, and PyJWT re-parses the PEM on every operation regardless.
"""

import base64
import binascii
from pathlib import Path

from violens_auth.env import MissingConfigurationError, get_env

PRIVATE_KEY_VAR = "INTERNAL_JWT_PRIVATE_KEY"
PUBLIC_KEY_VAR = "INTERNAL_JWT_PUBLIC_KEY"
SESSION_PRIVATE_KEY_VAR = "SESSION_JWT_PRIVATE_KEY"
SESSION_PUBLIC_KEY_VAR = "SESSION_JWT_PUBLIC_KEY"


def read_key_pem(var_base: str) -> bytes:
    """Resolve the PEM bytes for `var_base`, preferring the `_FILE` form.

    Raises `MissingConfigurationError` when neither form is configured — signing or
    verifying with an improvised key is worse than failing loudly.
    """
    path_value = (get_env(f"{var_base}_FILE") or "").strip()
    if path_value:
        try:
            return Path(path_value).read_bytes()
        except OSError as exc:
            raise MissingConfigurationError(f"{var_base}_FILE") from exc

    encoded = (get_env(f"{var_base}_B64") or "").strip()
    if encoded:
        try:
            return base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(
                f"Environment variable '{var_base}_B64' is not valid base64."
            ) from exc

    raise MissingConfigurationError(f"{var_base}_B64")


def generate_keypair() -> tuple[bytes, bytes]:
    """Return a fresh (private PEM, public PEM) Ed25519 pair.

    Used by `scripts/generate_internal_keypair.py` and by the test suites, which mint a
    throwaway pair at import rather than shipping key material in the repo.
    """
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    private_key = Ed25519PrivateKey.generate()
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return private_pem, public_pem


__all__ = [
    "PRIVATE_KEY_VAR",
    "PUBLIC_KEY_VAR",
    "SESSION_PRIVATE_KEY_VAR",
    "SESSION_PUBLIC_KEY_VAR",
    "generate_keypair",
    "read_key_pem",
]
