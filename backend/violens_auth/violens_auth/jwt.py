from datetime import datetime, timedelta, timezone
from typing import Literal

import jwt
from fastapi import HTTPException
from starlette import status

from violens_auth.env import MissingConfigurationError, get_env, get_env_int, require_env
from violens_auth.keys import SESSION_PRIVATE_KEY_VAR, SESSION_PUBLIC_KEY_VAR, read_key_pem

#: The HS256 keys that still live in the environment. The session cookie is no longer
#: one of them — it is asymmetric (see `SESSION_JWT_ALGORITHM`), so that the gateway can
#: verify a session without holding a key that would let it mint one.
JwtKeyName = Literal["SECRET_JWT_EMAIL"]

DEFAULT_JWT_ALGORITHM = "HS256"
DEFAULT_ACCESS_TOKEN_TTL_SECONDS = 3600

#: Pinned literal, deliberately not `get_jwt_algorithm()`: the session public key is
#: distributed to the gateway, so an env-driven algorithm would let anyone holding that
#: public key forge a session by signing `alg: HS256` with the key bytes as the secret.
SESSION_JWT_ALGORITHM = "EdDSA"


def get_jwt_algorithm() -> str:
    """Algorithm for the *symmetric* tokens only (account verification, password reset)."""
    return get_env("JWT_ALGORITHM") or DEFAULT_JWT_ALGORITHM


def get_access_token_ttl_seconds() -> int:
    """Single source of truth for how long a session lasts.

    The cookie `max_age` and the token `exp` are both derived from this so they can
    never drift apart.
    """
    return get_env_int("ACCESS_TOKEN_TTL_SECONDS", DEFAULT_ACCESS_TOKEN_TTL_SECONDS)


def _encode(data: dict, secret: str, expires_delta: timedelta) -> str:
    to_encode = data.copy()
    to_encode.update({"exp": datetime.now(timezone.utc) + expires_delta})
    return jwt.encode(to_encode, secret, get_jwt_algorithm())


def create_jwt_token(data: dict, jwt_key: JwtKeyName, expires: int) -> str:
    """Sign `data` with the secret held in the `jwt_key` environment variable.

    `expires` is in minutes. Raises `MissingConfigurationError` when the secret is
    absent — signing with a guessable fallback is worse than failing loudly.
    """
    return _encode(data, require_env(jwt_key), timedelta(minutes=expires))


def create_jwt_token_with_secret(data: dict, secret: str, expires: int) -> str:
    """Sign `data` with a caller-supplied literal secret.

    Used by the password-reset flow, whose key is derived per user from the stored
    password hash and therefore never lives in the environment.
    """
    return _encode(data, secret, timedelta(minutes=expires))


def decode_jwt_token(token: str, jwt_key: JwtKeyName) -> dict | None:
    secret = require_env(jwt_key)
    try:
        decoded_token = jwt.decode(token, secret, algorithms=[get_jwt_algorithm()])
        return decoded_token if decoded_token["exp"] >= datetime.now(timezone.utc).timestamp() else None
    except jwt.PyJWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")


def decode_jwt_token_without_exp_check(token: str, jwt_key: JwtKeyName) -> dict:
    secret = require_env(jwt_key)
    try:
        return jwt.decode(token, secret, algorithms=[get_jwt_algorithm()], options={"verify_exp": False})
    except jwt.PyJWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")


def decode_jwt_token_reset_password(token: str, jwt_key: str) -> dict | None:
    try:
        decoded_token = jwt.decode(token, jwt_key, algorithms=[get_jwt_algorithm()])
        return decoded_token if decoded_token["exp"] >= datetime.now(timezone.utc).timestamp() else None
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token has expired")
    except jwt.PyJWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")


def create_access_token(
    claims: dict,
    ttl_seconds: int | None = None,
    *,
    private_key_pem: bytes | None = None,
) -> str:
    """Mint the session cookie JWT, signed with the Ed25519 session private key.

    Only the service that owns that private key can issue a session; the gateway holds
    the public half and can therefore verify one but never forge one. TTL is in seconds
    and matches the cookie `max_age`.
    """
    ttl = get_access_token_ttl_seconds() if ttl_seconds is None else ttl_seconds
    now = datetime.now(timezone.utc)
    payload = {**claims, "iat": now, "exp": now + timedelta(seconds=ttl)}
    key = private_key_pem if private_key_pem is not None else read_key_pem(SESSION_PRIVATE_KEY_VAR)
    return jwt.encode(payload, key, algorithm=SESSION_JWT_ALGORITHM)


def verify_access_token(token: str, *, public_key_pem: bytes | None = None) -> dict:
    """Verify the session cookie JWT, raising `401` for anything that is not valid."""
    key = public_key_pem if public_key_pem is not None else read_key_pem(SESSION_PUBLIC_KEY_VAR)
    try:
        return jwt.decode(
            token,
            key,
            algorithms=[SESSION_JWT_ALGORITHM],
            options={"require": ["exp", "sub"], "verify_exp": True},
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token has expired")
    except jwt.PyJWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")


__all__ = [
    "DEFAULT_ACCESS_TOKEN_TTL_SECONDS",
    "DEFAULT_JWT_ALGORITHM",
    "SESSION_JWT_ALGORITHM",
    "JwtKeyName",
    "MissingConfigurationError",
    "create_access_token",
    "create_jwt_token",
    "create_jwt_token_with_secret",
    "decode_jwt_token",
    "decode_jwt_token_reset_password",
    "decode_jwt_token_without_exp_check",
    "get_access_token_ttl_seconds",
    "get_jwt_algorithm",
    "verify_access_token",
]
