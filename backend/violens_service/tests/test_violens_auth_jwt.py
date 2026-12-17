"""`violens_auth.jwt` must fail loudly rather than sign with a guessable secret.

Two token families live here and they are deliberately different:

* the account-verification / password-reset tokens are still HS256 with a secret from
  the environment, and stay violens-only forever;
* the session cookie is Ed25519, so the gateway can verify a login without holding a key
  that would let it mint one.
"""

from datetime import datetime, timezone

import jwt as pyjwt
import pytest

from tests import keys
from violens_auth.env import MissingConfigurationError
from violens_auth.jwt import (
    DEFAULT_ACCESS_TOKEN_TTL_SECONDS,
    SESSION_JWT_ALGORITHM,
    create_access_token,
    create_jwt_token,
    create_jwt_token_with_secret,
    decode_jwt_token,
    get_access_token_ttl_seconds,
    get_jwt_algorithm,
    verify_access_token,
)


@pytest.fixture(autouse=True)
def jwt_env(monkeypatch):
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("SECRET_JWT_EMAIL", "email-secret")


def test_create_jwt_token_raises_when_secret_is_missing(monkeypatch):
    monkeypatch.delenv("SECRET_JWT_EMAIL", raising=False)

    with pytest.raises(MissingConfigurationError) as exc:
        create_jwt_token({"sub": "1"}, "SECRET_JWT_EMAIL", expires=5)

    assert exc.value.name == "SECRET_JWT_EMAIL"


def test_decode_jwt_token_raises_when_secret_is_missing(monkeypatch):
    token = create_jwt_token({"sub": "1"}, "SECRET_JWT_EMAIL", expires=5)
    monkeypatch.delenv("SECRET_JWT_EMAIL", raising=False)

    with pytest.raises(MissingConfigurationError):
        decode_jwt_token(token, "SECRET_JWT_EMAIL")


def test_token_is_not_signed_with_the_variable_name():
    token = create_jwt_token({"sub": "1"}, "SECRET_JWT_EMAIL", expires=5)

    with pytest.raises(pyjwt.InvalidSignatureError):
        pyjwt.decode(token, "SECRET_JWT_EMAIL", algorithms=["HS256"])


def test_create_jwt_token_with_secret_accepts_a_literal_key():
    """The password-reset key is derived per user and never lives in the environment."""
    secret = "SECRET_JWT_RESET_PASSWORD_somehash"

    token = create_jwt_token_with_secret({"sub": "1"}, secret, expires=15)

    assert pyjwt.decode(token, secret, algorithms=["HS256"])["sub"] == "1"


def test_jwt_algorithm_defaults_to_hs256(monkeypatch):
    monkeypatch.delenv("JWT_ALGORITHM", raising=False)

    assert get_jwt_algorithm() == "HS256"


def test_access_token_ttl_defaults_and_reads_the_environment(monkeypatch):
    monkeypatch.delenv("ACCESS_TOKEN_TTL_SECONDS", raising=False)
    assert get_access_token_ttl_seconds() == DEFAULT_ACCESS_TOKEN_TTL_SECONDS

    monkeypatch.setenv("ACCESS_TOKEN_TTL_SECONDS", "120")
    assert get_access_token_ttl_seconds() == 120


def test_access_token_exp_matches_the_configured_ttl(monkeypatch):
    monkeypatch.setenv("ACCESS_TOKEN_TTL_SECONDS", "120")

    claims = verify_access_token(create_access_token({"sub": "1", "email": "a@b.c"}))

    ttl = claims["exp"] - datetime.now(timezone.utc).timestamp()
    assert 110 <= ttl <= 120


def test_session_token_is_asymmetric():
    """The signing half must not be derivable from what a verifier holds."""
    token = create_access_token({"sub": "1", "email": "a@b.c"})

    header = pyjwt.get_unverified_header(token)
    assert header["alg"] == SESSION_JWT_ALGORITHM == "EdDSA"

    # The public key verifies...
    assert pyjwt.decode(
        token, keys.SESSION_PUBLIC_PEM, algorithms=["EdDSA"]
    )["sub"] == "1"


def test_session_token_signed_by_another_key_is_rejected():
    forged = pyjwt.encode(
        {"sub": "1", "email": "a@b.c", "exp": datetime.now(timezone.utc).timestamp() + 600},
        keys.FOREIGN_PRIVATE_PEM,
        algorithm="EdDSA",
    )

    with pytest.raises(Exception) as exc:
        verify_access_token(forged)

    assert getattr(exc.value, "status_code", None) == 401


def test_session_token_without_exp_is_rejected():
    """A token missing `exp` would otherwise verify forever."""
    forever = pyjwt.encode({"sub": "1"}, keys.SESSION_PRIVATE_PEM, algorithm="EdDSA")

    with pytest.raises(Exception) as exc:
        verify_access_token(forever)

    assert getattr(exc.value, "status_code", None) == 401


def test_expired_session_token_is_rejected():
    expired = create_access_token({"sub": "1", "email": "a@b.c"}, ttl_seconds=-10)

    with pytest.raises(Exception) as exc:
        verify_access_token(expired)

    assert getattr(exc.value, "status_code", None) == 401
