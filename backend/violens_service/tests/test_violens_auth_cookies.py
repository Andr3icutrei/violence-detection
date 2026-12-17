"""The session cookie and the token inside it must expire together."""

from datetime import datetime, timezone
from types import SimpleNamespace

import jwt as pyjwt
import pytest
from fastapi import HTTPException, Response

from tests import keys
from violens_auth.cookies import (
    ACCESS_TOKEN_COOKIE,
    clear_auth_cookie,
    get_cookie_settings,
    get_token_from_cookie,
    set_auth_cookie,
)
from violens_auth.jwt import create_access_token


def _cookie_header(response: Response) -> str:
    return response.headers["set-cookie"]


def _max_age(header: str) -> int:
    for part in header.split(";"):
        name, _, value = part.strip().partition("=")
        if name.lower() == "max-age":
            return int(value)
    raise AssertionError(f"no Max-Age in {header!r}")


@pytest.fixture(autouse=True)
def cookie_env(monkeypatch):
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("ACCESS_TOKEN_TTL_SECONDS", "900")


def test_cookie_max_age_matches_the_token_expiry():
    response = Response()
    token = create_access_token({"sub": "1", "email": "a@b.c"})

    set_auth_cookie(response, token)

    header = _cookie_header(response)
    exp = pyjwt.decode(token, keys.SESSION_PUBLIC_PEM, algorithms=["EdDSA"])["exp"]
    token_lifetime = exp - datetime.now(timezone.utc).timestamp()

    assert _max_age(header) == 900
    assert abs(_max_age(header) - token_lifetime) <= 2


def test_cookie_is_http_only_and_carries_the_configured_attributes(monkeypatch):
    monkeypatch.setenv("ACCESS_TOKEN_COOKIE_SAMESITE", "strict")
    monkeypatch.setenv("ACCESS_TOKEN_COOKIE_SECURE", "true")
    response = Response()

    set_auth_cookie(response, "token")

    header = _cookie_header(response).lower()
    assert f"{ACCESS_TOKEN_COOKIE}=token" in header
    assert "httponly" in header
    assert "samesite=strict" in header
    assert "secure" in header


def test_unknown_samesite_falls_back_to_none(monkeypatch):
    monkeypatch.setenv("ACCESS_TOKEN_COOKIE_SAMESITE", "bogus")

    assert get_cookie_settings().samesite == "none"


def test_empty_domain_is_treated_as_host_only(monkeypatch):
    monkeypatch.setenv("ACCESS_TOKEN_COOKIE_DOMAIN", "   ")

    assert get_cookie_settings().domain is None


def test_clear_auth_cookie_expires_the_cookie():
    response = Response()

    clear_auth_cookie(response)

    header = _cookie_header(response).lower()
    assert f'{ACCESS_TOKEN_COOKIE}=""' in header or f"{ACCESS_TOKEN_COOKIE}=;" in header
    assert "max-age=0" in header or "expires=" in header


def test_get_token_from_cookie_returns_the_token():
    request = SimpleNamespace(cookies={ACCESS_TOKEN_COOKIE: "token"})

    assert get_token_from_cookie(request) == "token"


def test_get_token_from_cookie_without_a_cookie_is_401():
    request = SimpleNamespace(cookies={})

    with pytest.raises(HTTPException) as exc:
        get_token_from_cookie(request)

    assert exc.value.status_code == 401
