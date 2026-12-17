from dataclasses import dataclass
from typing import Literal, cast

from fastapi import HTTPException, Request, Response, status

from violens_auth.env import get_env, get_env_bool
from violens_auth.jwt import get_access_token_ttl_seconds

ACCESS_TOKEN_COOKIE = "access_token"

SameSite = Literal["lax", "strict", "none"]
_ALLOWED_SAMESITE: frozenset[str] = frozenset({"lax", "strict", "none"})
DEFAULT_SAMESITE: SameSite = "none"


@dataclass(frozen=True)
class CookieSettings:
    samesite: SameSite
    secure: bool
    domain: str | None
    path: str = "/"


def get_cookie_settings() -> CookieSettings:
    raw_samesite = (get_env("ACCESS_TOKEN_COOKIE_SAMESITE", DEFAULT_SAMESITE) or DEFAULT_SAMESITE).lower()
    if raw_samesite not in _ALLOWED_SAMESITE:
        raw_samesite = DEFAULT_SAMESITE
    return CookieSettings(
        samesite=cast(SameSite, raw_samesite),
        secure=get_env_bool("ACCESS_TOKEN_COOKIE_SECURE", True),
        domain=(get_env("ACCESS_TOKEN_COOKIE_DOMAIN", "") or "").strip() or None,
    )


def set_auth_cookie(response: Response, token: str, ttl_seconds: int | None = None) -> None:
    """Attach the session cookie. `max_age` always equals the token's own lifetime."""
    settings = get_cookie_settings()
    response.set_cookie(
        key=ACCESS_TOKEN_COOKIE,
        value=token,
        httponly=True,
        max_age=get_access_token_ttl_seconds() if ttl_seconds is None else ttl_seconds,
        samesite=settings.samesite,
        secure=settings.secure,
        path=settings.path,
        domain=settings.domain,
    )


def clear_auth_cookie(response: Response) -> None:
    settings = get_cookie_settings()
    response.delete_cookie(
        key=ACCESS_TOKEN_COOKIE,
        samesite=settings.samesite,
        secure=settings.secure,
        path=settings.path,
        domain=settings.domain,
    )


def get_token_from_cookie(request: Request) -> str:
    token = request.cookies.get(ACCESS_TOKEN_COOKIE)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated.",
        )
    return token


__all__ = [
    "ACCESS_TOKEN_COOKIE",
    "CookieSettings",
    "DEFAULT_SAMESITE",
    "SameSite",
    "clear_auth_cookie",
    "get_cookie_settings",
    "get_token_from_cookie",
    "set_auth_cookie",
]
