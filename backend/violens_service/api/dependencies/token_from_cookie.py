"""Re-export shim: the session cookie now lives in the shared `violens_auth` package."""

from violens_auth.cookies import (  # noqa: F401
    ACCESS_TOKEN_COOKIE,
    clear_auth_cookie,
    get_cookie_settings,
    get_token_from_cookie,
    set_auth_cookie,
)

__all__ = [
    "ACCESS_TOKEN_COOKIE",
    "clear_auth_cookie",
    "get_cookie_settings",
    "get_token_from_cookie",
    "set_auth_cookie",
]
