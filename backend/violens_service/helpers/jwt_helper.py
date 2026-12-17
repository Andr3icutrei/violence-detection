"""Re-export shim: JWT handling now lives in the shared `violens_auth` package.

Kept so existing imports (`from helpers.jwt_helper import ...`) keep resolving while
the gateway/identity split is in progress. New code should import from `violens_auth`.
"""

from violens_auth.jwt import (  # noqa: F401
    DEFAULT_JWT_ALGORITHM,
    JwtKeyName,
    create_access_token,
    create_jwt_token,
    create_jwt_token_with_secret,
    decode_jwt_token,
    decode_jwt_token_reset_password,
    decode_jwt_token_without_exp_check,
    get_access_token_ttl_seconds,
    get_jwt_algorithm,
    verify_access_token,
)

__all__ = [
    "DEFAULT_JWT_ALGORITHM",
    "JwtKeyName",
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
