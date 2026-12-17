"""Authentication primitives shared by the Violens backend services."""

from violens_auth.claims import InternalIdentity, SessionClaims
from violens_auth.cookies import (
    ACCESS_TOKEN_COOKIE,
    CookieSettings,
    clear_auth_cookie,
    get_cookie_settings,
    get_token_from_cookie,
    set_auth_cookie,
)
from violens_auth.dependencies import (
    require_gateway_identity,
    require_gateway_identity_ws,
    require_internal_auth,
)
from violens_auth.env import MissingConfigurationError, get_env, get_env_bool, get_env_int, require_env
from violens_auth.internal_jwt import (
    AUD_CLASSIFICATION,
    AUD_PEOPLE_TRACKING,
    AUD_VIOLENS,
    DEFAULT_INTERNAL_TOKEN_TTL_SECONDS,
    INTERNAL_JWT_ALGORITHM,
    INTERNAL_TOKEN_HEADER,
    ISSUER_GATEWAY,
    ISSUER_VIOLENS,
    InternalTokenError,
    create_internal_token,
    verify_internal_token,
)
from violens_auth.jwt import (
    SESSION_JWT_ALGORITHM,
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
from violens_auth.keys import generate_keypair, read_key_pem
from violens_auth.passwords import get_password_hash, verify_password

__all__ = [
    "ACCESS_TOKEN_COOKIE",
    "AUD_CLASSIFICATION",
    "AUD_PEOPLE_TRACKING",
    "AUD_VIOLENS",
    "CookieSettings",
    "DEFAULT_INTERNAL_TOKEN_TTL_SECONDS",
    "INTERNAL_JWT_ALGORITHM",
    "INTERNAL_TOKEN_HEADER",
    "ISSUER_GATEWAY",
    "ISSUER_VIOLENS",
    "InternalIdentity",
    "InternalTokenError",
    "MissingConfigurationError",
    "SESSION_JWT_ALGORITHM",
    "SessionClaims",
    "clear_auth_cookie",
    "create_access_token",
    "create_internal_token",
    "create_jwt_token",
    "create_jwt_token_with_secret",
    "decode_jwt_token",
    "decode_jwt_token_reset_password",
    "decode_jwt_token_without_exp_check",
    "generate_keypair",
    "get_access_token_ttl_seconds",
    "get_cookie_settings",
    "get_env",
    "get_env_bool",
    "get_env_int",
    "get_jwt_algorithm",
    "get_password_hash",
    "get_token_from_cookie",
    "read_key_pem",
    "require_env",
    "require_gateway_identity",
    "require_gateway_identity_ws",
    "require_internal_auth",
    "set_auth_cookie",
    "verify_access_token",
    "verify_internal_token",
    "verify_password",
]
