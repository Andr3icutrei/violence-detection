"""Short-lived, audience-scoped tokens for the hops between services.

Deliberately separate from `violens_auth.jwt`'s email/reset tokens: the algorithm here
is a pinned literal and is never read from `JWT_ALGORITHM`. The verifying *public* key
is distributed to every downstream service by design, so an env-driven algorithm would
be one config change away from letting anyone forge a token by signing `alg: HS256`
with the public key bytes as the HMAC secret.

Trust edges are expressed as (issuer, audience) pairs so they match the real call graph:

    gateway  --aud=violens-------------->  violens_service
    violens  --aud=classification------->  classification_service
    violens  --aud=people_tracking------>  people_tracking_service

The gateway therefore cannot reach the GPU tier even if a route is added later, because
those services accept only `iss=violens-service`.
"""

import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

import jwt

from violens_auth.claims import InternalIdentity
from violens_auth.keys import PRIVATE_KEY_VAR, PUBLIC_KEY_VAR, read_key_pem

#: Pinned. Never replace with `get_jwt_algorithm()` — see the module docstring.
INTERNAL_JWT_ALGORITHM = "EdDSA"

INTERNAL_TOKEN_HEADER = "X-Auth-Token"

DEFAULT_INTERNAL_TOKEN_TTL_SECONDS = 90
#: Small allowance for clock skew between containers; not a grace period for expiry.
DEFAULT_LEEWAY_SECONDS = 5

ISSUER_GATEWAY = "violens-gateway"
ISSUER_VIOLENS = "violens-service"

AUD_VIOLENS = "violens"
AUD_IDENTITY = "identity"
AUD_CLASSIFICATION = "classification"
AUD_PEOPLE_TRACKING = "people_tracking"

_REQUIRED_CLAIMS = ["exp", "iat", "aud", "iss", "sub"]


class InternalTokenError(Exception):
    """A token failed to verify. Callers translate this into 401 at their own layer."""


def create_internal_token(
    identity: InternalIdentity,
    audience: str,
    *,
    issuer: str,
    ttl_seconds: int = DEFAULT_INTERNAL_TOKEN_TTL_SECONDS,
    private_key_pem: bytes | None = None,
) -> str:
    """Mint a token asserting `identity` to exactly one `audience`.

    `jti` is fresh per call. That matters on the model-validation path, where
    `datasets_service` loops over every video in a dataset: minting inside the loop
    keeps each call under its own short-lived token instead of one token that would
    expire partway through.
    """
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(identity.user_id),
        "email": identity.email,
        "is_admin": identity.is_admin,
        "aud": audience,
        "iss": issuer,
        "iat": now,
        "exp": now + timedelta(seconds=ttl_seconds),
        "jti": uuid.uuid4().hex,
    }
    key = private_key_pem if private_key_pem is not None else read_key_pem(PRIVATE_KEY_VAR)
    return jwt.encode(payload, key, algorithm=INTERNAL_JWT_ALGORITHM)


def verify_internal_token(
    token: str,
    *,
    audience: str,
    issuers: Sequence[str],
    public_key_pem: bytes | None = None,
    leeway: int = DEFAULT_LEEWAY_SECONDS,
) -> InternalIdentity:
    """Verify `token` for this service, or raise `InternalTokenError`.

    `algorithms` is a literal list, `audience` is enforced by PyJWT, and every claim in
    `_REQUIRED_CLAIMS` must be present — a token without `exp` would otherwise verify
    forever.
    """
    if not issuers:
        raise ValueError("At least one acceptable issuer must be given.")

    key = public_key_pem if public_key_pem is not None else read_key_pem(PUBLIC_KEY_VAR)
    try:
        payload = jwt.decode(
            token,
            key,
            algorithms=[INTERNAL_JWT_ALGORITHM],
            audience=audience,
            leeway=leeway,
            options={"require": list(_REQUIRED_CLAIMS), "verify_exp": True, "verify_aud": True},
        )
    except jwt.PyJWTError as exc:
        raise InternalTokenError(str(exc)) from exc

    # Checked here rather than via PyJWT's `issuer=` so that several acceptable issuers
    # can be expressed; PyJWT only takes a single value.
    if payload.get("iss") not in set(issuers):
        raise InternalTokenError(f"Untrusted issuer: {payload.get('iss')!r}")

    try:
        user_id = int(payload["sub"])
    except (TypeError, ValueError) as exc:
        raise InternalTokenError("Token subject is not a user id.") from exc

    return InternalIdentity(
        user_id=user_id,
        email=payload.get("email") or "",
        is_admin=bool(payload.get("is_admin", False)),
    )


__all__ = [
    "AUD_CLASSIFICATION",
    "AUD_IDENTITY",
    "AUD_PEOPLE_TRACKING",
    "AUD_VIOLENS",
    "DEFAULT_INTERNAL_TOKEN_TTL_SECONDS",
    "DEFAULT_LEEWAY_SECONDS",
    "INTERNAL_JWT_ALGORITHM",
    "INTERNAL_TOKEN_HEADER",
    "ISSUER_GATEWAY",
    "ISSUER_VIOLENS",
    "InternalTokenError",
    "create_internal_token",
    "verify_internal_token",
]
