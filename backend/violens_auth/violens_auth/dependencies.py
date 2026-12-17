"""FastAPI guards that verify the internal token a caller presents.

Each factory returns a closure, so the same guard works in both positions FastAPI
offers:

    @router.get("/x")
    async def x(identity: InternalIdentity = Depends(require_internal_auth())): ...

    router = APIRouter(dependencies=[Depends(require_internal_auth())])

The second form is the one that matters for default-deny: a router-level dependency
runs before the handler, so an endpoint added later is guarded whether or not its author
remembers to add a parameter.

401 and 403 are kept distinct: the SPA's HTTP interceptor redirects to the login page on
401, and must *not* do that for a 403 (the caller is authenticated, just not permitted).
"""

from collections.abc import Callable, Sequence

from fastapi import HTTPException, Request, WebSocket, WebSocketException, status

from violens_auth.claims import InternalIdentity
from violens_auth.env import get_env
from violens_auth.internal_jwt import (
    INTERNAL_TOKEN_HEADER,
    InternalTokenError,
    verify_internal_token,
)

#: Close code 1008 = "policy violation". Sent before `accept()`, which Starlette turns
#: into a rejected handshake rather than an accepted-then-closed socket.
WS_POLICY_VIOLATION = 1008


def _configured_audience(explicit: str | None) -> str:
    audience = explicit or (get_env("INTERNAL_JWT_AUDIENCE") or "").strip()
    if not audience:
        raise RuntimeError(
            "INTERNAL_JWT_AUDIENCE is not set. A service must know its own audience "
            "or it would accept tokens minted for a different service."
        )
    return audience


def _configured_issuers(explicit: Sequence[str] | None) -> tuple[str, ...]:
    if explicit:
        return tuple(explicit)
    raw = (get_env("INTERNAL_JWT_ISSUERS") or "").strip()
    issuers = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not issuers:
        raise RuntimeError(
            "INTERNAL_JWT_ISSUERS is not set. Accepting any issuer would let one "
            "service impersonate another."
        )
    return issuers


def _identity_from_token(
    token: str | None,
    *,
    admin: bool,
    audience: str | None,
    issuers: Sequence[str] | None,
) -> InternalIdentity:
    """Shared core. Raises `InternalTokenError` for 401 cases, `PermissionError` for 403."""
    if not token:
        raise InternalTokenError(f"Missing {INTERNAL_TOKEN_HEADER} header.")

    identity = verify_internal_token(
        token,
        audience=_configured_audience(audience),
        issuers=_configured_issuers(issuers),
    )

    if admin and not identity.is_admin:
        raise PermissionError("Caller does not have admin privileges.")

    return identity


def require_internal_auth(
    *,
    admin: bool = False,
    audience: str | None = None,
    issuers: Sequence[str] | None = None,
) -> Callable[[Request], InternalIdentity]:
    """Guard an HTTP route on a valid internal token addressed to this service."""

    def dependency(request: Request) -> InternalIdentity:
        try:
            return _identity_from_token(
                request.headers.get(INTERNAL_TOKEN_HEADER),
                admin=admin,
                audience=audience,
                issuers=issuers,
            )
        except InternalTokenError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated."
            ) from exc
        except PermissionError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="User does not have admin privileges",
            ) from exc

    return dependency


#: The gateway → violens hop. Same machinery as `require_internal_auth`; the separate
#: name documents that the token carries an end user's identity rather than only proving
#: which service is calling.
require_gateway_identity = require_internal_auth


def require_gateway_identity_ws(
    *,
    admin: bool = False,
    audience: str | None = None,
    issuers: Sequence[str] | None = None,
) -> Callable[[WebSocket], InternalIdentity]:
    """WebSocket twin of `require_gateway_identity`.

    `cookies.get_token_from_cookie` cannot be reused on a WebSocket route: it is
    annotated `Request`, and FastAPI resolves that annotation to decide whether the
    dependency is legal there. Raises `WebSocketException`, not `HTTPException`, so
    Starlette closes the handshake instead of trying to send an HTTP body.
    """

    def dependency(websocket: WebSocket) -> InternalIdentity:
        try:
            return _identity_from_token(
                websocket.headers.get(INTERNAL_TOKEN_HEADER),
                admin=admin,
                audience=audience,
                issuers=issuers,
            )
        except (InternalTokenError, PermissionError) as exc:
            raise WebSocketException(code=WS_POLICY_VIOLATION) from exc

    return dependency


__all__ = [
    "WS_POLICY_VIOLATION",
    "require_gateway_identity",
    "require_gateway_identity_ws",
    "require_internal_auth",
]
