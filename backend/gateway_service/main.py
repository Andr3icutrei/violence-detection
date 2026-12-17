import asyncio
import logging
import uuid

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
import httpx
import uvicorn
import websockets

from config import get_settings
from violens_auth.claims import InternalIdentity
from violens_auth.cookies import ACCESS_TOKEN_COOKIE_NAME
from violens_auth.internal_jwt import (
    AUD_IDENTITY,
    AUD_VIOLENS,
    INTERNAL_TOKEN_HEADER,
    ISSUER_GATEWAY,
    create_internal_token,
)
from violens_auth.jwt import verify_access_token

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("gateway_service")

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)

app = FastAPI(title="VIOLENS API Gateway")

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_allow_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Predicted-Label",
        "X-Confidence",
        "X-Predicted-Class-Probability",
        "X-Tracked-People-Count",
        "X-Request-Id",
    ],
)


def _resolve_upstream(path: str) -> tuple[str, str]:
    """Return (base_url, internal_jwt_audience) for the incoming request path."""
    settings = get_settings()
    clean = path.lstrip("/")
    if clean.startswith("internal/"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    if clean.startswith("identity/"):
        return settings.identity_service_url.rstrip("/"), AUD_IDENTITY
    return settings.violens_service_url.rstrip("/"), AUD_VIOLENS


def _mint_internal_header_if_authenticated(token: str | None, audience: str) -> str | None:
    if not token or not get_settings().mint_internal_jwt:
        return None
    try:
        claims = verify_access_token(token)
        sub = claims.get("sub")
        if sub is None:
            return None
        identity = InternalIdentity(
            user_id=int(sub),
            email=str(claims.get("email") or ""),
            is_admin=bool(claims.get("is_admin", False)),
        )
        return create_internal_token(identity, audience=audience, issuer=ISSUER_GATEWAY)
    except Exception as exc:
        logger.debug("Skipping internal JWT minting: %s", exc)
        return None


@app.get("/health")
def health():
    return {"status": "ok", "service": "gateway_service"}


async def _proxy_websocket(websocket: WebSocket, upstream_path: str) -> None:
    token = websocket.cookies.get(ACCESS_TOKEN_COOKIE_NAME)
    if not token:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    try:
        verify_access_token(token)
    except HTTPException:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    settings = get_settings()
    base_http = settings.violens_service_url.rstrip("/")
    base_ws = base_http.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
    upstream_url = f"{base_ws}/{upstream_path.lstrip('/')}"

    extra_headers = {"Cookie": f"{ACCESS_TOKEN_COOKIE_NAME}={token}"}
    internal_jwt = _mint_internal_header_if_authenticated(token, AUD_VIOLENS)
    if internal_jwt:
        extra_headers[INTERNAL_TOKEN_HEADER] = internal_jwt

    await websocket.accept()
    try:
        async with websockets.connect(upstream_url, additional_headers=extra_headers) as upstream_ws:
            async def client_to_upstream() -> None:
                while True:
                    text = await websocket.receive_text()
                    await upstream_ws.send(text)

            async def upstream_to_client() -> None:
                async for msg in upstream_ws:
                    if isinstance(msg, bytes):
                        await websocket.send_bytes(msg)
                    else:
                        await websocket.send_text(msg)

            done, pending = await asyncio.wait(
                [asyncio.create_task(client_to_upstream()), asyncio.create_task(upstream_to_client())],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            for task in done:
                task.exception()
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("WebSocket proxy error on %s: %s", upstream_path, exc)
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR)


@app.websocket("/datasets_ws/dataset_updated")
async def proxy_datasets_ws(websocket: WebSocket) -> None:
    await _proxy_websocket(websocket, "datasets_ws/dataset_updated")


@app.websocket("/users_ws/user-updated")
async def proxy_users_ws(websocket: WebSocket) -> None:
    await _proxy_websocket(websocket, "users_ws/user-updated")


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def proxy_http(full_path: str, request: Request) -> Response:
    base_url, audience = _resolve_upstream(full_path)
    target_path = full_path[len("identity/"):] if full_path.startswith("identity/") else full_path
    target_url = f"{base_url}/{target_path.lstrip('/')}"
    if request.url.query:
        target_url = f"{target_url}?{request.url.query}"

    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    outbound_headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in _HOP_BY_HOP_HEADERS and k.lower() != INTERNAL_TOKEN_HEADER.lower()
    }
    outbound_headers["X-Request-Id"] = request_id

    internal_jwt = _mint_internal_header_if_authenticated(
        request.cookies.get(ACCESS_TOKEN_COOKIE_NAME),
        audience,
    )
    if internal_jwt:
        outbound_headers[INTERNAL_TOKEN_HEADER] = internal_jwt

    body = await request.body()
    settings = get_settings()
    try:
        async with httpx.AsyncClient(
            verify=settings.internal_http_verify,
            timeout=settings.proxy_timeout_seconds,
        ) as client:
            upstream = await client.request(
                method=request.method,
                url=target_url,
                headers=outbound_headers,
                content=body,
            )
    except httpx.RequestError as exc:
        logger.error("Gateway upstream error (%s): %s", target_url, exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Upstream service unavailable.",
        ) from exc

    response = Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type"),
    )
    for key, value in upstream.headers.multi_items():
        if key.lower() not in _HOP_BY_HOP_HEADERS and key.lower() != "content-type":
            response.headers.append(key, value)
    response.headers["X-Request-Id"] = request_id
    return response


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
