import logging
from typing import Callable

from fastapi import HTTPException, Request, status

from core.config import get_settings
from helpers.redis_client import get_redis

logger = logging.getLogger("violens_service.rate_limiter")


def _client_identifier(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def rate_limit(
    scope: str,
    max_requests: int | None = None,
    window_seconds: int | None = None,
) -> Callable:
    async def _dependency(request: Request) -> None:
        settings = get_settings()
        if not settings.rate_limit_enabled:
            return

        limit = max_requests if max_requests is not None else settings.auth_rate_limit_requests
        window = window_seconds if window_seconds is not None else settings.auth_rate_limit_window_seconds
        client = await get_redis()
        if client is None:
            return

        key = f"rl:{scope}:{_client_identifier(request)}"
        try:
            count = await client.incr(key)
            if count == 1:
                await client.expire(key, window)
            if count > limit:
                ttl = await client.ttl(key)
                retry_after = max(int(ttl), 1) if ttl and ttl > 0 else window
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Too many requests. Please try again later.",
                    headers={"Retry-After": str(retry_after)},
                )
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("Rate limiter skipped due to Redis error (%s): %s", scope, exc)

    return _dependency
