import json
import logging
from typing import Any

import redis.asyncio as aioredis

from core.config import get_settings

logger = logging.getLogger("violens_service.redis")

_redis_client: aioredis.Redis | None = None


async def get_redis() -> aioredis.Redis | None:
    global _redis_client
    settings = get_settings()
    if not settings.redis_url:
        return None
    if _redis_client is None:
        _redis_client = aioredis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
        )
    return _redis_client


async def publish_channel(channel: str, payload: dict[str, Any]) -> bool:
    client = await get_redis()
    if client is None:
        return False
    try:
        await client.publish(channel, json.dumps(payload))
        return True
    except Exception as exc:
        logger.warning("Redis publish to '%s' failed; falling back to local broadcast: %s", channel, exc)
        return False


async def close_redis() -> None:
    global _redis_client
    if _redis_client is not None:
        try:
            await _redis_client.aclose()
        except Exception:
            pass
        _redis_client = None
