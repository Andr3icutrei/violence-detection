import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from starlette.websockets import WebSocketState

from api.dependencies import rate_limiter
from api.routers import datasets_ws_router, users_ws_router


def run(coro):
    return asyncio.run(coro)


class FakeRedis:
    def __init__(self):
        self.counts = {}

    async def incr(self, key: str) -> int:
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    async def expire(self, _key: str, _ttl: int) -> None:
        return None

    async def ttl(self, _key: str) -> int:
        return 42


class FakeWebSocket:
    def __init__(self):
        self.client_state = WebSocketState.CONNECTED
        self.accept = AsyncMock()
        self.send_json = AsyncMock()


def test_rate_limiter_enforces_429(monkeypatch):
    fake_redis = FakeRedis()
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setattr(rate_limiter, "get_redis", AsyncMock(return_value=fake_redis))

    dep = rate_limiter.rate_limit("login_test", max_requests=2, window_seconds=60)
    req = SimpleNamespace(headers={}, client=SimpleNamespace(host="127.0.0.1"))

    run(dep(req))
    run(dep(req))

    with pytest.raises(HTTPException) as exc:
        run(dep(req))

    assert exc.value.status_code == 429
    assert exc.value.headers["Retry-After"] == "42"


def test_datasets_ws_falls_back_to_local_when_redis_unavailable(monkeypatch):
    monkeypatch.setattr(datasets_ws_router, "publish_channel", AsyncMock(return_value=False))
    ws = FakeWebSocket()
    manager = datasets_ws_router.DatasetUpdatedWs()

    run(manager.connect(ws))
    run(manager.broadcast_dataset_updated(99))

    ws.send_json.assert_awaited_once()
    sent_payload = ws.send_json.await_args.args[0]
    assert sent_payload["type"] == "dataset_updated"
    assert sent_payload["data"]["datasetId"] == 99


def test_users_ws_targeted_inference_job_notification(monkeypatch):
    monkeypatch.setattr(users_ws_router, "publish_channel", AsyncMock(return_value=False))
    ws_user1 = FakeWebSocket()
    ws_user2 = FakeWebSocket()
    manager = users_ws_router.UserUpdatedWs()

    run(manager.connect(ws_user1, user_id=1))
    run(manager.connect(ws_user2, user_id=2))
    run(manager.notify_inference_job_updated(user_id=1, job_id="job-123", job_status="COMPLETED"))

    ws_user1.send_json.assert_awaited_once()
    ws_user2.send_json.assert_not_awaited()
    payload = ws_user1.send_json.await_args.args[0]
    assert payload["type"] == "inference_job_updated"
    assert payload["data"]["jobId"] == "job-123"
