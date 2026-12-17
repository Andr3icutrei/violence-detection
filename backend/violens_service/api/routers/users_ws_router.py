import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.params import Depends
from starlette.websockets import WebSocketState

from helpers.jwt_helper import verify_access_token
from helpers.redis_client import get_redis, publish_channel

logger = logging.getLogger("violens_service.users_ws")
USERS_CHANNEL = "violens:users_updated"

router = APIRouter(prefix="/users_ws", tags=["WebSocket"])


class UserUpdatedWs:
    def __init__(self) -> None:
        self._connections: Dict[WebSocket, int | None] = {}
        self._pubsub_task: asyncio.Task | None = None

    async def connect(self, websocket: WebSocket, user_id: int | None = None) -> None:
        await websocket.accept()
        self._connections[websocket] = user_id

    async def disconnect(self, websocket: WebSocket) -> None:
        self._connections.pop(websocket, None)

    async def _send_local(self, payload: dict[str, Any], target_user_id: int | None = None) -> None:
        disconnected: List[WebSocket] = []
        for connection, conn_user_id in list(self._connections.items()):
            if target_user_id is not None and conn_user_id != target_user_id:
                continue
            try:
                if connection.client_state == WebSocketState.CONNECTED:
                    await connection.send_json(payload)
                else:
                    disconnected.append(connection)
            except Exception:
                disconnected.append(connection)

        for connection in disconnected:
            await self.disconnect(connection)

    async def broadcast_user_updated(self, user_id: int) -> None:
        payload = {
            "type": "user_updated",
            "data": {
                "userId": user_id,
                "updatedAt": datetime.now(timezone.utc).isoformat(),
            },
        }
        envelope = {"payload": payload, "target_user_id": None}
        published = await publish_channel(USERS_CHANNEL, envelope)
        if not published or self._pubsub_task is None or self._pubsub_task.done():
            await self._send_local(payload)

    async def notify_inference_job_updated(self, user_id: int, job_id: str, job_status: str) -> None:
        payload = {
            "type": "inference_job_updated",
            "data": {
                "userId": user_id,
                "jobId": job_id,
                "status": job_status,
                "updatedAt": datetime.now(timezone.utc).isoformat(),
            },
        }
        envelope = {"payload": payload, "target_user_id": user_id}
        published = await publish_channel(USERS_CHANNEL, envelope)
        if not published or self._pubsub_task is None or self._pubsub_task.done():
            await self._send_local(payload, target_user_id=user_id)

    async def start_pubsub_listener(self) -> None:
        client = await get_redis()
        if client is None:
            return
        pubsub = client.pubsub()
        await pubsub.subscribe(USERS_CHANNEL)

        async def _listen() -> None:
            try:
                async for message in pubsub.listen():
                    if message.get("type") != "message":
                        continue
                    try:
                        envelope = json.loads(message["data"])
                        await self._send_local(
                            envelope["payload"],
                            target_user_id=envelope.get("target_user_id"),
                        )
                    except Exception as exc:
                        logger.warning("Failed to fan out user WS message: %s", exc)
            except asyncio.CancelledError:
                pass
            finally:
                try:
                    await pubsub.unsubscribe(USERS_CHANNEL)
                    await pubsub.aclose()
                except Exception:
                    pass

        self._pubsub_task = asyncio.create_task(_listen())

    async def stop_pubsub_listener(self) -> None:
        if self._pubsub_task and not self._pubsub_task.done():
            self._pubsub_task.cancel()
            try:
                await self._pubsub_task
            except asyncio.CancelledError:
                pass
        self._pubsub_task = None


_user_role_ws = UserUpdatedWs()


def get_users_updated() -> UserUpdatedWs:
    return _user_role_ws


@router.websocket("/user-updated")
async def user_role_updates_socket(websocket: WebSocket, user_role_ws: UserUpdatedWs = Depends(get_users_updated)):
    token = websocket.cookies.get("access_token")
    if not token:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    try:
        claims = verify_access_token(token)
        raw_sub = claims.get("sub")
        parsed_user_id = int(raw_sub) if raw_sub is not None else None
    except (HTTPException, TypeError, ValueError):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await user_role_ws.connect(websocket, user_id=parsed_user_id)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        await user_role_ws.disconnect(websocket)
    except Exception:
        await user_role_ws.disconnect(websocket)
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR)
