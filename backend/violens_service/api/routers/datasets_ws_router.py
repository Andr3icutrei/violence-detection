import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, List

from fastapi import APIRouter, Depends, HTTPException
from starlette import status
from starlette.websockets import WebSocket, WebSocketState, WebSocketDisconnect

from helpers.jwt_helper import verify_access_token
from helpers.redis_client import get_redis, publish_channel

logger = logging.getLogger("violens_service.datasets_ws")
DATASETS_CHANNEL = "violens:datasets_updated"

router = APIRouter(prefix="/datasets_ws", tags=["Datasets WebSocket"])


class DatasetUpdatedWs:
    def __init__(self) -> None:
        self._connections: List[WebSocket] = []
        self._pubsub_task: asyncio.Task | None = None

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.append(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self._connections:
            self._connections.remove(websocket)

    async def _send_local(self, payload: dict[str, Any]) -> None:
        disconnected: List[WebSocket] = []
        for connection in list(self._connections):
            try:
                if connection.client_state == WebSocketState.CONNECTED:
                    await connection.send_json(payload)
                else:
                    disconnected.append(connection)
            except Exception:
                disconnected.append(connection)

        for connection in disconnected:
            await self.disconnect(connection)

    async def broadcast_dataset_updated(self, dataset_id: int) -> None:
        payload = {
            "type": "dataset_updated",
            "data": {
                "datasetId": dataset_id,
                "updatedAt": datetime.now(timezone.utc).isoformat(),
            },
        }
        published = await publish_channel(DATASETS_CHANNEL, payload)
        if not published or self._pubsub_task is None or self._pubsub_task.done():
            await self._send_local(payload)

    async def start_pubsub_listener(self) -> None:
        client = await get_redis()
        if client is None:
            return
        pubsub = client.pubsub()
        await pubsub.subscribe(DATASETS_CHANNEL)

        async def _listen() -> None:
            try:
                async for message in pubsub.listen():
                    if message.get("type") != "message":
                        continue
                    try:
                        payload = json.loads(message["data"])
                        await self._send_local(payload)
                    except Exception as exc:
                        logger.warning("Failed to fan out dataset WS message: %s", exc)
            except asyncio.CancelledError:
                pass
            finally:
                try:
                    await pubsub.unsubscribe(DATASETS_CHANNEL)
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


_dataset_updated_ws: DatasetUpdatedWs = DatasetUpdatedWs()


def get_datasets_updated() -> DatasetUpdatedWs:
    return _dataset_updated_ws


@router.websocket("/dataset_updated")
async def dataset_updated(websocket: WebSocket, dataset_updates_ws: DatasetUpdatedWs = Depends(get_datasets_updated)):
    token = websocket.cookies.get("access_token")
    if not token:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    try:
        verify_access_token(token)
    except HTTPException:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await dataset_updates_ws.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        await dataset_updates_ws.disconnect(websocket)
    except Exception:
        await dataset_updates_ws.disconnect(websocket)
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR)
