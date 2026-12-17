import asyncio
import json
import logging
from typing import Any

import aio_pika
from aio_pika import DeliveryMode, ExchangeType, Message

from core.config import get_settings

logger = logging.getLogger("violens_service.rabbitmq")


class RabbitMQPublisher:
    def __init__(self) -> None:
        self._connection: aio_pika.abc.AbstractRobustConnection | None = None
        self._channel: aio_pika.abc.AbstractChannel | None = None
        self._exchange: aio_pika.abc.AbstractExchange | None = None
        self._lock = asyncio.Lock()

    async def _ensure_exchange(self) -> aio_pika.abc.AbstractExchange:
        if self._exchange is not None and self._connection and not self._connection.is_closed:
            return self._exchange
        async with self._lock:
            if self._exchange is not None and self._connection and not self._connection.is_closed:
                return self._exchange
            settings = get_settings()
            self._connection = await aio_pika.connect_robust(settings.rabbitmq_url)
            self._channel = await self._connection.channel()
            self._exchange = await self._channel.declare_exchange(
                settings.rabbitmq_exchange,
                ExchangeType.TOPIC,
                durable=True,
            )
            return self._exchange

    async def publish(self, routing_key: str, payload: dict[str, Any]) -> None:
        exchange = await self._ensure_exchange()
        body = json.dumps(payload).encode("utf-8")
        message = Message(
            body=body,
            content_type="application/json",
            delivery_mode=DeliveryMode.PERSISTENT,
        )
        await exchange.publish(message, routing_key=routing_key)
        logger.debug("Published RabbitMQ event '%s'", routing_key)

    async def close(self) -> None:
        if self._connection and not self._connection.is_closed:
            await self._connection.close()
        self._connection = None
        self._channel = None
        self._exchange = None


_publisher = RabbitMQPublisher()


async def publish_email_event(event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    event = {"event_type": event_type, **payload}
    await _publisher.publish(routing_key=f"email.{event_type}", payload=event)
    return event


async def publish_inference_job(routing_key: str, payload: dict[str, Any]) -> dict[str, Any]:
    await _publisher.publish(routing_key=routing_key, payload=payload)
    return payload


async def publish_dataset_event(routing_key: str, payload: dict[str, Any]) -> dict[str, Any]:
    await _publisher.publish(routing_key=routing_key, payload=payload)
    return payload


async def close_rabbitmq_publisher() -> None:
    await _publisher.close()
