import asyncio
import json
import logging

import aio_pika
from aio_pika import DeliveryMode, ExchangeType, Message
from aio_pika.abc import AbstractIncomingMessage
from pydantic import TypeAdapter, ValidationError

from config import Settings
from schemas import EmailEventPayload
from sender import EmailSender
from templates import render_email

logger = logging.getLogger("notification_service.consumer")
_EVENT_ADAPTER: TypeAdapter[EmailEventPayload] = TypeAdapter(EmailEventPayload)


class NotificationConsumer:
    def __init__(self, settings: Settings, sender: EmailSender):
        self.settings = settings
        self.sender = sender
        self._connection: aio_pika.abc.AbstractRobustConnection | None = None
        self._channel: aio_pika.abc.AbstractChannel | None = None
        self._exchange: aio_pika.abc.AbstractExchange | None = None

    async def start(self) -> None:
        self._connection = await aio_pika.connect_robust(self.settings.rabbitmq_url)
        self._channel = await self._connection.channel()
        await self._channel.set_qos(prefetch_count=self.settings.rabbitmq_prefetch_count)

        dlx = await self._channel.declare_exchange(
            self.settings.rabbitmq_dlx_exchange,
            ExchangeType.DIRECT,
            durable=True,
        )
        dlq = await self._channel.declare_queue(
            self.settings.rabbitmq_dlq,
            durable=True,
        )
        await dlq.bind(dlx, routing_key=self.settings.rabbitmq_queue)

        self._exchange = await self._channel.declare_exchange(
            self.settings.rabbitmq_exchange,
            ExchangeType.TOPIC,
            durable=True,
        )
        queue = await self._channel.declare_queue(
            self.settings.rabbitmq_queue,
            durable=True,
            arguments={
                "x-dead-letter-exchange": self.settings.rabbitmq_dlx_exchange,
                "x-dead-letter-routing-key": self.settings.rabbitmq_queue,
            },
        )
        await queue.bind(self._exchange, routing_key="email.#")

        logger.info(
            "Listening on queue '%s' (exchange='%s', dlq='%s')",
            self.settings.rabbitmq_queue,
            self.settings.rabbitmq_exchange,
            self.settings.rabbitmq_dlq,
        )
        await queue.consume(self.handle_message)

    async def handle_message(self, message: AbstractIncomingMessage) -> None:
        headers = dict(message.headers or {})
        retry_count = int(headers.get("x-retry-count", 0))

        try:
            raw_payload = json.loads(message.body.decode("utf-8"))
            event = _EVENT_ADAPTER.validate_python(raw_payload)
        except (UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
            logger.error("Dropping malformed email event to DLQ: %s", exc)
            await message.reject(requeue=False)
            return

        try:
            rendered = render_email(event)
            await self.sender.send(rendered)
            await message.ack()
            logger.info("Sent %s email to %s", event.event_type, rendered.to_email)
        except Exception as exc:
            if retry_count < self.settings.rabbitmq_max_retries and self._exchange is not None:
                next_retry = retry_count + 1
                delay = self.settings.rabbitmq_retry_delay_seconds * next_retry
                logger.warning(
                    "SMTP delivery failed for %s (%s); retry %d/%d in %.1fs",
                    event.event_type,
                    exc,
                    next_retry,
                    self.settings.rabbitmq_max_retries,
                    delay,
                )
                await asyncio.sleep(delay)
                headers["x-retry-count"] = next_retry
                retry_msg = Message(
                    body=message.body,
                    content_type=message.content_type or "application/json",
                    delivery_mode=DeliveryMode.PERSISTENT,
                    headers=headers,
                )
                routing_key = message.routing_key or f"email.{event.event_type}"
                await self._exchange.publish(retry_msg, routing_key=routing_key)
                await message.ack()
            else:
                logger.exception(
                    "Exhausted retries (%d) for %s email to %s; routing to DLQ",
                    retry_count,
                    event.event_type,
                    event.to_email,
                )
                await message.reject(requeue=False)

    async def close(self) -> None:
        if self._connection and not self._connection.is_closed:
            await self._connection.close()
