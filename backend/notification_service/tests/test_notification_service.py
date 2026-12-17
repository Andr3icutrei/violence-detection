import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

_SERVICE_DIR = Path(__file__).resolve().parents[1]
if str(_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICE_DIR))

from config import Settings  # noqa: E402
from consumer import NotificationConsumer  # noqa: E402
from schemas import DatasetApprovedPayload, UserBannedPayload, UserRegisteredPayload  # noqa: E402
from templates import render_email  # noqa: E402


class FakeIncomingMessage:
    def __init__(self, body: bytes, routing_key: str = "email.user.registered", headers=None):
        self.body = body
        self.routing_key = routing_key
        self.content_type = "application/json"
        self.headers = headers or {}
        self.ack = AsyncMock()
        self.reject = AsyncMock()


def test_render_email_escapes_html():
    event = DatasetApprovedPayload(
        event_type="dataset.approved",
        to_email="user@example.com",
        dataset_name="<script>alert(1)</script>",
        comment="<b>nice</b>",
    )
    rendered = render_email(event)
    assert "<script>" not in rendered.html_body
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered.html_body
    assert "&lt;b&gt;nice&lt;/b&gt;" in rendered.html_body


def test_consumer_acks_valid_message():
    sender = AsyncMock()
    consumer = NotificationConsumer(Settings(rabbitmq_retry_delay_seconds=0), sender)
    payload = UserRegisteredPayload(
        event_type="user.registered",
        to_email="user@example.com",
        verification_link="https://localhost:4200/verify?token=abc",
    ).model_dump_json().encode("utf-8")
    msg = FakeIncomingMessage(payload)

    asyncio.run(consumer.handle_message(msg))

    sender.send.assert_awaited_once()
    msg.ack.assert_awaited_once()
    msg.reject.assert_not_awaited()


def test_consumer_rejects_malformed_json_to_dlq():
    sender = AsyncMock()
    consumer = NotificationConsumer(Settings(rabbitmq_retry_delay_seconds=0), sender)
    msg = FakeIncomingMessage(b"{not-valid-json")

    asyncio.run(consumer.handle_message(msg))

    sender.send.assert_not_awaited()
    msg.reject.assert_awaited_once_with(requeue=False)
    msg.ack.assert_not_awaited()


def test_consumer_retries_then_dead_letters_on_smtp_failure():
    sender = AsyncMock()
    sender.send.side_effect = RuntimeError("SMTP unavailable")
    consumer = NotificationConsumer(
        Settings(rabbitmq_max_retries=2, rabbitmq_retry_delay_seconds=0),
        sender,
    )
    consumer._exchange = AsyncMock()

    payload = UserBannedPayload(
        event_type="user.banned",
        to_email="user@example.com",
        reason="spam",
    ).model_dump_json().encode("utf-8")

    # Attempt 0 -> republished with x-retry-count=1 and acked
    msg0 = FakeIncomingMessage(payload, routing_key="email.user.banned", headers={})
    asyncio.run(consumer.handle_message(msg0))
    consumer._exchange.publish.assert_awaited_once()
    republished_msg = consumer._exchange.publish.await_args.args[0]
    assert republished_msg.headers["x-retry-count"] == 1
    msg0.ack.assert_awaited_once()

    # Attempt 2 (exhausted) -> rejected to DLQ
    msg_final = FakeIncomingMessage(payload, routing_key="email.user.banned", headers={"x-retry-count": 2})
    asyncio.run(consumer.handle_message(msg_final))
    msg_final.reject.assert_awaited_once_with(requeue=False)
