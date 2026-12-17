import asyncio

import pytest
from fastapi import HTTPException

import helpers.email_helper as email_helper


def run(coro):
    return asyncio.run(coro)


def test_send_registration_email_publishes_event(monkeypatch):
    published = []

    async def fake_publish(event_type, payload):
        event = {"event_type": event_type, **payload}
        published.append(event)
        return event

    monkeypatch.setattr(email_helper, "publish_email_event", fake_publish)

    event = run(email_helper.send_registration_email("user@example.com", "http://verify"))

    assert event["event_type"] == "user.registered"
    assert event["to_email"] == "user@example.com"
    assert event["verification_link"] == "http://verify"
    assert len(published) == 1


def test_send_reset_password_email_error(monkeypatch):
    async def fake_publish(_event_type, _payload):
        raise RuntimeError("rabbitmq down")

    monkeypatch.setattr(email_helper, "publish_email_event", fake_publish)

    with pytest.raises(HTTPException) as exc:
        run(email_helper.send_reset_password_email("user@example.com", "http://reset"))

    assert exc.value.status_code == 500


def test_send_dataset_approval_email(monkeypatch):
    published = []

    async def fake_publish(event_type, payload):
        event = {"event_type": event_type, **payload}
        published.append(event)
        return event

    monkeypatch.setattr(email_helper, "publish_email_event", fake_publish)

    event = run(email_helper.send_dataset_approval_mail("user@example.com", "dataset", "ok"))

    assert event["event_type"] == "dataset.approved"
    assert event["dataset_name"] == "dataset"
    assert len(published) == 1


def test_send_dataset_rejection_email(monkeypatch):
    published = []

    async def fake_publish(event_type, payload):
        event = {"event_type": event_type, **payload}
        published.append(event)
        return event

    monkeypatch.setattr(email_helper, "publish_email_event", fake_publish)

    event = run(email_helper.send_dataset_rejection_mail("user@example.com", "dataset", "no"))

    assert event["event_type"] == "dataset.rejected"
    assert event["comment"] == "no"
    assert len(published) == 1


def test_send_user_ban_email(monkeypatch):
    published = []

    async def fake_publish(event_type, payload):
        event = {"event_type": event_type, **payload}
        published.append(event)
        return event

    monkeypatch.setattr(email_helper, "publish_email_event", fake_publish)

    event = run(email_helper.send_user_ban_email("user@example.com", "reason"))

    assert event["event_type"] == "user.banned"
    assert event["reason"] == "reason"
    assert len(published) == 1
