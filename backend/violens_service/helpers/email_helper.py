from typing import Any

from fastapi import HTTPException, status

from helpers.rabbitmq_publisher import publish_email_event


async def _publish_or_500(event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        return await publish_email_event(event_type, payload)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to enqueue {event_type} email event.",
        ) from exc


async def send_registration_email(
    to_email: str,
    verification_link: str,
    conf: Any = None,
) -> dict[str, Any]:
    return await _publish_or_500(
        "user.registered",
        {
            "to_email": to_email,
            "verification_link": verification_link,
        },
    )


async def send_reset_password_email(
    to_email: str,
    reset_password_link: str,
    conf: Any = None,
) -> dict[str, Any]:
    return await _publish_or_500(
        "user.password_reset_requested",
        {
            "to_email": to_email,
            "reset_password_link": reset_password_link,
        },
    )


async def send_dataset_approval_mail(
    to_email: str,
    dataset_name: str,
    comment: str,
    conf: Any = None,
) -> dict[str, Any]:
    return await _publish_or_500(
        "dataset.approved",
        {
            "to_email": to_email,
            "dataset_name": dataset_name,
            "comment": comment,
        },
    )


async def send_dataset_rejection_mail(
    to_email: str,
    dataset_name: str,
    comment: str,
    conf: Any = None,
) -> dict[str, Any]:
    return await _publish_or_500(
        "dataset.rejected",
        {
            "to_email": to_email,
            "dataset_name": dataset_name,
            "comment": comment,
        },
    )


async def send_user_ban_email(
    to_email: str,
    reason: str,
    conf: Any = None,
) -> dict[str, Any]:
    return await _publish_or_500(
        "user.banned",
        {
            "to_email": to_email,
            "reason": reason,
        },
    )
