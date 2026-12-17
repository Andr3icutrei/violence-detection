from dataclasses import dataclass
from html import escape

from schemas import (
    DatasetApprovedPayload,
    DatasetRejectedPayload,
    EmailEventPayload,
    PasswordResetRequestedPayload,
    UserBannedPayload,
    UserRegisteredPayload,
)


@dataclass(frozen=True)
class RenderedEmail:
    to_email: str
    subject: str
    html_body: str


def _wrap_layout(title: str, content_html: str) -> str:
    return f"""
    <div style="font-family: Arial, 'Helvetica Neue', Helvetica, sans-serif; background-color: #f4f7f6; padding: 40px 20px;">
        <div style="max-width: 600px; margin: 0 auto; background-color: #ffffff; padding: 40px; border-radius: 8px; box-shadow: 0 4px 10px rgba(0,0,0,0.05);">
            <h2 style="color: #2c3e50; text-align: center; margin-bottom: 20px;">{title}</h2>
            {content_html}
            <hr style="border: 0; border-top: 1px solid #eeeeee; margin: 20px 0;">
            <p style="color: #95a5a6; font-size: 12px; text-align: center;">Best regards,<br><strong style="color: #7f8c8d;">The Violens Team</strong></p>
        </div>
    </div>
    """


def render_email(event: EmailEventPayload) -> RenderedEmail:
    if isinstance(event, UserRegisteredPayload):
        link = escape(event.verification_link, quote=True)
        body = _wrap_layout(
            "Welcome to Violens!",
            f"""
            <p style="color: #555555; font-size: 16px; line-height: 1.6;">Hi there,</p>
            <p style="color: #555555; font-size: 16px; line-height: 1.6;">We're thrilled to have you on board. To get started and fully activate your account, please verify your email address by clicking the button below:</p>
            <div style="text-align: center; margin: 35px 0;">
                <a href="{link}" style="background-color: #3498db; color: #ffffff; padding: 14px 28px; text-decoration: none; border-radius: 6px; font-size: 16px; font-weight: bold; display: inline-block;">Verify Email Address</a>
            </div>
            <p style="color: #7f8c8d; font-size: 14px; line-height: 1.5;">If you can't click the button, simply copy and paste this link into your browser's address bar:</p>
            <p style="color: #3498db; font-size: 14px; word-break: break-all; margin-bottom: 30px;">{link}</p>
            <p style="color: #95a5a6; font-size: 12px; text-align: center; line-height: 1.5;">If you did not create an account with us, please safely ignore this email.</p>
            """,
        )
        return RenderedEmail(
            to_email=str(event.to_email),
            subject="Welcome to Violens! Please verify your email",
            html_body=body,
        )

    if isinstance(event, PasswordResetRequestedPayload):
        link = escape(event.reset_password_link, quote=True)
        body = _wrap_layout(
            "Password Reset Request",
            f"""
            <p style="color: #555555; font-size: 16px; line-height: 1.6;">Hi there,</p>
            <p style="color: #555555; font-size: 16px; line-height: 1.6;">We received a request to reset your password. To proceed with resetting your password, please click the button below:</p>
            <div style="text-align: center; margin: 35px 0;">
                <a href="{link}" style="background-color: #3498db; color: #ffffff; padding: 14px 28px; text-decoration: none; border-radius: 6px; font-size: 16px; font-weight: bold; display: inline-block;">Reset Password</a>
            </div>
            <p style="color: #7f8c8d; font-size: 14px; line-height: 1.5;">If you can't click the button, simply copy and paste this link into your browser's address bar:</p>
            <p style="color: #3498db; font-size: 14px; word-break: break-all; margin-bottom: 30px;">{link}</p>
            <p style="color: #95a5a6; font-size: 12px; text-align: center; line-height: 1.5;">If you did not request a password reset, please safely ignore this email.</p>
            """,
        )
        return RenderedEmail(
            to_email=str(event.to_email),
            subject="Password Reset Request for Your Violens Account",
            html_body=body,
        )

    if isinstance(event, DatasetApprovedPayload):
        safe_name = escape(event.dataset_name)
        safe_comment = escape(event.comment)
        body = _wrap_layout(
            f'Approval confirmed: "{safe_name}"',
            f"""
            <p style="color: #555555; font-size: 16px; line-height: 1.6;">Hi there,</p>
            <p style="color: #555555; font-size: 16px; line-height: 1.6;">Good news! Your dataset "{safe_name}" has been reviewed and approved.</p>
            <p style="color: #555555; font-size: 16px; line-height: 1.6;">Reviewer notes are included below:</p>
            <div style="background-color: #ecf0f1; padding: 20px; border-radius: 6px; margin: 20px 0;">
                <p style="color: #555555; font-size: 14px; line-height: 1.5;">{safe_comment}</p>
            </div>
            <p style="color: #555555; font-size: 16px; line-height: 1.6;">Your dataset status is now <strong>approved</strong>.</p>
            """,
        )
        return RenderedEmail(
            to_email=str(event.to_email),
            subject=f"Dataset approved: '{event.dataset_name}'",
            html_body=body,
        )

    if isinstance(event, DatasetRejectedPayload):
        safe_name = escape(event.dataset_name)
        safe_comment = escape(event.comment)
        body = _wrap_layout(
            f'Rejection notice: "{safe_name}"',
            f"""
            <p style="color: #555555; font-size: 16px; line-height: 1.6;">Hi there,</p>
            <p style="color: #555555; font-size: 16px; line-height: 1.6;">Thank you for submitting your dataset. After review, "{safe_name}" has been rejected.</p>
            <p style="color: #555555; font-size: 16px; line-height: 1.6;">Please see the reviewer comments below for details:</p>
            <div style="background-color: #ecf0f1; padding: 20px; border-radius: 6px; margin: 20px 0;">
                <p style="color: #555555; font-size: 14px; line-height: 1.5;">{safe_comment}</p>
            </div>
            <p style="color: #555555; font-size: 16px; line-height: 1.6;">Your dataset status is now <strong>rejected</strong>.</p>
            """,
        )
        return RenderedEmail(
            to_email=str(event.to_email),
            subject=f"Dataset rejected: '{event.dataset_name}'",
            html_body=body,
        )

    if isinstance(event, UserBannedPayload):
        safe_reason = escape(event.reason)
        body = _wrap_layout(
            "Your Violens Account Has Been Banned",
            f"""
            <p style="color: #555555; font-size: 16px; line-height: 1.6;">Hi there,</p>
            <p style="color: #555555; font-size: 16px; line-height: 1.6;">We regret to inform you that your account on Violens has been banned due to the following reason:</p>
            <div style="background-color: #ecf0f1; padding: 20px; border-radius: 6px; margin: 20px 0;">
                <p style="color: #555555; font-size: 14px; line-height: 1.5;">{safe_reason}</p>
            </div>
            """,
        )
        return RenderedEmail(
            to_email=str(event.to_email),
            subject="Account Ban Notification from Violens",
            html_body=body,
        )

    raise ValueError(f"Unsupported email event type: {event}")
