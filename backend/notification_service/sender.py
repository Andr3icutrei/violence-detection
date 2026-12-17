from email.message import EmailMessage
from typing import Protocol

import aiosmtplib

from config import Settings
from templates import RenderedEmail


class EmailSender(Protocol):
    async def send(self, email: RenderedEmail) -> None: ...


class SmtpEmailSender:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def send(self, email: RenderedEmail) -> None:
        if not self.settings.effective_mail_from:
            raise RuntimeError("MAIL_USERNAME or MAIL_FROM must be configured.")

        message = EmailMessage()
        message["From"] = self.settings.effective_mail_from
        message["To"] = email.to_email
        message["Subject"] = email.subject
        message.set_content("This email requires an HTML-capable mail client.")
        message.add_alternative(email.html_body, subtype="html")

        await aiosmtplib.send(
            message,
            hostname=self.settings.mail_server,
            port=self.settings.mail_port,
            username=self.settings.mail_username or None,
            password=self.settings.mail_password or None,
            start_tls=self.settings.mail_starttls,
            use_tls=self.settings.mail_ssl_tls,
            timeout=self.settings.mail_timeout_seconds,
        )
