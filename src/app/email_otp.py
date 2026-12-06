"""Environment-configured SMTP delivery for one-time authentication codes."""

from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage


class EmailServiceNotConfigured(RuntimeError):
    pass


class EmailDeliveryFailed(RuntimeError):
    pass


def _smtp_settings() -> dict[str, object]:
    host = os.environ.get("DEVMATCH_SMTP_HOST", "").strip()
    sender = os.environ.get("DEVMATCH_EMAIL_FROM", "").strip()
    username = os.environ.get("DEVMATCH_SMTP_USERNAME", "").strip()
    password = os.environ.get("DEVMATCH_SMTP_PASSWORD", "")
    try:
        port = int(os.environ.get("DEVMATCH_SMTP_PORT", "587"))
    except ValueError:
        raise EmailServiceNotConfigured from None

    use_ssl_value = os.environ.get("DEVMATCH_SMTP_USE_SSL", "false").strip().lower()
    if use_ssl_value not in {"true", "false", "1", "0", "yes", "no"}:
        raise EmailServiceNotConfigured
    use_ssl = use_ssl_value in {"true", "1", "yes"}
    if (
        not host
        or not sender
        or not 1 <= port <= 65535
        or bool(username) != bool(password)
    ):
        raise EmailServiceNotConfigured
    return {
        "host": host,
        "port": port,
        "sender": sender,
        "username": username,
        "password": password,
        "use_ssl": use_ssl,
    }


def email_service_is_configured() -> bool:
    try:
        _smtp_settings()
    except EmailServiceNotConfigured:
        return False
    return True


def send_otp_email(recipient: str, code: str, purpose: str) -> None:
    settings = _smtp_settings()
    if purpose == "email_verification":
        subject = "Verify your DevMatch AI email"
        purpose_text = "verify your email address"
    elif purpose == "password_reset":
        subject = "Your DevMatch AI password reset code"
        purpose_text = "reset your password"
    else:
        raise ValueError("Unsupported OTP email purpose.")

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = str(settings["sender"])
    message["To"] = recipient
    message.set_content(
        f"Use this code to {purpose_text}: {code}\n\n"
        "The code expires in 8 minutes. If you did not request it, you can "
        "ignore this email."
    )

    try:
        if settings["use_ssl"]:
            with smtplib.SMTP_SSL(
                str(settings["host"]),
                int(settings["port"]),
                context=ssl.create_default_context(),
                timeout=15,
            ) as server:
                _send_message(server, message, settings)
        else:
            with smtplib.SMTP(
                str(settings["host"]),
                int(settings["port"]),
                timeout=15,
            ) as server:
                server.starttls(context=ssl.create_default_context())
                _send_message(server, message, settings)
    except (OSError, smtplib.SMTPException, ValueError) as error:
        raise EmailDeliveryFailed(type(error).__name__) from None


def _send_message(server: smtplib.SMTP, message: EmailMessage, settings: dict[str, object]) -> None:
    username = str(settings["username"])
    if username:
        server.login(username, str(settings["password"]))
    refused = server.send_message(message)
    if refused:
        raise smtplib.SMTPRecipientsRefused(refused)
