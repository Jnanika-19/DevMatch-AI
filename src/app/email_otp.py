
"""Resend HTTPS delivery for authentication email."""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class EmailServiceNotConfigured(RuntimeError):
    pass


class EmailDeliveryFailed(RuntimeError):
    pass


RESEND_API_URL = "https://api.resend.com/emails"


def _resend_settings() -> dict[str, str]:
    api_key = os.environ.get("RESEND_API_KEY", "").strip()
    sender = os.environ.get(
        "RESEND_FROM_EMAIL", "onboarding@resend.dev"
    ).strip()

    if not api_key or not sender:
        raise EmailServiceNotConfigured

    return {"api_key": api_key, "sender": sender}


def email_service_is_configured() -> bool:
    try:
        _resend_settings()
    except EmailServiceNotConfigured:
        return False
    return True


def _send_email(recipient: str, subject: str, text_body: str) -> None:
    settings = _resend_settings()
    payload = {
        "from": settings["sender"],
        "to": [recipient],
        "subject": subject,
        "text": text_body,
    }

    request = Request(
        RESEND_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {settings['api_key']}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=15) as response:
            if response.status not in (200, 201):
                raise EmailDeliveryFailed(
                    f"Resend returned HTTP {response.status}"
                )

    except HTTPError as error:
        raise EmailDeliveryFailed(
            f"Resend returned HTTP {error.code}"
        ) from None
    except (URLError, TimeoutError, OSError, ValueError) as error:
        raise EmailDeliveryFailed(type(error).__name__) from None


def send_verification_link_email(recipient: str, verification_url: str) -> None:
    subject = "Verify your DevMatch AI email"
    text_body = (
        "Use this one-time link to verify your email address:\n\n"
        f"{verification_url}\n\n"
        "The link expires in 24 hours. If you did not create an account, "
        "you can ignore this email."
    )
    _send_email(recipient, subject, text_body)


def send_password_reset_link_email(recipient: str, reset_url: str) -> None:
    subject = "Reset your DevMatch AI password"
    text_body = (
        "Use this one-time link to reset your password:\n\n"
        f"{reset_url}\n\n"
        "The link expires in 30 minutes. If you did not request a reset, "
        "you can ignore this email."
    )
    _send_email(recipient, subject, text_body)


def send_otp_email(recipient: str, code: str, purpose: str) -> None:
    if purpose == "email_verification":
        subject = "Verify your DevMatch AI email"
        purpose_text = "verify your email address"
    elif purpose == "password_reset":
        subject = "Your DevMatch AI password reset code"
        purpose_text = "reset your password"
    else:
        raise ValueError("Unsupported OTP email purpose.")

    text_body = (
        f"Use this code to {purpose_text}: {code}\n\n"
        "The code expires in 8 minutes. If you did not request it, "
        "you can ignore this email."
    )
    _send_email(recipient, subject, text_body)
