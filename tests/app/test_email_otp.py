import json

import pytest

from src.app import email_otp


class ResendResponse:
    status = 201

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.mark.parametrize(
    ("sender", "expected_subject", "expected_body_text"),
    [
        (
            email_otp.send_verification_link_email,
            "Verify your DevMatch AI email",
            "verify your email address",
        ),
        (
            email_otp.send_password_reset_link_email,
            "Reset your DevMatch AI password",
            "reset your password",
        ),
    ],
)
def test_link_email_uses_resend_without_logging_token(
    monkeypatch,
    caplog,
    sender,
    expected_subject,
    expected_body_text,
):
    monkeypatch.setenv("RESEND_API_KEY", "test-only-resend-key")
    monkeypatch.setenv("RESEND_FROM_EMAIL", "noreply@example.test")
    captured = {}

    def capture_request(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return ResendResponse()

    monkeypatch.setattr(email_otp, "urlopen", capture_request)
    test_link = "https://devmatch.example.test/login#one-time-test-token"

    sender("user@example.test", test_link)

    request = captured["request"]
    payload = json.loads(request.data.decode("utf-8"))
    assert captured["timeout"] == 15
    assert request.full_url == email_otp.RESEND_API_URL
    assert payload["to"] == ["user@example.test"]
    assert payload["subject"] == expected_subject
    assert expected_body_text in payload["text"]
    assert test_link in payload["text"]
    assert "one-time-test-token" not in caplog.text


def test_legacy_otp_email_still_uses_resend_during_transition(monkeypatch):
    monkeypatch.setenv("RESEND_API_KEY", "test-only-resend-key")
    monkeypatch.setenv("RESEND_FROM_EMAIL", "noreply@example.test")
    captured = {}

    def capture_request(request, timeout):
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return ResendResponse()

    monkeypatch.setattr(email_otp, "urlopen", capture_request)
    email_otp.send_otp_email("user@example.test", "123456", "email_verification")

    assert captured["payload"]["subject"] == "Verify your DevMatch AI email"
    assert "123456" in captured["payload"]["text"]
