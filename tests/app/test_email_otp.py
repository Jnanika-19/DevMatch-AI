from src.app import email_otp


class SMTPStub:
    def __init__(self):
        self.message = None
        self.started_tls = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def starttls(self, context):
        self.started_tls = context is not None

    def login(self, username, password):
        self.credentials = (username, password)

    def send_message(self, message):
        self.message = message
        return {}


def test_send_otp_email_uses_configured_smtp_without_logging_code(monkeypatch, caplog):
    monkeypatch.setenv("DEVMATCH_SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("DEVMATCH_SMTP_PORT", "587")
    monkeypatch.setenv("DEVMATCH_SMTP_USERNAME", "smtp-user")
    monkeypatch.setenv("DEVMATCH_SMTP_PASSWORD", "test-only-password")
    monkeypatch.setenv("DEVMATCH_SMTP_USE_SSL", "false")
    monkeypatch.setenv("DEVMATCH_EMAIL_FROM", "noreply@example.test")
    smtp = SMTPStub()
    monkeypatch.setattr(email_otp.smtplib, "SMTP", lambda *args, **kwargs: smtp)

    email_otp.send_otp_email("user@example.test", "123456", "email_verification")

    assert smtp.started_tls
    assert smtp.credentials == ("smtp-user", "test-only-password")
    assert smtp.message["To"] == "user@example.test"
    assert "123456" in smtp.message.get_content()
    assert "Verify your DevMatch AI email" == smtp.message["Subject"]
    assert "123456" not in caplog.text
