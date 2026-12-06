import time

import pytest

from src.app import db, main
from tests.app.test_api import ASGITestClient


class CapturedOtpMessages(list[dict[str, str]]):
    def __repr__(self):
        return f"<{len(self)} OTP messages captured>"


@pytest.fixture
def otp_sender(monkeypatch):
    monkeypatch.setenv("DEVMATCH_SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("DEVMATCH_SMTP_PORT", "587")
    monkeypatch.setenv("DEVMATCH_EMAIL_FROM", "noreply@example.test")
    monkeypatch.delenv("DEVMATCH_SMTP_USERNAME", raising=False)
    monkeypatch.delenv("DEVMATCH_SMTP_PASSWORD", raising=False)
    sent = CapturedOtpMessages()

    def capture(recipient, code, purpose):
        sent.append({"recipient": recipient, "code": code, "purpose": purpose})

    monkeypatch.setattr(main.email_otp, "send_otp_email", capture)
    return sent


def register(client, email="new@example.test", password="StrongPassword!42"):
    return client.post("/api/auth/register", json={
        "name": "New User",
        "email": email,
        "password": password,
        "confirm_password": password,
    })


def insert_verified_user(email="member@example.test", password="OriginalPassword!42"):
    with db.connect() as connection:
        connection.execute(
            "INSERT INTO auth_users (name, email, password_hash, is_verified, is_admin, created_at) "
            "VALUES (?, ?, ?, 1, 0, ?)",
            ("Test Member", email, main._hash_password(password), "2025-01-01T00:00:00+00:00"),
        )


def test_registration_requires_email_verification_before_login(otp_sender):
    with ASGITestClient(main.app, authenticated=False) as client:
        response = register(client, email="  New@Example.Test  ")
        code = otp_sender[-1]["code"]
        duplicate_registration = register(
            client,
            email="new@example.test",
            password="ReplacementPassword!43",
        )
        with db.connect() as connection:
            user = connection.execute(
                "SELECT email, password_hash, is_verified FROM auth_users WHERE email = ?",
                ("new@example.test",),
            ).fetchone()
            user_count = connection.execute("SELECT COUNT(*) FROM auth_users").fetchone()[0]
        login_before_verify = client.post("/login", json={
            "email": " NEW@example.test ",
            "password": "StrongPassword!42",
        })
        verified = client.post("/api/auth/verify-email-otp", json={
            "email": " NEW@example.test ",
            "otp": code,
        })
        with db.connect() as connection:
            verified_user = connection.execute(
                "SELECT is_verified FROM auth_users WHERE email = ?",
                ("new@example.test",),
            ).fetchone()
        wrong_password = client.post("/login", json={
            "email": "new@example.test",
            "password": "WrongPassword!42",
        })
        wrong_password_created_session = client.session_cookie is not None
        login_after_verify = client.post("/login", json={
            "email": " NEW@example.test ",
            "password": "StrongPassword!42",
        })
        overview = client.get("/api/overview")

    assert response.status_code == 202
    assert duplicate_registration.status_code == 202
    assert len(otp_sender) == 1
    assert code not in response.text
    assert otp_sender[-1]["purpose"] == "email_verification"
    assert otp_sender[-1]["recipient"] == "new@example.test"
    assert len(code) == 6 and code.isdigit()
    assert user["email"] == "new@example.test"
    assert user["is_verified"] == 0
    assert main._password_matches("StrongPassword!42", user["password_hash"])
    assert not main._password_matches("ReplacementPassword!43", user["password_hash"])
    assert user_count == 1
    assert login_before_verify.status_code == 401
    assert verified.status_code == 200
    assert verified_user["is_verified"] == 1
    assert wrong_password.status_code == 401
    assert wrong_password.json() == {"detail": "Email or password is incorrect."}
    assert not wrong_password_created_session
    assert login_after_verify.status_code == 200
    assert overview.status_code == 200


def test_invalid_and_expired_verification_codes_are_rejected(otp_sender):
    with ASGITestClient(main.app, authenticated=False) as client:
        register(client)
        code = otp_sender[-1]["code"]
        invalid_code = "999999" if code != "999999" else "888888"
        invalid = client.post("/api/auth/verify-email-otp", json={
            "email": "new@example.test",
            "otp": invalid_code,
        })
        with db.connect() as connection:
            connection.execute(
                "UPDATE auth_otp_challenges SET expires_at = ? WHERE email = ?",
                (int(time.time()) - 1, "new@example.test"),
            )
        expired = client.post("/api/auth/verify-email-otp", json={
            "email": "new@example.test",
            "otp": code,
        })
    assert invalid.status_code == 400
    assert expired.status_code == 410


def test_fifth_incorrect_otp_attempt_invalidates_the_challenge(otp_sender):
    with ASGITestClient(main.app, authenticated=False) as client:
        register(client)
        actual_code = otp_sender[-1]["code"]
        invalid_code = "999999" if actual_code != "999999" else "888888"
        responses = [
            client.post("/api/auth/verify-email-otp", json={
                "email": "new@example.test",
                "otp": invalid_code,
            })
            for _ in range(main.OTP_MAX_ATTEMPTS)
        ]
    assert [response.status_code for response in responses] == [400, 400, 400, 400, 429]
    with db.connect() as connection:
        assert connection.execute(
            "SELECT 1 FROM auth_otp_challenges WHERE email = ?",
            ("new@example.test",),
        ).fetchone() is None


def test_resending_replaces_the_old_code(otp_sender):
    with ASGITestClient(main.app, authenticated=False) as client:
        register(client)
        old_code = otp_sender[-1]["code"]
        cooldown_response = client.post(
            "/api/auth/send-verification-otp",
            json={"email": "new@example.test"},
        )
        assert cooldown_response.status_code == 202
        assert len(otp_sender) == 1
        with db.connect() as connection:
            connection.execute(
                "UPDATE auth_otp_challenges SET last_sent_at = 0 WHERE email = ?",
                ("new@example.test",),
            )
        resend = client.post("/api/auth/send-verification-otp", json={"email": "new@example.test"})
        new_code = otp_sender[-1]["code"]
        old_result = client.post("/api/auth/verify-email-otp", json={
            "email": "new@example.test",
            "otp": old_code,
        })
        new_result = client.post("/api/auth/verify-email-otp", json={
            "email": "new@example.test",
            "otp": new_code,
        })
    assert resend.status_code == 202
    assert len(otp_sender) == 2
    assert old_result.status_code == 400
    assert new_result.status_code == 200


def test_registration_cannot_replace_pending_password_or_email_codes_to_known_accounts(otp_sender):
    with ASGITestClient(main.app, authenticated=False) as client:
        register(client, email="pending@example.test", password="InitialPassword!42")
        original_code = otp_sender[-1]["code"]
        with db.connect() as connection:
            original_hash = connection.execute(
                "SELECT password_hash FROM auth_users WHERE email = ?",
                ("pending@example.test",),
            ).fetchone()["password_hash"]
        repeated = register(client, email="pending@example.test", password="ReplacementPassword!43")
        with db.connect() as connection:
            pending_hash = connection.execute(
                "SELECT password_hash FROM auth_users WHERE email = ?",
                ("pending@example.test",),
            ).fetchone()["password_hash"]
        verified = client.post("/api/auth/verify-email-otp", json={
            "email": "pending@example.test",
            "otp": original_code,
        })

    insert_verified_user(email="verified@example.test")
    with ASGITestClient(main.app, authenticated=False) as client:
        existing_account_response = register(
            client,
            email="verified@example.test",
            password="AttemptedPassword!44",
        )
        arbitrary_resend = client.post(
            "/api/auth/send-verification-otp",
            json={"email": "unknown@example.test"},
        )
    assert repeated.status_code == 202
    assert original_hash == pending_hash
    assert verified.status_code == 200
    assert existing_account_response.status_code == 202
    assert arbitrary_resend.status_code == 202
    assert len(otp_sender) == 1


def test_forgot_password_is_generic_and_reset_changes_password(otp_sender):
    insert_verified_user()
    with ASGITestClient(main.app, authenticated=False) as client:
        existing = client.post("/api/auth/forgot-password", json={"email": "member@example.test"})
        code = otp_sender[-1]["code"]
        unknown = client.post("/api/auth/forgot-password", json={"email": "missing@example.test"})
        verified = client.post("/api/auth/verify-reset-otp", json={
            "email": "member@example.test",
            "otp": code,
        })
        reset = client.post("/api/auth/reset-password", json={
            "password": "NewStrongPassword!43",
            "confirm_password": "NewStrongPassword!43",
        })
        old_login = client.post("/login", json={
            "email": "member@example.test",
            "password": "OriginalPassword!42",
        })
        new_login = client.post("/login", json={
            "email": "member@example.test",
            "password": "NewStrongPassword!43",
        })

    assert existing.status_code == unknown.status_code == 202
    assert existing.json()["detail"] == unknown.json()["detail"]
    assert otp_sender[0]["purpose"] == "password_reset"
    assert code not in existing.text
    assert verified.status_code == 200
    assert reset.status_code == 200
    assert old_login.status_code == 401
    assert new_login.status_code == 200
    with db.connect() as connection:
        assert connection.execute(
            "SELECT 1 FROM auth_otp_challenges WHERE email = ?",
            ("member@example.test",),
        ).fetchone() is None


def test_otp_delivery_configuration_failure_does_not_claim_success(monkeypatch):
    monkeypatch.delenv("DEVMATCH_SMTP_HOST", raising=False)
    monkeypatch.delenv("DEVMATCH_EMAIL_FROM", raising=False)
    with ASGITestClient(main.app, authenticated=False) as client:
        response = register(client)
    assert response.status_code == 202
    assert "email delivery succeeds" in response.json()["detail"].casefold()


def test_per_ip_otp_limit_blocks_additional_challenges():
    now = int(time.time())
    with db.connect() as connection:
        for _ in range(main.OTP_RATE_LIMIT):
            main._record_otp_request(connection, "email_verification", "test-ip", now)
        with pytest.raises(main.HTTPException) as error:
            main._record_otp_request(connection, "email_verification", "test-ip", now)
    assert error.value.status_code == 429
