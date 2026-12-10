import hashlib
import time
from urllib.parse import urlsplit

import pytest

from src.app import auth_tokens, db, main
from tests.app.test_api import ASGITestClient


PUBLIC_BASE_URL = "https://devmatch.example.test"


class _CapturedMessages(list):
    def __repr__(self):
        return "<redacted captured email messages>"


@pytest.fixture
def link_mailer(monkeypatch):
    monkeypatch.setenv("DEVMATCH_PUBLIC_BASE_URL", PUBLIC_BASE_URL)
    monkeypatch.setattr(main.email_otp, "email_service_is_configured", lambda: True)
    verification_messages = _CapturedMessages()
    reset_messages = _CapturedMessages()
    monkeypatch.setattr(
        main.email_otp,
        "send_verification_link_email",
        lambda recipient, link: verification_messages.append((recipient, link)),
    )
    monkeypatch.setattr(
        main.email_otp,
        "send_password_reset_link_email",
        lambda recipient, link: reset_messages.append((recipient, link)),
    )
    return verification_messages, reset_messages


def _register(client, email, password="StrongPassword!42", headers=None):
    return client.post(
        "/api/auth/register",
        json={
            "name": "Test Member",
            "email": email,
            "password": password,
            "confirm_password": password,
        },
        headers=headers,
    )


def _insert_user(email, *, password="OriginalPassword!42", verified=1, admin=0):
    with db.connect() as connection:
        cursor = connection.execute(
            "INSERT INTO auth_users "
            "(name, email, password_hash, is_verified, is_admin, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                "Test Member",
                email,
                main._hash_password(password),
                verified,
                admin,
                "2025-01-01T00:00:00+00:00",
            ),
        )
        return int(cursor.lastrowid)


def _token_from_link(link, fragment_name):
    fragment = urlsplit(link).fragment
    prefix = f"{fragment_name}="
    assert fragment.startswith(prefix)
    return fragment[len(prefix):]


def test_registration_sends_canonical_link_and_preserves_pending_account(link_mailer):
    verification_messages, _ = link_mailer
    with ASGITestClient(main.app, authenticated=False) as client:
        response = _register(
            client,
            " Pending@Example.Test ",
            headers={"host": "attacker.example"},
        )
        first_token = _token_from_link(verification_messages[0][1], "verify-email")
        repeated = _register(client, "pending@example.test", "ReplacementPassword!43")
        replacement_token = _token_from_link(
            verification_messages[1][1],
            "verify-email",
        )
        with db.connect() as connection:
            user = connection.execute(
                "SELECT user_id, password_hash, is_verified, is_admin "
                "FROM auth_users WHERE email = ?",
                ("pending@example.test",),
            ).fetchone()
            user_count = connection.execute(
                "SELECT COUNT(*) FROM auth_users WHERE email = ?",
                ("pending@example.test",),
            ).fetchone()[0]
        other_user_id = _insert_user("other@example.test", verified=0)
        stale = client.post(
            "/api/auth/verify-email-link",
            json={"token": first_token},
            headers={"host": "attacker.example"},
        )
        verified = client.post(
            "/api/auth/verify-email-link",
            json={"token": replacement_token},
            headers={"host": "attacker.example"},
        )

    assert response.status_code == repeated.status_code == 202
    assert verification_messages[0][0] == "pending@example.test"
    assert verification_messages[0][1].startswith(PUBLIC_BASE_URL + "/login#verify-email=")
    assert first_token not in response.text
    assert user["is_verified"] == 0
    assert user["is_admin"] == 0
    assert main._password_matches("StrongPassword!42", user["password_hash"])
    assert not main._password_matches("ReplacementPassword!43", user["password_hash"])
    assert user_count == 1
    assert stale.status_code == 400
    assert verified.status_code == 200
    with db.connect() as connection:
        assert connection.execute(
            "SELECT is_verified FROM auth_users WHERE user_id = ?",
            (int(user["user_id"]),),
        ).fetchone()["is_verified"] == 1
        assert connection.execute(
            "SELECT is_verified FROM auth_users WHERE user_id = ?",
            (other_user_id,),
        ).fetchone()["is_verified"] == 0


@pytest.mark.parametrize("token_state", ["invalid", "expired", "wrong_purpose"])
def test_verification_route_rejects_invalid_expired_and_wrong_purpose_tokens(
    token_state,
):
    user_id = _insert_user("pending@example.test", verified=0)
    if token_state == "invalid":
        token = "not-a-valid-token"
    elif token_state == "wrong_purpose":
        token = auth_tokens.create_auth_token(user_id, "password_reset")
    else:
        token = auth_tokens.create_auth_token(user_id, "email_verification")
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with db.connect() as connection:
            connection.execute(
                "UPDATE auth_email_tokens SET expires_at = 0 WHERE token_digest = ?",
                (digest,),
            )

    with ASGITestClient(main.app, authenticated=False) as client:
        response = client.post("/api/auth/verify-email-link", json={"token": token})

    assert response.status_code == 400
    with db.connect() as connection:
        assert connection.execute(
            "SELECT is_verified FROM auth_users WHERE user_id = ?",
            (user_id,),
        ).fetchone()["is_verified"] == 0


def test_verification_link_is_single_use():
    user_id = _insert_user("pending@example.test", verified=0)
    token = auth_tokens.create_auth_token(user_id, "email_verification")

    with ASGITestClient(main.app, authenticated=False) as client:
        first = client.post("/api/auth/verify-email-link", json={"token": token})
        replay = client.post("/api/auth/verify-email-link", json={"token": token})

    assert first.status_code == 200
    assert replay.status_code == 400


def test_verification_token_consumption_rolls_back_if_user_is_missing():
    user_id = _insert_user("missing-user@example.test", verified=0)
    token = auth_tokens.create_auth_token(user_id, "email_verification")
    with db.connect() as connection:
        connection.execute("PRAGMA foreign_keys = OFF")
        connection.execute(
            "DELETE FROM auth_users WHERE user_id = ?",
            (user_id,),
        )

    with ASGITestClient(main.app, authenticated=False) as client:
        response = client.post(
            "/api/auth/verify-email-link",
            json={"token": token},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "This verification link is invalid or has expired."
    assert auth_tokens.consume_auth_token(token, "email_verification") == user_id


def test_forgot_password_is_generic_and_reset_link_updates_only_the_owner(link_mailer):
    _, reset_messages = link_mailer
    user_id = _insert_user("member@example.test")
    other_user_id = _insert_user("other@example.test")
    with ASGITestClient(main.app, authenticated=False) as client:
        existing = client.post(
            "/api/auth/forgot-password",
            json={"email": "member@example.test"},
        )
        missing = client.post(
            "/api/auth/forgot-password",
            json={"email": "missing@example.test"},
        )
        token = _token_from_link(reset_messages[0][1], "reset-password")
        reset = client.post(
            "/api/auth/reset-password-link",
            json={
                "token": token,
                "password": "NewStrongPassword!43",
                "confirm_password": "NewStrongPassword!43",
            },
        )
        replay = client.post(
            "/api/auth/reset-password-link",
            json={
                "token": token,
                "password": "AnotherStrongPassword!44",
                "confirm_password": "AnotherStrongPassword!44",
            },
        )

    assert existing.status_code == missing.status_code == 202
    assert existing.json() == missing.json()
    assert len(reset_messages) == 1
    assert reset_messages[0][0] == "member@example.test"
    assert reset_messages[0][1].startswith(PUBLIC_BASE_URL + "/login#reset-password=")
    assert token not in existing.text
    assert reset.status_code == 200
    assert replay.status_code == 400
    with db.connect() as connection:
        user = connection.execute(
            "SELECT password_hash FROM auth_users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        other_user = connection.execute(
            "SELECT password_hash FROM auth_users WHERE user_id = ?",
            (other_user_id,),
        ).fetchone()
    assert main._password_matches("NewStrongPassword!43", user["password_hash"])
    assert not main._password_matches("OriginalPassword!42", user["password_hash"])
    assert main._password_matches("OriginalPassword!42", other_user["password_hash"])


@pytest.mark.parametrize("token_state", ["invalid", "expired", "wrong_purpose"])
def test_password_reset_route_rejects_invalid_expired_and_wrong_purpose_tokens(token_state):
    user_id = _insert_user("member@example.test")
    if token_state == "invalid":
        token = "not-a-valid-token"
    elif token_state == "wrong_purpose":
        token = auth_tokens.create_auth_token(user_id, "email_verification")
    else:
        token = auth_tokens.create_auth_token(user_id, "password_reset")
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with db.connect() as connection:
            connection.execute(
                "UPDATE auth_email_tokens SET expires_at = 0 WHERE token_digest = ?",
                (digest,),
            )

    with ASGITestClient(main.app, authenticated=False) as client:
        response = client.post(
            "/api/auth/reset-password-link",
            json={
                "token": token,
                "password": "NewStrongPassword!43",
                "confirm_password": "NewStrongPassword!43",
            },
        )

    assert response.status_code == 400
    with db.connect() as connection:
        user = connection.execute(
            "SELECT password_hash FROM auth_users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    assert main._password_matches("OriginalPassword!42", user["password_hash"])


@pytest.mark.parametrize(
    "failure_type",
    [
        main.email_otp.EmailDeliveryFailed,
        main.email_otp.EmailServiceNotConfigured,
    ],
)
def test_failed_verification_delivery_invalidates_token(
    monkeypatch,
    link_mailer,
    failure_type,
):
    failed_tokens = []

    def fail_delivery(recipient, link):
        failed_tokens.append(_token_from_link(link, "verify-email"))
        raise failure_type()

    monkeypatch.setattr(
        main.email_otp,
        "send_verification_link_email",
        fail_delivery,
    )
    with ASGITestClient(main.app, authenticated=False) as client:
        response = _register(client, "failed-verification@example.test")

    assert response.status_code == 202
    assert len(failed_tokens) == 1
    with db.connect() as connection:
        token_row = connection.execute(
            "SELECT consumed_at FROM auth_email_tokens "
            "WHERE purpose = 'email_verification'",
        ).fetchone()
    assert token_row is not None
    assert token_row["consumed_at"] is not None
    with pytest.raises(auth_tokens.InvalidAuthToken):
        auth_tokens.consume_auth_token(failed_tokens[0], "email_verification")


@pytest.mark.parametrize(
    "failure_type",
    [
        main.email_otp.EmailDeliveryFailed,
        main.email_otp.EmailServiceNotConfigured,
    ],
)
def test_failed_password_reset_delivery_invalidates_token(
    monkeypatch,
    link_mailer,
    failure_type,
):
    user_id = _insert_user("failed-reset@example.test")
    failed_tokens = []

    def fail_delivery(recipient, link):
        failed_tokens.append(_token_from_link(link, "reset-password"))
        raise failure_type()

    monkeypatch.setattr(
        main.email_otp,
        "send_password_reset_link_email",
        fail_delivery,
    )
    with ASGITestClient(main.app, authenticated=False) as client:
        response = client.post(
            "/api/auth/forgot-password",
            json={"email": "failed-reset@example.test"},
        )

    assert response.status_code == 202
    assert len(failed_tokens) == 1
    with db.connect() as connection:
        token_row = connection.execute(
            "SELECT consumed_at FROM auth_email_tokens "
            "WHERE user_id = ? AND purpose = 'password_reset'",
            (user_id,),
        ).fetchone()
    assert token_row is not None
    assert token_row["consumed_at"] is not None
    with pytest.raises(auth_tokens.InvalidAuthToken):
        auth_tokens.consume_auth_token(failed_tokens[0], "password_reset")


def test_requesting_second_reset_link_invalidates_previous(link_mailer):
    _insert_user("replacement-reset@example.test")
    with ASGITestClient(main.app, authenticated=False) as client:
        first_response = client.post(
            "/api/auth/forgot-password",
            json={"email": "replacement-reset@example.test"},
        )
        second_response = client.post(
            "/api/auth/forgot-password",
            json={"email": "replacement-reset@example.test"},
        )

        assert first_response.status_code == 202
        assert second_response.status_code == 202
        reset_messages = link_mailer[1]
        previous = _token_from_link(reset_messages[0][1], "reset-password")
        replacement = _token_from_link(reset_messages[1][1], "reset-password")
        rejected = client.post(
            "/api/auth/reset-password-link",
            json={
                "token": previous,
                "password": "NewStrongPassword!43",
                "confirm_password": "NewStrongPassword!43",
            },
        )
        accepted = client.post(
            "/api/auth/reset-password-link",
            json={
                "token": replacement,
                "password": "NewStrongPassword!43",
                "confirm_password": "NewStrongPassword!43",
            },
        )

    assert rejected.status_code == 400
    assert accepted.status_code == 200


def test_successful_password_reset_invalidates_other_reset_tokens(link_mailer):
    user_id = _insert_user("other-reset-token@example.test")
    presented_token = auth_tokens.create_auth_token(user_id, "password_reset")
    other_token = "other-outstanding-reset-token"
    now = int(time.time())
    with db.connect() as connection:
        connection.execute(
            "INSERT INTO auth_email_tokens "
            "(user_id, purpose, token_digest, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                user_id,
                "password_reset",
                hashlib.sha256(other_token.encode("utf-8")).hexdigest(),
                now,
                now + 3600,
            ),
        )

    with ASGITestClient(main.app, authenticated=False) as client:
        response = client.post(
            "/api/auth/reset-password-link",
            json={
                "token": presented_token,
                "password": "NewStrongPassword!43",
                "confirm_password": "NewStrongPassword!43",
            },
        )

    assert response.status_code == 200
    with pytest.raises(auth_tokens.InvalidAuthToken):
        auth_tokens.consume_auth_token(other_token, "password_reset")


def test_forgot_password_link_requests_remain_ip_rate_limited(link_mailer):
    _insert_user("rate-limited-reset@example.test")
    with ASGITestClient(main.app, authenticated=False) as client:
        responses = [
            client.post(
                "/api/auth/forgot-password",
                json={"email": "rate-limited-reset@example.test"},
            )
            for _ in range(main.OTP_RATE_LIMIT)
        ]
        extra_response = client.post(
            "/api/auth/forgot-password",
            json={"email": "rate-limited-reset@example.test"},
        )

    assert all(response.status_code == 202 for response in responses)
    assert extra_response.status_code == 202
    assert len(link_mailer[1]) == main.OTP_RATE_LIMIT


def test_registration_verification_links_remain_ip_rate_limited(link_mailer):
    email = "rate-limited-verification@example.test"
    _insert_user(email, password="StrongPassword!42", verified=0)
    with ASGITestClient(main.app, authenticated=False) as client:
        responses = [
            _register(client, email)
            for _ in range(main.OTP_RATE_LIMIT)
        ]
        extra_response = _register(client, email)

    assert all(response.status_code == 202 for response in responses)
    assert extra_response.status_code == 202
    assert len(link_mailer[0]) == main.OTP_RATE_LIMIT


def test_password_reset_works_for_unverified_registered_account(link_mailer):
    _, reset_messages = link_mailer
    user_id = _insert_user("unverified-member@example.test", verified=0)
    with ASGITestClient(main.app, authenticated=False) as client:
        forgot = client.post(
            "/api/auth/forgot-password",
            json={"email": "unverified-member@example.test"},
        )
        token = _token_from_link(reset_messages[0][1], "reset-password")
        reset = client.post(
            "/api/auth/reset-password-link",
            json={
                "token": token,
                "password": "NewStrongPassword!43",
                "confirm_password": "NewStrongPassword!43",
            },
        )
        login_old = client.post(
            "/login",
            json={
                "email": "unverified-member@example.test",
                "password": "OriginalPassword!42",
            },
        )
        login_new = client.post(
            "/login",
            json={
                "email": "unverified-member@example.test",
                "password": "NewStrongPassword!43",
            },
        )

    assert forgot.status_code == 202
    assert reset.status_code == 200
    assert login_old.status_code == 401
    assert login_new.status_code == 200
    with db.connect() as connection:
        row = connection.execute(
            "SELECT is_admin FROM auth_users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    assert row["is_admin"] == 0
