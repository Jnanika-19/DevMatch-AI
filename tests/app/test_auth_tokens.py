import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from src.app import auth_tokens, db


@pytest.fixture
def token_database(tmp_path):
    path = tmp_path / "auth-tokens.sqlite"
    db.init_db(path)
    with db.connect(path) as connection:
        user_id = connection.execute(
            "INSERT INTO auth_users (name, email, password_hash, created_at) "
            "VALUES (?, ?, ?, ?)",
            ("Test user", "member@example.test", "test-hash", "2025-01-01T00:00:00+00:00"),
        ).lastrowid
    return path, user_id


@pytest.mark.parametrize(
    ("purpose", "ttl"),
    [
        ("email_verification", auth_tokens.EMAIL_VERIFICATION_TOKEN_TTL_SECONDS),
        ("password_reset", auth_tokens.PASSWORD_RESET_TOKEN_TTL_SECONDS),
    ],
)
def test_create_auth_token_stores_only_digest_and_expiry(token_database, purpose, ttl):
    path, user_id = token_database
    token = auth_tokens.create_auth_token(user_id, purpose, db_path=path)
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()

    with db.connect(path) as connection:
        rows = connection.execute(
            "SELECT token_digest, created_at, expires_at, consumed_at "
            "FROM auth_email_tokens WHERE user_id = ?",
            (user_id,),
        ).fetchall()

    assert len(token) >= 40
    assert len(rows) == 1
    assert rows[0]["token_digest"] == digest
    assert token not in rows[0]["token_digest"]
    assert rows[0]["expires_at"] - rows[0]["created_at"] == ttl
    assert rows[0]["consumed_at"] is None


def test_consume_auth_token_rejects_wrong_purpose_without_consuming(token_database):
    path, user_id = token_database
    token = auth_tokens.create_auth_token(user_id, "email_verification", db_path=path)

    with pytest.raises(auth_tokens.InvalidAuthToken):
        auth_tokens.consume_auth_token(token, "password_reset", db_path=path)

    assert auth_tokens.consume_auth_token(token, "email_verification", db_path=path) == user_id


def test_consume_auth_token_rejects_invalid_and_replayed_tokens(token_database):
    path, user_id = token_database
    token = auth_tokens.create_auth_token(user_id, "password_reset", db_path=path)

    with pytest.raises(auth_tokens.InvalidAuthToken):
        auth_tokens.consume_auth_token("not-a-valid-token", "password_reset", db_path=path)

    assert auth_tokens.consume_auth_token(token, "password_reset", db_path=path) == user_id
    with pytest.raises(auth_tokens.InvalidAuthToken):
        auth_tokens.consume_auth_token(token, "password_reset", db_path=path)


def test_consume_auth_token_rejects_expired_token(token_database, monkeypatch):
    path, user_id = token_database
    monkeypatch.setattr(auth_tokens.time, "time", lambda: 1_000)
    token = auth_tokens.create_auth_token(user_id, "email_verification", db_path=path)

    monkeypatch.setattr(
        auth_tokens.time,
        "time",
        lambda: 1_000 + auth_tokens.EMAIL_VERIFICATION_TOKEN_TTL_SECONDS,
    )
    with pytest.raises(auth_tokens.InvalidAuthToken):
        auth_tokens.consume_auth_token(token, "email_verification", db_path=path)


def test_concurrent_consumption_succeeds_only_once(token_database):
    path, user_id = token_database
    token = auth_tokens.create_auth_token(user_id, "password_reset", db_path=path)
    barrier = Barrier(2)

    def consume():
        barrier.wait()
        try:
            return auth_tokens.consume_auth_token(token, "password_reset", db_path=path)
        except auth_tokens.InvalidAuthToken:
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: consume(), range(2)))

    assert results.count(user_id) == 1
    assert results.count(None) == 1


def test_create_auth_token_propagates_unknown_user_foreign_key_failure(token_database):
    path, _ = token_database

    with pytest.raises(sqlite3.IntegrityError):
        auth_tokens.create_auth_token(99_999, "email_verification", db_path=path)


def test_create_auth_token_invalidates_previous_token_for_same_purpose(token_database):
    path, user_id = token_database
    previous = auth_tokens.create_auth_token(
        user_id,
        "password_reset",
        db_path=path,
    )
    replacement = auth_tokens.create_auth_token(
        user_id,
        "password_reset",
        db_path=path,
    )

    with pytest.raises(auth_tokens.InvalidAuthToken):
        auth_tokens.consume_auth_token(previous, "password_reset", db_path=path)
    assert auth_tokens.consume_auth_token(
        replacement,
        "password_reset",
        db_path=path,
    ) == user_id


def test_creating_token_does_not_invalidate_other_purpose(token_database):
    path, user_id = token_database
    verification = auth_tokens.create_auth_token(
        user_id,
        "email_verification",
        db_path=path,
    )
    reset = auth_tokens.create_auth_token(
        user_id,
        "password_reset",
        db_path=path,
    )

    assert auth_tokens.consume_auth_token(
        verification,
        "email_verification",
        db_path=path,
    ) == user_id
    assert auth_tokens.consume_auth_token(
        reset,
        "password_reset",
        db_path=path,
    ) == user_id
