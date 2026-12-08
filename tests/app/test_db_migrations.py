import sqlite3

import pytest

from src.app import db


def _create_legacy_database(path):
    with db.connect(path) as connection:
        connection.executescript(db.SCHEMA)
        connection.executemany(
            "INSERT INTO auth_users "
            "(name, email, password_hash, is_verified, is_admin, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    "Verified member",
                    "verified@example.test",
                    "existing-password-hash-verified",
                    1,
                    0,
                    "2025-01-01T00:00:00+00:00",
                ),
                (
                    "Pending member",
                    "pending@example.test",
                    "existing-password-hash-pending",
                    0,
                    0,
                    "2025-01-02T00:00:00+00:00",
                ),
                (
                    "Workspace administrator",
                    "admin@example.test",
                    "existing-admin-password-hash",
                    1,
                    1,
                    "2025-01-03T00:00:00+00:00",
                ),
            ],
        )
        connection.execute(
            "INSERT INTO auth_otp_challenges "
            "(email, purpose, otp_hash, created_at, expires_at, attempts, last_sent_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("pending@example.test", "email_verification", "existing-otp-digest", 1, 2, 0, 1),
        )


def _user_snapshot(path):
    with db.connect(path) as connection:
        return [
            tuple(row)
            for row in connection.execute(
                "SELECT user_id, name, email, password_hash, is_verified, is_admin, created_at "
                "FROM auth_users ORDER BY user_id"
            )
        ]


def test_init_db_adds_email_token_schema_idempotently_without_changing_users(tmp_path):
    path = tmp_path / "existing-auth.sqlite"
    _create_legacy_database(path)
    original_users = _user_snapshot(path)

    db.init_db(path)
    db.init_db(path)

    with db.connect(path) as connection:
        table = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'auth_email_tokens'"
        ).fetchone()
        columns = {
            row["name"]: row for row in connection.execute("PRAGMA table_info(auth_email_tokens)")
        }
        foreign_keys = connection.execute(
            "PRAGMA foreign_key_list(auth_email_tokens)"
        ).fetchall()
        indexes = {
            row["name"]
            for row in connection.execute("PRAGMA index_list(auth_email_tokens)")
        }
        otp_challenge = connection.execute(
            "SELECT otp_hash FROM auth_otp_challenges WHERE email = ?",
            ("pending@example.test",),
        ).fetchone()

    assert table is not None
    assert {
        "token_id",
        "user_id",
        "purpose",
        "token_digest",
        "created_at",
        "expires_at",
        "consumed_at",
    } <= columns.keys()
    assert columns["token_id"]["pk"] == 1
    assert columns["consumed_at"]["notnull"] == 0
    assert any(
        row["table"] == "auth_users" and row["from"] == "user_id" and row["to"] == "user_id"
        for row in foreign_keys
    )
    assert "idx_auth_email_tokens_user_purpose_expiry" in indexes
    assert otp_challenge["otp_hash"] == "existing-otp-digest"
    assert _user_snapshot(path) == original_users


def test_email_token_table_enforces_purpose_and_user_foreign_key(tmp_path):
    path = tmp_path / "auth-token-constraints.sqlite"
    db.init_db(path)

    with db.connect(path) as connection:
        user_id = connection.execute(
            "INSERT INTO auth_users (name, email, password_hash, created_at) "
            "VALUES (?, ?, ?, ?)",
            ("Member", "member@example.test", "existing-hash", "2025-01-01T00:00:00+00:00"),
        ).lastrowid
        connection.execute(
            "INSERT INTO auth_email_tokens "
            "(user_id, purpose, token_digest, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, "email_verification", "digest-one", 100, 200),
        )

    with db.connect(path) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO auth_email_tokens "
                "(user_id, purpose, token_digest, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (user_id, "unsupported_purpose", "digest-two", 100, 200),
            )

    with db.connect(path) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO auth_email_tokens "
                "(user_id, purpose, token_digest, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (user_id, "password_reset", "digest-one", 100, 200),
            )

    with db.connect(path) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO auth_email_tokens "
                "(user_id, purpose, token_digest, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (-1, "password_reset", "digest-three", 100, 200),
            )
