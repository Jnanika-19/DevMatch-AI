"""Reusable one-time email verification and password-reset tokens."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Literal

from src.app import db

AuthTokenPurpose = Literal["email_verification", "password_reset"]

EMAIL_VERIFICATION_TOKEN_TTL_SECONDS = 24 * 60 * 60
PASSWORD_RESET_TOKEN_TTL_SECONDS = 30 * 60
TOKEN_TTL_SECONDS: dict[AuthTokenPurpose, int] = {
    "email_verification": EMAIL_VERIFICATION_TOKEN_TTL_SECONDS,
    "password_reset": PASSWORD_RESET_TOKEN_TTL_SECONDS,
}
TOKEN_BYTE_LENGTH = 32


class InvalidAuthToken(ValueError):
    """Raised when a token is unknown, expired, consumed, or for another purpose."""


def _validate_purpose(purpose: str) -> AuthTokenPurpose:
    if purpose == "email_verification":
        return "email_verification"
    if purpose == "password_reset":
        return "password_reset"
    raise ValueError("Unsupported authentication token purpose.")


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_auth_token(
    user_id: int,
    purpose: AuthTokenPurpose,
    *,
    db_path: str | Path | None = None,
) -> str:
    """Create a high-entropy token and persist only its SHA-256 digest."""
    purpose = _validate_purpose(purpose)
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        raise ValueError("user_id must be a positive integer.")

    token = secrets.token_urlsafe(TOKEN_BYTE_LENGTH)
    now = int(time.time())
    expires_at = now + TOKEN_TTL_SECONDS[purpose]
    with db.connect(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        invalidate_auth_tokens_in_transaction(
            connection,
            user_id,
            purpose,
            now=now,
        )
        connection.execute(
            "INSERT INTO auth_email_tokens "
            "(user_id, purpose, token_digest, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, purpose, _token_digest(token), now, expires_at),
        )
    return token


def invalidate_auth_tokens_in_transaction(
    connection: sqlite3.Connection,
    user_id: int,
    purpose: AuthTokenPurpose,
    *,
    now: int | None = None,
) -> int:
    """Invalidate unconsumed tokens for one user and purpose in the caller's transaction."""
    purpose = _validate_purpose(purpose)
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        raise ValueError("user_id must be a positive integer.")
    consumed_at = int(time.time()) if now is None else now
    result = connection.execute(
        "UPDATE auth_email_tokens SET consumed_at = ? "
        "WHERE user_id = ? AND purpose = ? AND consumed_at IS NULL",
        (consumed_at, user_id, purpose),
    )
    return int(result.rowcount)


def invalidate_auth_token(
    token: str,
    purpose: AuthTokenPurpose,
    *,
    db_path: str | Path | None = None,
) -> bool:
    """Invalidate one matching unconsumed token without storing its plaintext."""
    purpose = _validate_purpose(purpose)
    if not isinstance(token, str) or not token or len(token) > 256:
        return False

    now = int(time.time())
    with db.connect(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        result = connection.execute(
            "UPDATE auth_email_tokens SET consumed_at = ? "
            "WHERE token_digest = ? AND purpose = ? AND consumed_at IS NULL",
            (now, _token_digest(token), purpose),
        )
        return result.rowcount == 1


def consume_auth_token_in_transaction(
    connection: sqlite3.Connection,
    token: str,
    purpose: AuthTokenPurpose,
) -> int:
    """Consume a token inside the caller's active transaction."""
    purpose = _validate_purpose(purpose)
    if not isinstance(token, str) or not token or len(token) > 256:
        raise InvalidAuthToken("Authentication token is invalid or unavailable.")

    digest = _token_digest(token)
    now = int(time.time())
    row = connection.execute(
        "SELECT token_id, user_id, expires_at, consumed_at "
        "FROM auth_email_tokens WHERE token_digest = ? AND purpose = ?",
        (digest, purpose),
    ).fetchone()
    if (
        row is None
        or row["consumed_at"] is not None
        or int(row["expires_at"]) <= now
    ):
        raise InvalidAuthToken("Authentication token is invalid or unavailable.")

    updated = connection.execute(
        "UPDATE auth_email_tokens SET consumed_at = ? "
        "WHERE token_id = ? AND consumed_at IS NULL AND expires_at > ?",
        (now, int(row["token_id"]), now),
    )
    if updated.rowcount != 1:
        raise InvalidAuthToken("Authentication token is invalid or unavailable.")
    return int(row["user_id"])


def consume_auth_token(
    token: str,
    purpose: AuthTokenPurpose,
    *,
    db_path: str | Path | None = None,
) -> int:
    """Atomically consume a valid token once and return its owning user ID."""
    purpose = _validate_purpose(purpose)
    with db.connect(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        return consume_auth_token_in_transaction(
            connection,
            token,
            purpose,
        )
